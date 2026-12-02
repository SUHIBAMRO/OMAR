"""Neural operators on problem class A (2 Dec 2026; pre-registration no_assessment_preregistration.json).

Three architectures, the same data, budget and error norm:
  transolver  the Transolver of the first paper (omar_pfem/model/Transolver_Irregular_Mesh.py),
              node input (x, y) and the four parameters, one sample per step (meshes differ)
  deeponet    branch MLP on the parameters, trunk MLP on (x, y)
  fno_masked  FNO on a 64 x 64 grid over [0, 10]^2, domain mask as input channel; the target is
              extended into the hole by nearest values so that the bilinear interpolation back to
              the mesh nodes is not polluted near the hole; the loss is masked to the domain

    python -m omar_pfem.verification_agent.no_models train <arch> --seed S --device cuda [--epochs E]
    python -m omar_pfem.verification_agent.no_models fem_gpu --device cuda     (torch-fem, coarse levels)
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "no_runs", "class_A")
GRID = 64


def _norm_params(P):
    from omar_pfem.verification_agent.no_data import BOX, NAMES
    lo = np.array([BOX[k][0] for k in NAMES])
    hi = np.array([BOX[k][1] for k in NAMES])
    return (P - lo) / (hi - lo)


def _qoi_nodes(nodes, r):
    iu = int(np.argmin(np.hypot(nodes[:, 0] - 10.0, nodes[:, 1])))
    iv = int(np.argmin(np.hypot(nodes[:, 0], nodes[:, 1] - r)))
    return iu, iv


# ------------------------------------------------------------------ models -------------------
def build(arch):
    import torch
    import torch.nn as nn
    if arch == "transolver":
        try:
            import timm.models.layers  # noqa: F401  (the model uses its trunc_normal_ only)
        except Exception:                  # the cluster has no internet: same function from torch
            import sys
            import types
            for name in ("timm", "timm.models", "timm.models.layers"):
                sys.modules.setdefault(name, types.ModuleType(name))
            sys.modules["timm.models.layers"].trunc_normal_ = torch.nn.init.trunc_normal_
        from omar_pfem.model.Transolver_Irregular_Mesh import Model
        return Model(space_dim=2, n_layers=5, n_hidden=128, n_head=8, fun_dim=4, out_dim=2,
                     slice_num=32, mlp_ratio=1)

    def mlp(i, o, w=128, d=4):
        layers, k = [], i
        for _ in range(d):
            layers += [nn.Linear(k, w), nn.GELU()]
            k = w
        return nn.Sequential(*layers, nn.Linear(k, o))
    if arch == "deeponet":
        class DON(nn.Module):
            def __init__(self):
                super().__init__()
                self.branch, self.trunk = mlp(4, 2 * 128), mlp(2, 128)
                self.bias = nn.Parameter(torch.zeros(2))

            def forward(self, x, f):                    # x (B, N, 2), f (B, N, 4)
                b = self.branch(f[:, 0]).view(-1, 2, 128)
                t = self.trunk(x)
                return torch.einsum("bcp,bnp->bnc", b, t) + self.bias
        return DON()
    if arch == "fno_masked":
        class Spectral(nn.Module):
            def __init__(self, c, m):
                super().__init__()
                s = 1 / (c * c)
                self.m = m
                self.w1 = nn.Parameter(s * torch.rand(c, c, m, m, dtype=torch.cfloat))
                self.w2 = nn.Parameter(s * torch.rand(c, c, m, m, dtype=torch.cfloat))

            def forward(self, x):
                B, C, H, W = x.shape
                xf = torch.fft.rfft2(x)
                out = torch.zeros(B, C, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
                m = self.m
                out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m, :m], self.w1)
                out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m:, :m], self.w2)
                return torch.fft.irfft2(out, s=(H, W))

        class FNO(nn.Module):
            def __init__(self, c=32, m=16, L=4):
                super().__init__()
                self.lift = nn.Conv2d(7, c, 1)              # mask, x, y, 4 parameters
                self.spec = nn.ModuleList([Spectral(c, m) for _ in range(L)])
                self.pw = nn.ModuleList([nn.Conv2d(c, c, 1) for _ in range(L)])
                self.proj = nn.Sequential(nn.Conv2d(c, 128, 1), nn.GELU(), nn.Conv2d(128, 2, 1))

            def forward(self, a):
                h = self.lift(a)
                for i, (s, w) in enumerate(zip(self.spec, self.pw)):
                    h = s(h) + w(h)
                    if i < len(self.spec) - 1:
                        h = torch.nn.functional.gelu(h)
                return self.proj(h)
        return FNO()
    raise ValueError(arch)


# ------------------------------------------------------------------ data ---------------------
def prepare(split, scale=None):
    from omar_pfem.verification_agent import no_data as D
    S = D.load(split)
    Pn = _norm_params(S["params"])
    if scale is None:
        scale = float(np.sqrt(np.mean(np.concatenate([u.ravel() ** 2 for u in S["u"]]))))
    S["Pn"], S["scale"] = Pn, scale
    return S


def grid_data(S):
    """Masked-grid inputs and targets of the FNO (target extended into the hole)."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    g = (np.arange(GRID) + 0.5) / GRID * 10.0
    X, Y = np.meshgrid(g, g, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel()]
    A, T, M = [], [], []
    for i in range(len(S["u"])):
        r = S["params"][i, 0]
        mask = (np.hypot(X, Y) >= r).astype(np.float32)
        x, u = S["nodes"][i], S["u"][i]
        lin = LinearNDInterpolator(x, u)(pts)
        bad = ~np.isfinite(lin).all(1)
        lin[bad] = NearestNDInterpolator(x, u)(pts[bad])
        T.append(lin.reshape(GRID, GRID, 2).transpose(2, 0, 1) / S["scale"])
        a = np.concatenate([mask[None], X[None] / 10, Y[None] / 10,
                            np.broadcast_to(S["Pn"][i][:, None, None], (4, GRID, GRID))], 0)
        A.append(a)
        M.append(mask)
    return np.array(A, np.float32), np.array(T, np.float32), np.array(M, np.float32)


def grid_to_nodes(pred, nodes):
    from scipy.interpolate import RegularGridInterpolator
    g = (np.arange(GRID) + 0.5) / GRID * 10.0
    out = np.zeros((len(nodes), 2))
    for c in range(2):
        out[:, c] = RegularGridInterpolator((g, g), pred[c], bounds_error=False, fill_value=None)(nodes)
    return out


# ------------------------------------------------------------------ training -----------------
def train(arch, seed=0, device="cuda", epochs=400, lr=1e-3, log=print):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    from omar_pfem.verification_agent import no_data as D
    tr = prepare("train")
    te = prepare("test", tr["scale"])
    model = build(arch).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = len(tr["u"]) if arch != "fno_masked" else math.ceil(len(tr["u"]) / 20)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)

    def node_inputs(S, i):
        x = torch.tensor(S["nodes"][i] / 10.0, dtype=torch.float32, device=device)[None]
        f = torch.tensor(np.broadcast_to(S["Pn"][i], (len(S["nodes"][i]), 4)).copy(),
                         dtype=torch.float32, device=device)[None]
        return x, f

    if arch == "fno_masked":
        t0 = time.perf_counter()
        Atr, Ttr, Mtr = (torch.tensor(a, device=device) for a in grid_data(tr))
        Ate = torch.tensor(grid_data(te)[0], device=device)
        prep_seconds = time.perf_counter() - t0
    else:
        prep_seconds = 0.0
    hist = []
    sync()
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        if arch == "fno_masked":
            perm = torch.randperm(len(Atr), device=device)
            for b in range(0, len(Atr), 20):
                idx = perm[b:b + 20]
                p = model(Atr[idx])
                m = Mtr[idx][:, None]
                num = (((p - Ttr[idx]) * m) ** 2).sum((1, 2, 3))
                den = ((Ttr[idx] * m) ** 2).sum((1, 2, 3))
                loss = (num / den).sqrt().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss) * len(idx)
        else:
            for i in np.random.permutation(len(tr["u"])):
                x, f = node_inputs(tr, i)
                y = torch.tensor(tr["u"][i] / tr["scale"], dtype=torch.float32, device=device)[None]
                p = model(x, f)
                loss = ((p - y) ** 2).sum().sqrt() / (y ** 2).sum().sqrt()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss)
        if ep % 20 == 0 or ep == epochs - 1:
            sync()
            hist.append({"epoch": ep, "train_rel_l2": tot / len(tr["u"]),
                         "seconds": time.perf_counter() - t0})
            log(f"{arch} seed {seed} epoch {ep}: train rel L2 {hist[-1]['train_rel_l2']:.3e} "
                f"({hist[-1]['seconds']:.0f} s)")
    sync()
    train_seconds = time.perf_counter() - t0
    # ---- evaluation on the test set (reference norm), inference timing
    model.eval()
    rows, inf = [], []
    with torch.no_grad():
        for rep in range(2):                              # first pass = warm-up
            for i in range(len(te["u"])):
                sync()
                t1 = time.perf_counter()
                if arch == "fno_masked":
                    p = model(Ate[i:i + 1])
                    sync()
                    t_model = time.perf_counter() - t1
                    pn = grid_to_nodes(p[0].cpu().numpy(), te["nodes"][i]) * te["scale"]
                else:
                    x, f = node_inputs(te, i)
                    p = model(x, f)
                    sync()
                    t_model = time.perf_counter() - t1
                    pn = p[0].cpu().numpy() * te["scale"]
                t_total = time.perf_counter() - t1
                if rep == 0:
                    continue
                x, e, u = te["nodes"][i], te["elements"][i], te["u"][i]
                iu, iv = _qoi_nodes(x, te["params"][i, 0])
                rows.append({"i": i, "rel_L2": D.rel_l2(x, e, pn, u),
                             "u_right": abs(pn[iu, 0] - u[iu, 0]) / abs(u[iu, 0]),
                             "v_hole_top": abs(pn[iv, 1] - u[iv, 1]) / abs(u[iv, 1])})
                inf.append({"model_seconds": t_model, "total_seconds": t_total})
    res = {"arch": arch, "seed": seed, "device": device, "epochs": epochs, "n_param": n_param,
           "train_seconds": train_seconds, "grid_preparation_seconds": prep_seconds,
           "history": hist, "test": rows,
           "mean_rel_L2": float(np.mean([r["rel_L2"] for r in rows])),
           "median_rel_L2": float(np.median([r["rel_L2"] for r in rows])),
           "inference_model_seconds_mean": float(np.mean([r["model_seconds"] for r in inf])),
           "inference_total_seconds_mean": float(np.mean([r["total_seconds"] for r in inf]))}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"no_{arch}_{device.split(':')[0]}_seed{seed}.json"), "w"),
              indent=1, default=float)
    log(f"{arch} seed {seed}: mean test rel L2 {res['mean_rel_L2']:.3e}, train {train_seconds:.0f} s, "
        f"inference {res['inference_model_seconds_mean'] * 1e3:.2f} ms")
    return res


FEM_IMPLS = ("torchfem_direct", "tensormesh_newton_scipy_lu")


def fem_gpu(device="cuda", impls=FEM_IMPLS, log=print):
    """FEM on the test samples at the coarse levels, errors in the reference norm.
    torch-fem direct is the pre-registered GPU implementation; TensorMesh with GPU assembly and a
    SciPy LU solve is timed as a SUPPLEMENTARY measurement (added 2 Dec, before any neural-operator
    result, because the KINN job showed it to be the fastest FEM below about 5,000 unknowns)."""
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent import no_data as D
    T = D.load("test")
    warm = D.make(T["params"][0])
    for im in impls:
        try:
            GA.IMPLEMENTATIONS[im](warm, GA.level(warm, 2), device)
        except Exception as e:
            log(f"warm-up {im} failed: {e}")
    rows = []
    for i, p in enumerate(T["params"]):
        prob = D.make(p)
        x, e, u = T["nodes"][i], T["elements"][i], T["u"][i]
        for n in D.COARSE:
            lev = GA.level(prob, n)
            for im in impls:
                try:
                    uu, meta = GA.IMPLEMENTATIONS[im](prob, lev, device)
                except Exception as ex:
                    rows.append({"i": i, "n": n, "impl": im, "failed": f"{type(ex).__name__}: {ex!s:.150}"})
                    continue
                s = {"level": lev, "u": uu}
                rows.append({"i": i, "n": n, "impl": im, "n_dof": int(lev["n_dof"]),
                             "seconds": meta["seconds"], "rel_L2": D.rel_l2(x, e, D.on_nodes(s, x), u)})
        if i % 10 == 0:
            log(f"fem gpu test {i}: " + ", ".join(f"{r['impl'][:9]} n={r['n']} {r.get('seconds', float('nan')):.3f}s"
                                                  for r in rows[-len(D.COARSE) * len(impls):]))
    json.dump({"device": device, "rows": rows},
              open(os.path.join(OUT, f"fem_coarse_{device.split(':')[0]}_torchfem.json"), "w"), indent=1)
    return rows


def summarize(path=None):
    """Compact result for pasting back from the cluster."""
    import glob
    import torch
    path = path or os.path.join(HERE, "cluster_jobs", "no_class_A_result.json")
    runs = []
    for f in sorted(glob.glob(os.path.join(OUT, "no_*_cuda_seed*.json"))):
        r = json.load(open(f))
        runs.append({k: r[k] for k in ("arch", "seed", "epochs", "n_param", "train_seconds",
                                       "grid_preparation_seconds", "mean_rel_L2", "median_rel_L2",
                                       "inference_model_seconds_mean", "inference_total_seconds_mean")}
                    | {"rel_L2": [float(f"{t['rel_L2']:.4g}") for t in r["test"]],
                       "u_right": [float(f"{t['u_right']:.4g}") for t in r["test"]],
                       "v_hole_top": [float(f"{t['v_hole_top']:.4g}") for t in r["test"]],
                       "history": [[h["epoch"], float(f"{h['train_rel_l2']:.4g}"), round(h["seconds"], 1)]
                                   for h in r["history"]]})
    fg = os.path.join(OUT, "fem_coarse_cuda_torchfem.json")
    fem = json.load(open(fg))["rows"] if os.path.exists(fg) else []
    fem = [{k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in r.items()} for r in fem]
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "torch": torch.__version__, "runs": runs, "fem_gpu": fem}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"), separators=(",", ":"))
    print("wrote", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arch", nargs="?")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.arch, a.seed, a.device, a.epochs)
    elif a.cmd == "fem_gpu":
        fem_gpu(a.device)
    elif a.cmd == "summarize":
        summarize()
