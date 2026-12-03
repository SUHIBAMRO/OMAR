"""Neural operators and FEM on the problem classes of the dataset platform (3 Dec 2026; step 2 extended
to further problem classes). The architectures, training budget and error norm are those of class A
(no_models.py, pre-registration no_assessment_preregistration.json); this module makes data loading,
normalisation, the FNO grid and mask, the quantities of interest and the coarse FEM levels generic.

    python -m omar_pfem.verification_agent.no_platform_models fem_cpu <class>
    python -m omar_pfem.verification_agent.no_platform_models fem_gpu <class> --device cuda
    python -m omar_pfem.verification_agent.no_platform_models train <class> <arch> --seed S --device cuda
    python -m omar_pfem.verification_agent.no_platform_models summarize <class>
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = 64
COARSE = (2, 3, 4, 6, 8)
FEM_IMPLS = ("torchfem_direct", "tensormesh_newton_scipy_lu", "tensormesh_newton_cudss")


def out_dir(cls):
    return os.path.join(HERE, "no_runs", cls)


def load(cls, split):
    z = np.load(os.path.join(out_dir(cls), f"{split}.npz"))
    n = len(z["params"])
    return {"params": z["params"], "seconds": z["seconds"], "level": int(z["level"]),
            "mesh": str(z["mesh"]) if "mesh" in z else "uniform",
            "nodes": [z[f"nodes_{i}"] for i in range(n)],
            "elements": [z[f"elements_{i}"] for i in range(n)],
            "u": [z[f"u_{i}"] for i in range(n)]}


class Context:
    def __init__(self, cls):
        from omar_pfem.verification_agent import dataset_platform as P
        self.cls, self.C = cls, P.CLASSES[cls]
        self.lo = np.array([self.C["box"][k][0] for k in self.C["names"]])
        self.hi = np.array([self.C["box"][k][1] for k in self.C["names"]])
        d0 = self.C["description"]([self.C["box"][k][1] for k in self.C["names"]])
        xs = []
        for p in (self.lo, self.hi):
            xs += self.C["description"](p)["domain"]["outer"]
        xs = np.array(xs, float)
        self.x0, self.x1 = xs.min(0), xs.max(0)          # grid box over the whole class
        self.scale_x = float((self.x1 - self.x0).max())
        self.point_names = list(d0["points"])

    def norm(self, P):
        return (np.asarray(P) - self.lo) / (self.hi - self.lo)

    def qoi_nodes(self, nodes, p):
        d = self.C["description"](p)
        out = {}
        for name, (x, y, comp) in d["points"].items():
            out[name] = (int(np.argmin(np.hypot(nodes[:, 0] - x, nodes[:, 1] - y))), "xyz".index(comp))
        return out

    def mask(self, p, X, Y):
        from matplotlib.path import Path
        d = self.C["description"](p)
        pts = np.c_[X.ravel(), Y.ravel()]
        m = Path(np.array(d["domain"]["outer"], float)).contains_points(pts, radius=1e-9)
        for h in d["domain"].get("holes", []):
            if "circle" in h:
                cx, cy, r = h["circle"]
                m &= np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) >= r
            else:
                m &= ~Path(np.array(h["polygon"], float)).contains_points(pts)
        return m.reshape(X.shape).astype(np.float32)

    def grid(self):
        gx = self.x0[0] + (np.arange(GRID) + 0.5) / GRID * (self.x1[0] - self.x0[0])
        gy = self.x0[1] + (np.arange(GRID) + 0.5) / GRID * (self.x1[1] - self.x0[1])
        return gx, gy


def prepare(cls, split, scale=None):
    S = load(cls, split)
    ctx = Context(cls)
    S["Pn"] = ctx.norm(S["params"])
    if scale is None:
        scale = float(np.sqrt(np.mean(np.concatenate([u.ravel() ** 2 for u in S["u"]]))))
    S["scale"], S["ctx"] = scale, ctx
    return S


def grid_data(S):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    ctx = S["ctx"]
    gx, gy = ctx.grid()
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel()]
    A, T, M = [], [], []
    for i in range(len(S["u"])):
        mask = ctx.mask(S["params"][i], X, Y)
        x, u = S["nodes"][i], S["u"][i]
        lin = LinearNDInterpolator(x, u)(pts)
        bad = ~np.isfinite(lin).all(1)
        lin[bad] = NearestNDInterpolator(x, u)(pts[bad])
        T.append(lin.reshape(GRID, GRID, 2).transpose(2, 0, 1) / S["scale"])
        npar = len(S["Pn"][i])
        a = np.concatenate([mask[None], (X[None] - ctx.x0[0]) / ctx.scale_x, (Y[None] - ctx.x0[1]) / ctx.scale_x,
                            np.broadcast_to(S["Pn"][i][:, None, None], (npar, GRID, GRID))], 0)
        A.append(a)
        M.append(mask)
    return np.array(A, np.float32), np.array(T, np.float32), np.array(M, np.float32)


def grid_to_nodes(S, pred, nodes):
    from scipy.interpolate import RegularGridInterpolator
    gx, gy = S["ctx"].grid()
    out = np.zeros((len(nodes), 2))
    for c in range(2):
        out[:, c] = RegularGridInterpolator((gx, gy), pred[c], bounds_error=False, fill_value=None)(nodes)
    return out


def train(cls, arch, seed=0, device="cuda", epochs=400, lr=1e-3, log=print):
    import torch
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import no_models as NM
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = prepare(cls, "train")
    te = prepare(cls, "test", tr["scale"])
    ctx = tr["ctx"]
    model = NM.build(arch).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    spe = len(tr["u"]) if arch != "fno_masked" else math.ceil(len(tr["u"]) / 20)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * spe)
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)

    def node_inputs(S, i):
        x = torch.tensor((S["nodes"][i] - ctx.x0) / ctx.scale_x, dtype=torch.float32, device=device)[None]
        f = torch.tensor(np.broadcast_to(S["Pn"][i], (len(S["nodes"][i]), len(S["Pn"][i]))).copy(),
                         dtype=torch.float32, device=device)[None]
        return x, f

    prep = 0.0
    if arch == "fno_masked":
        t0 = time.perf_counter()
        Atr, Ttr, Mtr = (torch.tensor(a, device=device) for a in grid_data(tr))
        Ate = torch.tensor(grid_data(te)[0], device=device)
        prep = time.perf_counter() - t0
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
                loss = ((((p - Ttr[idx]) * m) ** 2).sum((1, 2, 3)) / ((Ttr[idx] * m) ** 2).sum((1, 2, 3))).sqrt().mean()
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
            hist.append({"epoch": ep, "train_rel_l2": tot / len(tr["u"]), "seconds": time.perf_counter() - t0})
            log(f"{cls} {arch} seed {seed} epoch {ep}: train rel L2 {hist[-1]['train_rel_l2']:.3e} ({hist[-1]['seconds']:.0f} s)")
    sync()
    train_seconds = time.perf_counter() - t0
    model.eval()
    rows, inf = [], []
    with torch.no_grad():
        for rep in range(2):
            for i in range(len(te["u"])):
                sync()
                t1 = time.perf_counter()
                if arch == "fno_masked":
                    p = model(Ate[i:i + 1])
                    sync()
                    tm = time.perf_counter() - t1
                    pn = grid_to_nodes(te, p[0].cpu().numpy(), te["nodes"][i]) * te["scale"]
                else:
                    x, f = node_inputs(te, i)
                    p = model(x, f)
                    sync()
                    tm = time.perf_counter() - t1
                    pn = p[0].cpu().numpy() * te["scale"]
                tt = time.perf_counter() - t1
                if rep == 0:
                    continue
                x, e, u = te["nodes"][i], te["elements"][i], te["u"][i]
                row = {"i": i, "rel_L2": D.rel_l2(x, e, pn, u)}
                for name, (k, c) in ctx.qoi_nodes(x, te["params"][i]).items():
                    row[name] = abs(pn[k, c] - u[k, c]) / abs(u[k, c])
                rows.append(row)
                inf.append((tm, tt))
    res = {"class": cls, "arch": arch, "seed": seed, "device": device, "epochs": epochs, "n_param": n_param,
           "train_seconds": train_seconds, "grid_preparation_seconds": prep, "history": hist, "test": rows,
           "mean_rel_L2": float(np.mean([r["rel_L2"] for r in rows])),
           "median_rel_L2": float(np.median([r["rel_L2"] for r in rows])),
           "inference_model_seconds_mean": float(np.mean([a for a, _ in inf])),
           "inference_total_seconds_mean": float(np.mean([b for _, b in inf]))}
    json.dump(res, open(os.path.join(out_dir(cls), f"no_{arch}_{device.split(':')[0]}_seed{seed}.json"), "w"),
              indent=1, default=float)
    log(f"{cls} {arch} seed {seed}: mean test rel L2 {res['mean_rel_L2']:.3e}, train {train_seconds:.0f} s")
    return res


def _fem(cls, device, impls, log=print):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent import no_data as D
    T = load(cls, "test")
    mesh = T["mesh"]
    rows = []
    for i, p in enumerate(T["params"]):
        prob = G2.make(P.CLASSES[cls]["description"](p))
        plan = P.grading_plan(prob) if mesh == "graded" else None
        x, e, u = T["nodes"][i], T["elements"][i], T["u"][i]
        for n in COARSE:
            lev = GA.level(prob, n, plan, straight=(mesh == "graded"))
            if i == 0 and n == COARSE[0]:
                for im in impls:                          # warm-up
                    try:
                        GA.IMPLEMENTATIONS[im](prob, lev, device)
                    except Exception:
                        pass
            for im in impls:
                try:
                    uu, meta = GA.IMPLEMENTATIONS[im](prob, lev, device)
                    if not np.all(np.isfinite(uu)):
                        raise RuntimeError("non-finite solution")
                except Exception as ex:
                    rows.append({"i": i, "n": n, "impl": im, "failed": f"{type(ex).__name__}: {ex!s:.150}"})
                    continue
                rows.append({"i": i, "n": n, "impl": im, "n_dof": int(lev["n_dof"]), "seconds": meta["seconds"],
                             "rel_L2": D.rel_l2(x, e, D.on_nodes({"level": lev, "u": uu}, x), u)})
        if i % 5 == 0:
            log(f"{cls} fem {device} test {i}: " + ", ".join(
                f"{r['impl'][:9]} n={r['n']} {r.get('rel_L2', float('nan')):.1e}" for r in rows[-len(COARSE) * len(impls):]))
    return rows


def fem_cpu(cls, log=print):
    rows = _fem(cls, "cpu", ("skfem_pardiso_cpu",), log)
    json.dump({"device": "cpu", "rows": rows}, open(os.path.join(out_dir(cls), "fem_coarse_cpu.json"), "w"), indent=1)


def fem_gpu(cls, device="cuda", log=print):
    rows = _fem(cls, device, FEM_IMPLS, log)
    json.dump({"device": device, "rows": rows},
              open(os.path.join(out_dir(cls), f"fem_coarse_{device.split(':')[0]}.json"), "w"), indent=1)


def summarize(cls):
    import torch
    runs = []
    for f in sorted(glob.glob(os.path.join(out_dir(cls), "no_*_cuda_seed*.json"))):
        r = json.load(open(f))
        names = [k for k in r["test"][0] if k not in ("i", "rel_L2")]
        runs.append({k: r[k] for k in ("arch", "seed", "epochs", "n_param", "train_seconds", "grid_preparation_seconds",
                                       "mean_rel_L2", "median_rel_L2", "inference_model_seconds_mean",
                                       "inference_total_seconds_mean")}
                    | {"rel_L2": [float(f"{t['rel_L2']:.4g}") for t in r["test"]]}
                    | {q: [float(f"{t[q]:.4g}") for t in r["test"]] for q in names}
                    | {"history": [[h["epoch"], float(f"{h['train_rel_l2']:.4g}"), round(h["seconds"], 1)] for h in r["history"]]})
    fg = os.path.join(out_dir(cls), "fem_coarse_cuda.json")
    fem = json.load(open(fg))["rows"] if os.path.exists(fg) else []
    fem = [{k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in r.items()} for r in fem]
    path = os.path.join(HERE, "cluster_jobs", f"no_{cls}_result.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"class": cls, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "runs": runs, "fem_gpu": fem}, open(path, "w"), separators=(",", ":"))
    print("wrote", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cls")
    ap.add_argument("arch", nargs="?")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.cls, a.arch, a.seed, a.device, a.epochs)
    elif a.cmd == "fem_cpu":
        fem_cpu(a.cls)
    elif a.cmd == "fem_gpu":
        fem_gpu(a.cls, a.device)
    else:
        summarize(a.cls)
