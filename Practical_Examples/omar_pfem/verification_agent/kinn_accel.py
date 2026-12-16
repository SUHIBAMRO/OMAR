"""Accelerating KINN (16 Dec 2026; reply of Professor Rabczuk of 5 Dec, point 1: "the agent should know
how to accelerate KINN by choosing better optimisers, integration strategies, early stopping criteria
or architectures ... the number of network parameters is independent of the spatial integration
resolution, although sufficient resolution is still needed to capture the physics ... it should
ideally independently test shallow networks and fine resolutions").

The energy (DEM) form of kinn.py, the same problems (plate_nh: neo-Hookean plate with a hole, plane
strain; plate_le: the paper's linear elastic plate), the same admissible field, error measure and
references. Factors:

  architecture  kan_paper    KAN [2, 5, 5, 5, 2], grid 10, order 3 (the paper; kinn.py)
                kan_shallow  KAN [2, 16, 2], grid 20
                mlp_deep     MLP [2, 64, 64, 64, 2], tanh
                mlp_shallow  MLP [2, 256, 2], tanh
                rff_shallow  random Fourier features (64, sigma 1 / L) + MLP [128, 256, 2], tanh
  integration   the triangular-grid quadrature of kinn.py on a P2 mesh of level n_mesh (44, 88, 132)
                with 3 points per triangle (order 2) or 6 (order 4)
  optimiser     adam_lbfgs   Adam 1e-3 for 2,000 iterations, then L-BFGS (kinn.py, the paper)
                lbfgs        L-BFGS from the start (strong Wolfe line search, history 50)
                adam_cos     Adam with a cosine-decayed learning rate 1e-2 -> 1e-5
                newton       truncated Newton (Newton-CG: conjugate gradients with exact Hessian-vector
                             products of the energy, Levenberg damping, Armijo line search)
  stopping      the run records the error over time; the early-stopping rule (energy plateau:
                relative change of the total energy below 1e-9 over 200 iterations, or a non-finite
                loss) is evaluated on the record, so its time and error can be compared with the
                best point of the same run

    python -m omar_pfem.verification_agent.kinn_accel run <problem> <arch> <opt> --n_mesh N --order Q --seed S
    python -m omar_pfem.verification_agent.kinn_accel job [--device cuda]
    python -m omar_pfem.verification_agent.kinn_accel compact
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "kinn_accel_runs")
TIME_BUDGET = 600.0                # seconds of training per run (GPU)
PLATEAU_TOL, PLATEAU_WIN = 1e-9, 200


def net_for(arch, L, dtype):
    import torch
    import torch.nn as nn
    from omar_pfem.verification_agent import kinn as K
    if arch == "kan_paper":
        return K.kan_net(grid_range=(0.0, L))
    if arch == "kan_shallow":
        return K.kan_net(widths=(2, 16, 2), grid_size=20, grid_range=(0.0, L))

    def mlp(sizes):
        layers = []
        for a, b in zip(sizes[:-2], sizes[1:-1]):
            layers += [nn.Linear(a, b, dtype=dtype), nn.Tanh()]
        layers.append(nn.Linear(sizes[-2], sizes[-1], dtype=dtype))
        return layers

    class Scaled(nn.Module):
        def __init__(self, body, rff=0):
            super().__init__()
            self.body = nn.Sequential(*body)
            if rff:
                self.register_buffer("B", torch.randn(2, rff, dtype=dtype) / L * 2 * math.pi)
            self.rff = rff

        def forward(self, x):
            z = x / L
            if self.rff:
                p = x @ self.B
                z = torch.cat([torch.sin(p), torch.cos(p)], 1)
            return self.body(z)
    if arch == "mlp_deep":
        return Scaled(mlp([2, 64, 64, 64, 2]))
    if arch == "mlp_shallow":
        return Scaled(mlp([2, 256, 2]))
    if arch == "rff_shallow":
        return Scaled(mlp([128, 256, 2]), rff=64)
    raise ValueError(arch)


def setup(problem, n_mesh, order, device):
    """kinn.setup with the integration order as a factor; the reference field at the new points."""
    import skfem as fem
    import torch
    from omar_pfem.verification_agent import kinn as K
    S = K.setup(problem, n_mesh=n_mesh, device=device)
    if order != 2:
        msh, el = S["prob"].build_mesh(n_mesh, None, "P2")
        b = fem.Basis(msh, fem.ElementVector(el), intorder=order)
        xq = b.global_coordinates().value.reshape(2, -1).T
        cache = os.path.join(K.OUT, f"reference_{problem}_mesh{n_mesh}_order{order}.npy")
        if os.path.exists(cache):
            uref = np.load(cache)
        else:
            uref = K.fe_reference_field(S["prob"], xq)
            os.makedirs(K.OUT, exist_ok=True)
            np.save(cache, uref)
        T = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
        S |= {"xq": T(xq), "wq": T(b.dx.reshape(-1)), "uref": T(uref), "n_quad": int(xq.shape[0])}
    return S


def run(problem, arch, opt, n_mesh=88, order=2, seed=0, device="cuda", budget=TIME_BUDGET, log=print):
    import torch
    from omar_pfem.verification_agent import kinn as K
    tag = f"{problem}_{arch}_{opt}_m{n_mesh}_o{order}_s{seed}"
    path = os.path.join(OUT, f"{tag}.json")
    if os.path.exists(path):
        return json.load(open(path))
    torch.manual_seed(seed)
    S = setup(problem, n_mesh, order, device)
    net = net_for(arch, S["L"], torch.float64).to(device).double()
    n_param = sum(p.numel() for p in net.parameters())
    sync = (lambda: torch.cuda.synchronize()) if str(device).startswith("cuda") else (lambda: None)
    hist, t_train, it = [], 0.0, 0

    def record():
        m = K.metrics(net, S)
        loss = float(K.losses(net, S)[0])
        hist.append([it, round(t_train, 3), m["rel_L2_displacement"], loss,
                     {q: float(f"{e:.4g}") for q, e in m["rel_err"].items()}])

    def loss_fn():
        return K.losses(net, S)[0]
    record()
    every = 50
    if opt in ("adam_lbfgs", "adam_cos"):
        lr0 = 1e-3 if opt == "adam_lbfgs" else 1e-2
        o = torch.optim.Adam(net.parameters(), lr=lr0)
        n_adam = 2000 if opt == "adam_lbfgs" else 10 ** 9
        sch = None
        while t_train < budget and it < n_adam:
            sync()
            t0 = time.perf_counter()
            o.zero_grad()
            l = loss_fn()
            l.backward()
            o.step()
            if opt == "adam_cos":          # cosine over the time budget (time-based, so it fits any GPU)
                for g in o.param_groups:
                    g["lr"] = 1e-5 + 0.5 * (lr0 - 1e-5) * (1 + math.cos(math.pi * min(t_train / budget, 1)))
            sync()
            t_train += time.perf_counter() - t0
            it += 1
            if it % every == 0:
                record()
                if not math.isfinite(hist[-1][3]):
                    break
    if opt in ("adam_lbfgs", "lbfgs"):
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20, history_size=50,
                               line_search_fn="strong_wolfe", tolerance_grad=0.0, tolerance_change=0.0)

        def closure():
            lb.zero_grad()
            l = loss_fn()
            l.backward()
            return l
        while t_train < budget:
            sync()
            t0 = time.perf_counter()
            lb.step(closure)
            sync()
            t_train += time.perf_counter() - t0
            it += 20
            record()
            if not math.isfinite(hist[-1][3]):
                break
    if opt == "newton":                 # truncated Newton (Newton-CG) with Hessian-vector products
        params = list(net.parameters())

        def flat(ts):
            return torch.cat([t.reshape(-1) for t in ts])

        def add_(vec, a):
            with torch.no_grad():
                k = 0
                for p in params:
                    p.add_(a * vec[k:k + p.numel()].view(p.shape))
                    k += p.numel()
        lam = 1e-4
        while t_train < budget:
            sync()
            t0 = time.perf_counter()
            l0 = loss_fn()
            g = flat(torch.autograd.grad(l0, params, create_graph=True))
            gd = g.detach()

            def Hv(v):
                return flat(torch.autograd.grad(g, params, v, retain_graph=True)).detach() + lam * v
            d = torch.zeros_like(gd)
            r = -gd.clone()
            q = r.clone()
            rr = r @ r
            for _ in range(100):                       # CG on (H + lam I) d = -g, stop at negative curvature
                Hq = Hv(q)
                qHq = q @ Hq
                if qHq <= 0:
                    if not d.abs().sum() > 0:
                        d = -gd
                    break
                al = rr / qHq
                d = d + al * q
                r = r - al * Hq
                rn = r @ r
                if rn.sqrt() < 1e-3 * gd.norm():
                    break
                q = r + (rn / rr) * q
                rr = rn
            l0v, slope, a = float(l0), float(gd @ d), 1.0
            for _ in range(30):                        # Armijo backtracking
                add_(d, a)
                with torch.no_grad():
                    pass
                l1 = float(loss_fn())
                if math.isfinite(l1) and l1 <= l0v + 1e-4 * a * slope:
                    break
                add_(d, -a)
                a *= 0.5
            lam = lam / 2 if a == 1.0 else lam * 4
            del g
            sync()
            t_train += time.perf_counter() - t0
            it += 1
            record()
            if a < 1e-8:
                break
    # early stopping on the record: first point after which the energy changed by less than
    # PLATEAU_TOL (relative) over PLATEAU_WIN iterations
    stop = None
    for j, h in enumerate(hist):
        later = [k for k in hist[j + 1:] if k[0] - h[0] >= PLATEAU_WIN]
        if not math.isfinite(h[3]):
            stop = j - 1
            break
        if later and abs(later[0][3] - h[3]) <= PLATEAU_TOL * abs(h[3]):
            stop = hist.index(later[0])
            break
    res = {"problem": problem, "arch": arch, "opt": opt, "n_mesh": n_mesh, "order": order, "seed": seed,
           "device": str(device), "n_param": n_param, "n_quad": S["n_quad"], "budget": budget,
           "history": hist, "early_stop_index": stop,
           "best_L2": float(min(h[2] for h in hist if math.isfinite(h[2])))}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path, "w"))
    log(f"{tag}: params {n_param}, quad {S['n_quad']}, best L2 {res['best_L2']:.3e}, stop {stop}")
    return res


DESIGN = (   # (arch, opt, n_mesh, order): the setting of 30 Nov first (level 88, about 80,000 points as in the
             # paper's ~75,000), then one factor at a time, then shallow networks with fine / coarse integration
    ("kan_paper", "adam_lbfgs", 88, 2),
    ("kan_paper", "lbfgs", 88, 2), ("kan_paper", "adam_cos", 88, 2),
    ("kan_paper", "adam_lbfgs", 44, 2), ("kan_paper", "adam_lbfgs", 132, 2), ("kan_paper", "adam_lbfgs", 88, 4),
    ("kan_shallow", "adam_lbfgs", 88, 2), ("mlp_deep", "adam_lbfgs", 88, 2), ("mlp_shallow", "adam_lbfgs", 88, 2),
    ("rff_shallow", "adam_lbfgs", 88, 2),
    ("kan_shallow", "lbfgs", 132, 4), ("mlp_shallow", "lbfgs", 132, 4), ("rff_shallow", "lbfgs", 132, 4),
    ("kan_shallow", "newton", 88, 4), ("mlp_shallow", "newton", 88, 4),
    ("kan_shallow", "lbfgs", 44, 2), ("mlp_shallow", "lbfgs", 44, 2),
)


def job(device="cuda"):
    import traceback
    for problem in ("plate_nh", "plate_le"):
        for (a, o, n, q) in DESIGN:
            for s in (0, 1):
                try:
                    run(problem, a, o, n, q, s, device)
                except Exception:                          # noqa: BLE001
                    print("FAILED", problem, a, o, n, q, s)
                    traceback.print_exc()


def time_to(hist, thr):
    for h in hist:
        if h[2] <= thr:
            return h[1]
    return None


def compact():
    from omar_pfem.verification_agent import kinn as K
    fs = os.path.join(K.OUT, "fem_side_cuda.json")
    if os.path.exists(fs):
        d = json.load(open(fs))
        print("FEM-node", d.get("gpu"))
        for r in d["rows"]:
            print("KF", r["problem"], r["impl"], r["n"], r.get("n_dof", ""),
                  f"{r['seconds']:.4g}" if "seconds" in r else r.get("failed", "")[:60],
                  f"{r['rel_L2_displacement']:.3e}" if "rel_L2_displacement" in r else "")
    for f in sorted(glob.glob(os.path.join(OUT, "*.json"))):
        r = json.load(open(f))
        h = r["history"]
        st = r["early_stop_index"]
        tt = " ".join(f"{t:.1f}" if (t := time_to(h, thr)) is not None else "-" for thr in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4))
        stop = f"{h[st][1]:.1f}s/{h[st][2]:.2e}" if st is not None and st >= 0 else "none"
        print("K", r["problem"], r["arch"], r["opt"], r["n_mesh"], r["order"], r["seed"], r["n_param"], r["n_quad"],
              f"best {r['best_L2']:.3e}", f"final {h[-1][2]:.3e}@{h[-1][1]:.0f}s", "t[1e-2..1e-4]", tt, "stop", stop)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("problem", nargs="?")
    ap.add_argument("arch", nargs="?")
    ap.add_argument("opt", nargs="?")
    ap.add_argument("--n_mesh", type=int, default=88)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=float, default=TIME_BUDGET)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.problem, a.arch, a.opt, a.n_mesh, a.order, a.seed, a.device, a.budget)
    elif a.cmd == "job":
        job(a.device)
    else:
        compact()
