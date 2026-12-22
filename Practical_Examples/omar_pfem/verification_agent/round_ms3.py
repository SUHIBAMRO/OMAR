"""Round MS3: manufactured solutions as exact references for FEM versus neural operators on the six 3D classes of
round Z3 (pre-registered in ms3_preregistration.json before any data of this round; 21 Dec 2026).

Professor Rabczuk (21 Dec): "a decent number of adequate MMS solutions for FEM versus NO" for "all the others which
were added". Round MS covers the 2D classes; this round the 3D ones, where the reference level could only be checked
to about 1e-3 in energy (no_zoo3d.LEVELS) and an exact reference matters most.

  * bases: T1 extruded plate with a hole, C2 cube with a spherical cavity, C3 twisted cuboid, C4 hollow sphere,
    C5 grooved shaft, C6 L-bracket at a bolt hole (no_zoo3d.CLASSES3D), geometry and material parameters kept, load
    parameters dropped;
  * families: smooth - three trigonometric modes in the class frame, peak Green-Lagrange strain 2-10%;
              steep  - a weaker smooth part (2-6%) plus a regularised layer (rho^2 + delta^2)^(1/3) - delta^(2/3) at the
                       class's critical point (hole, cavity, clamped corner, inner sphere, groove root, bolt-hole rim),
                       delta 1-4% of the class size, 3-10% strain;
  * the 3D solvers' own MMS path (general3d / geometry3d_nh: body force b_i = -A_ijkl d2u_k/dX_l dX_j, exact traction
    on every non-Dirichlet face, exact Dirichlet values; a rotation face of C3 is loaded by its exact traction);
  * FEM: the class's Z3 level as reference, coarser levels on the test samples; data 100 training + 20 test samples;
  * operators: deeponet and transolver_film (no_zoo3d.final: l2h1, 400 epochs, 2D-tuned configurations), seeds 0, 1;
  * errors against the exact field (relative L2, H1 seminorm, first Piola stress; isoparametric tet10 quadrature),
    for the operators also against the reference FEM.

    python -m omar_pfem.verification_agent.round_ms3 data <cls|all> [--workers 8]
    python -m omar_pfem.verification_agent.round_ms3 gpu <task 1-6>
    python -m omar_pfem.verification_agent.round_ms3 compact | score
"""
import argparse
import json
import os
import time

import numpy as np

from omar_pfem.verification_agent import no_zoo3d as Z3

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ms3_runs")
PREREG = os.path.join(HERE, "ms3_preregistration.json")
BASES = tuple(Z3.CLASSES3D)[:6]
LOAD_NAMES = {"T1_plate_hole_tension": ("load",), "C2_cube_spherical_cavity": ("load",),
              "C3_twisted_cuboid": ("theta",), "C4_hollow_sphere_pressure": ("p",),
              "C5_grooved_shaft": ("ta", "tb"), "C6_L_bracket_bolt": ("tx", "ratio")}
FIELD = {"smooth": {"k1": (0.5, 1.5), "k2": (0.5, 1.5), "k3": (0.5, 1.5), "phase": (0.0, 3.1416),
                    "strain": (0.02, 0.10)},
         "steep": {"k1": (0.5, 1.5), "k2": (0.5, 1.5), "k3": (0.5, 1.5), "phase": (0.0, 3.1416),
                   "strain": (0.02, 0.06), "delta": (0.01, 0.04), "theta": (0.0, 6.2832), "layer_strain": (0.03, 0.10)}}
FAMILIES = ("smooth", "steep")
COARSE = {"T1_plate_hole_tension": (2, 4, 6), "C2_cube_spherical_cavity": (2, 3, 4),
          "C3_twisted_cuboid": (4, 6, 8), "C4_hollow_sphere_pressure": (2, 3),
          "C5_grooved_shaft": (2, 3, 4), "C6_L_bracket_bolt": (2, 4, 6)}
ARCHS = ("deeponet", "transolver_film")
SEEDS = (0, 1)
TASKS = 6


def ms3_name(base, fam):
    return f"MS3_{base.split('_')[0]}_{fam}"


def ms3_classes():
    return [ms3_name(b, f) for b in BASES for f in FAMILIES]


def _register():
    for base in BASES:
        C = Z3.CLASSES3D[base]
        keep = [k for k in C["names"] if k not in LOAD_NAMES[base]]
        mid = {k: float(np.mean(C["box"][k])) for k in LOAD_NAMES[base]}
        for fam in FAMILIES:
            def desc(p, base=base, keep=tuple(keep), mid=mid):
                v = dict(zip(keep, list(p)[:len(keep)]), **mid)
                return Z3.CLASSES3D[base]["description"]([v[k] for k in Z3.CLASSES3D[base]["names"]])
            nm = ms3_name(base, fam)
            Z3.CLASSES3D[nm] = {"description": desc, "names": tuple(keep) + tuple(FIELD[fam]),
                                "box": {**{k: C["box"][k] for k in keep}, **FIELD[fam]}, "base": base, "family": fam,
                                "n_geom": len(keep)}
            Z3.LEVELS[nm] = Z3.LEVELS[base]


_register()


def critical_point(base, v):
    """The point of the class where the real problem concentrates its stresses."""
    if base == "T1_plate_hole_tension":
        return (6.0, 2.0 + 0.8 * v["s"], 0.5 * v["T"])
    if base == "C2_cube_spherical_cavity":
        r = 0.8 * v["s"]
        return (r / np.sqrt(2), r / np.sqrt(2), 0.0)
    if base == "C3_twisted_cuboid":
        return (0.0, 0.0, 0.0)
    if base == "C4_hollow_sphere_pressure":
        return (1.0, 0.0, 0.0)
    if base == "C5_grooved_shaft":
        return (1.0 - v["d"], 0.0, 2.75)
    return (1.0 + v["r"], 1.5, 0.5)                              # C6: rim of the bolt hole


# ------------------------------------------------------------------ manufactured fields -------------------
_LAMB = {}


def _functions():
    """u (3), grad u (3x3) and the Hessian (3x3x3) of u = A S smooth + Al S g(rho) e, lambdified once."""
    if _LAMB:
        return _LAMB
    import sympy as sp
    x, y, z, A, k1, k2, k3, ph, Al, d, th, cx, cy, cz, S = sp.symbols("x y z A k1 k2 k3 ph Al d th cx cy cz S", real=True)
    xi, eta, ze = x / S, y / S, z / S
    pi, R = sp.pi, sp.Rational
    g = (((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / S ** 2 + d ** 2) ** R(1, 3) - d ** R(2, 3)
    e = (sp.cos(th), sp.sin(th), R(1, 2))
    u = [A * S * sp.sin(pi * k1 * xi + ph) * sp.cos(pi * k2 * eta + R(1, 5)) * sp.cos(pi * k3 * ze + R(1, 2)),
         A * S * sp.cos(pi * k1 * xi + R(1, 10)) * sp.sin(pi * k2 * eta + ph) * sp.cos(pi * k3 * ze + R(7, 10)),
         A * S * sp.sin(pi * k1 * xi + R(1, 5)) * sp.sin(pi * k2 * eta + R(3, 5)) * sp.sin(pi * k3 * ze + ph)]
    u = [u[i] + Al * S * g * e[i] for i in range(3)]
    X = (x, y, z)
    args = (x, y, z, A, k1, k2, k3, ph, Al, d, th, cx, cy, cz, S)
    lf = lambda ex: sp.lambdify(args, ex, "numpy", cse=True)          # noqa: E731
    _LAMB.update({"u": [lf(c) for c in u], "g": [[lf(sp.diff(u[i], X[j])) for j in range(3)] for i in range(3)],
                  "h": [[[lf(sp.diff(u[k], X[l], X[j])) for j in range(3)] for l in range(3)] for k in range(3)]})
    return _LAMB


def _kin(G):
    F = G + np.eye(3).reshape((3, 3) + (1,) * (G.ndim - 2))
    J = np.linalg.det(np.moveaxis(F, (0, 1), (-2, -1)))
    Fit = np.moveaxis(np.linalg.inv(np.moveaxis(F, (0, 1), (-2, -1))), (-2, -1), (1, 0))
    return F, J, Fit


def nh_PA(G, mu, lam):
    F, J, Fit = _kin(G)
    with np.errstate(all="ignore"):
        lnJ = np.log(J)
    I3 = np.eye(3)
    P = mu * (F - Fit) + lam * lnJ * Fit
    A = (mu * np.einsum("ik,jl->ijkl", I3, I3).reshape((3, 3, 3, 3) + (1,) * (G.ndim - 2))
         + (mu - lam * lnJ) * np.einsum("il...,kj...->ijkl...", Fit, Fit) + lam * np.einsum("ij...,kl...->ijkl...", Fit, Fit))
    return P, A, J


class Field3:
    def __init__(self, cls, p, prob, xq=None, aux=None):
        C = Z3.CLASSES3D[cls]
        v = dict(zip(C["names"], p))
        self.mu, self.lam = prob.mu, prob.lame
        self.k = (v["k1"], v["k2"], v["k3"], v["phase"])
        self.d, self.th = v.get("delta", 0.02), v.get("theta", 0.0)
        self.c = critical_point(C["base"], v)
        b = Z3.CLASSES3D[C["base"]]["box"]
        hi = Z3.CLASSES3D[C["base"]]["description"]([b[k][1] for k in Z3.CLASSES3D[C["base"]]["names"]])
        self.S = float(_size(hi))
        self.f = _functions()
        if aux is not None:
            self.A, self.Al, self.min_J, self.peak = (float(a) for a in aux[:4])
            return
        self.A = self._amp(xq, v["strain"], True)
        self.Al = self._amp(xq, v["layer_strain"], False) if "layer_strain" in v else 0.0
        G = self.grad(*xq)
        _, _, J = nh_PA(G, self.mu, self.lam)
        self.min_J, self.peak = float(J.min()), float(_strain(G).max())

    def _args(self, x, y, z, A, Al):
        return (x, y, z, A, *self.k, Al, self.d, self.th, *self.c, self.S)

    def _g(self, x, y, z, A, Al):
        a = self._args(x, y, z, A, Al)
        return np.array([[np.broadcast_to(self.f["g"][i][j](*a), np.shape(x)) for j in range(3)] for i in range(3)], float)

    def _amp(self, xq, target, smooth):
        lo, hi = 0.0, 1.0
        for _ in range(50):
            m = 0.5 * (lo + hi)
            G = self._g(*xq, m if smooth else 0.0, 0.0 if smooth else m)
            lo, hi = (lo, m) if np.nanmax(_strain(G)) > target else (m, hi)
        return 0.5 * (lo + hi)

    def u(self, x, y, z, frac=1.0):
        a = self._args(x, y, z, self.A * frac, self.Al * frac)
        return [np.broadcast_to(self.f["u"][i](*a), np.shape(x)).astype(float) for i in range(3)]

    def grad(self, x, y, z, frac=1.0):
        return self._g(x, y, z, self.A * frac, self.Al * frac)

    def body(self, x, y, z, frac=1.0):
        a = self._args(x, y, z, self.A * frac, self.Al * frac)
        H = np.array([[[np.broadcast_to(self.f["h"][k][l][j](*a), np.shape(x)) for j in range(3)] for l in range(3)]
                      for k in range(3)], float)
        _, A, _ = nh_PA(self.grad(x, y, z, frac), self.mu, self.lam)
        return list(-np.einsum("ijkl...,klj...->i...", A, H))

    def traction(self, x, y, z, nx, ny, nz, frac=1.0):
        P, _, _ = nh_PA(self.grad(x, y, z, frac), self.mu, self.lam)
        return tuple(P[i, 0] * nx + P[i, 1] * ny + P[i, 2] * nz for i in range(3))

    def aux(self):
        return [self.A, self.Al, self.min_J, self.peak]


def _size(desc):
    prob = Z3.make(desc)
    if hasattr(prob, "bbox"):
        lo, hi = prob.bbox
        return max(np.asarray(hi) - np.asarray(lo))
    return max(prob.a, getattr(prob, "T", 0.0))


def _strain(G):
    F = G + np.eye(3).reshape((3, 3) + (1,) * (G.ndim - 2))
    E = 0.5 * (np.einsum("ki...,kj...->ij...", F, F) - np.eye(3).reshape((3, 3) + (1,) * (G.ndim - 2)))
    return np.linalg.eigvalsh(np.moveaxis(E, (0, 1), (-2, -1))).max(-1)


# ------------------------------------------------------------------ solve and errors ------------------------
def _ref_quadrature(prob, n):
    import skfem as fem
    msh, el = (prob.build_mesh(n) if hasattr(prob, "bbox") else prob.build_mesh(n, None, "P2"))
    return fem.Basis(msh, el, intorder=4).global_coordinates().value.reshape(3, -1)


START = "exact"     # 22 Dec 2026 (post hoc): Newton at the full load from the exact interpolant first (round_ms.START)


def solve(prob, n, field):
    prob.mms_start = START
    row = prob.solve(n, mms=field) if hasattr(prob, "bbox") else prob.solve(n, None, "P2", mms=field)
    if row.get("failed"):
        raise RuntimeError("3D MMS solve failed")
    return row


def nodal(prob, desc):
    import skfem as fem
    sol = prob.last_solution
    msh, b, u = sol["msh"], sol["b"], sol["u"]
    bs = fem.Basis(msh, fem.ElementTetP2(), intorder=4)
    nodes, elems = bs.doflocs.T.copy(), bs.element_dofs.T.copy()
    vmap = np.zeros((bs.N, 3), int)
    for i in range(10):
        for c in range(3):
            vmap[bs.element_dofs[i], c] = b.element_dofs[3 * i + c]
    return nodes, elems, u[vmap], Z3.node_flags(prob, desc, msh, bs, nodes)


def errors(nodes, elems, un, field, ref=None):
    o = Z3.fe_ops3d(nodes, elems)
    xq = (o["N"] @ nodes).T
    w = o["w"]
    ue = np.array(field.u(*xq))
    ge = field.grad(*xq)
    Pe, _, _ = nh_PA(ge, field.mu, field.lam)

    def meas(f):
        return (np.array([o["N"] @ f[:, c] for c in range(3)]),
                np.array([[o[g] @ f[:, c] for g in ("Gx", "Gy", "Gz")] for c in range(3)]))

    def rel(a, b_):
        sq = lambda t: (t.reshape(-1, t.shape[-1]) ** 2).sum(0)       # noqa: E731
        return float(np.sqrt((sq(a - b_) @ w) / (sq(b_) @ w)))
    uh, gh = meas(un)
    Ph, _, J = nh_PA(gh, field.mu, field.lam)
    out = {"rel_L2": rel(uh, ue), "rel_H1": rel(gh, ge), "nonfinite": float(np.mean(~(J > 0))),
           "stress_L2": rel(Ph, Pe) if np.all(J > 0) else None}
    if ref is not None:
        ur, gr = meas(ref)
        out.update({"vs_ref_rel_L2": rel(uh, ur), "vs_ref_rel_H1": rel(gh, gr)})
    return out


def _one(args):
    import warnings
    warnings.filterwarnings("ignore")
    cls, p, n, aux = args
    try:
        desc = Z3.CLASSES3D[cls]["description"](p)
        prob = Z3.make(desc)
        field = Field3(cls, p, prob, xq=None if aux is not None else _ref_quadrature(prob, Z3.LEVELS[cls]), aux=aux)
        if field.min_J <= 0:
            return None, f"manufactured field not admissible (min J {field.min_J:.2e})"
        t0 = time.perf_counter()
        row = solve(prob, n, field)
        sec = time.perf_counter() - t0
        nodes, elems, un, flags = nodal(prob, desc)
        return (nodes, elems.astype(np.int32), un, sec, row.get("load_steps"), field.aux(), flags,
                errors(nodes, elems, un, field)), None
    except Exception as e:                                     # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def data(cls, workers=8, n_train=100, n_test=20, log=print):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    d = os.path.join(Z3.DATA, cls)
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(OUT, cls), exist_ok=True)
    mf = os.path.join(OUT, cls, "manifest.json")
    man = json.load(open(mf)) if os.path.exists(mf) else {"class": cls, "level": Z3.LEVELS[cls], "splits": {}}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for split, n, seed in (("test", n_test, 2), ("train", n_train, 1)):
            f = os.path.join(d, f"{split}.npz")
            if split in man["splits"] and os.path.exists(f):
                continue
            Ps = Z3.sample_params(cls, n, seed)
            arr, secs, steps, aux, errs, kept, failed = {}, [], [], [], [], [], []
            for j, (r, e) in enumerate(ex.map(_one, [(cls, p, Z3.LEVELS[cls], None) for p in Ps])):
                if r is None:
                    failed.append([j, e])
                    log(f"{cls} {split} {j} EXCLUDED: {e}")
                    continue
                k = len(kept)
                kept.append(j)
                arr[f"nodes_{k}"], arr[f"elements_{k}"], arr[f"u_{k}"], arr[f"flags_{k}"] = r[0], r[1], r[2], r[6]
                secs.append(r[3])
                steps.append(r[4])
                aux.append(r[5])
                errs.append(r[7])
            np.savez_compressed(f, params=Ps[kept], level=Z3.LEVELS[cls], seconds=np.array(secs),
                                load_steps=np.array(steps), aux=np.array(aux), **arr)
            man["splits"][split] = {"n": len(kept), "n_requested": n, "excluded": failed,
                                    "cpu_seconds_total": float(sum(secs)), "reference_vs_exact": errs}
            json.dump(man, open(mf, "w"), indent=1, default=float)
            log(f"{cls} {split}: {len(kept)}/{n}")
        cf = os.path.join(OUT, cls, "fem_coarse.json")
        if not os.path.exists(cf):
            Z = np.load(os.path.join(d, "test.npz"))
            rows = []
            for n in COARSE[Z3.CLASSES3D[cls]["base"]]:
                for j, (r, e) in enumerate(ex.map(_one, [(cls, p, n, a) for p, a in zip(Z["params"], Z["aux"])])):
                    rows.append({"i": j, "n": n, **(r[7] | {"seconds": r[3], "n_nodes": len(r[0])} if r else {"failed": e})})
                log(f"{cls} coarse level {n} done")
            json.dump({"class": cls, "rows": rows}, open(cf, "w"), indent=0, default=float)
    return man


# ------------------------------------------------------------------ operators -------------------------------
def final(arch, cls, seed, device="cuda", log=print):
    path = os.path.join(OUT, cls, f"{arch}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    r = Z3.final(arch, cls, seed, device, log, out_dir=OUT)
    pred = os.path.join(OUT, cls, f"{arch}_{Z3.LOSS}_seed{seed}_pred.npz")
    if os.path.exists(pred):
        Z = np.load(os.path.join(Z3.DATA, cls, "test.npz"))
        P = np.load(pred)
        rows = []
        for i in range(len(Z["params"])):
            desc = Z3.CLASSES3D[cls]["description"](Z["params"][i])
            field = Field3(cls, Z["params"][i], Z3.make(desc), aux=Z["aux"][i])
            rows.append({"i": i, **errors(Z[f"nodes_{i}"], Z[f"elements_{i}"], P[f"pred_{i}"], field, ref=Z[f"u_{i}"])})
        out = {"arch": arch, "class": cls, "seed": seed, "exact_rows": rows,
               "exact_summary": {k: float(np.mean([x[k] for x in rows if x.get(k) is not None]))
                                 for k in ("rel_L2", "rel_H1", "stress_L2", "vs_ref_rel_L2", "vs_ref_rel_H1")
                                 if any(x.get(k) is not None for x in rows)},
               "train_seconds": r.get("train_seconds"), "inference_seconds_mean": r.get("inference_seconds_mean")}
        json.dump(out, open(path, "w"), indent=0, default=float)
        log(f"MS3 {cls} {arch} {seed}: {out['exact_summary']}")
        return out
    return r


def bench3d(cls, device="cuda", n_samples=5, log=print):
    """The optimised 3D solver (fem_fast3d, cuDSS) at the coarse levels and the reference level on test samples 1-5
    (sample 0 warm-up); its errors against the exact field are compared with the CPU solver's (fem_coarse.json)."""
    from omar_pfem.verification_agent import fem_fast3d as FF3
    path = os.path.join(OUT, cls, "bench3d.json")
    R = json.load(open(path)) if os.path.exists(path) else {"class": cls, "rows": []}
    done = {(r["n"], r["i"]) for r in R["rows"]}
    Z = np.load(os.path.join(Z3.DATA, cls, "test.npz"))
    for n in COARSE[Z3.CLASSES3D[cls]["base"]] + (Z3.LEVELS[cls],):
        for i in range(n_samples + 1):
            if (n, i) in done:
                continue
            p = Z["params"][i]
            desc = Z3.CLASSES3D[cls]["description"](p)
            prob = Z3.make(desc)
            field = Field3(cls, p, prob, aux=Z["aux"][i])
            try:
                u, sec, steps, S = FF3.solve_timed(prob, n, field, device)
                nodes, elems, un = FF3.nodal(S, u)
                R["rows"].append({"n": n, "i": i, "seconds": sec, "load_steps": steps, "n_dof": int(u.size),
                                  "warmup": i == 0, **errors(nodes, elems, un, field)})
            except Exception as e:                             # noqa: BLE001
                R["rows"].append({"n": n, "i": i, "failed": f"{type(e).__name__}: {str(e)[:150]}"})
            json.dump(R, open(path, "w"), indent=0, default=float)
        log(f"bench3d {cls} level {n} done")
    return R


def gpu(task, device="cuda", log=print):
    import traceback
    import torch
    log(f"MS3 task {task} on {os.uname()[1]}, {torch.cuda.get_device_name(0)}")
    for cls in json.load(open(PREREG))["classes"][task - 1::TASKS]:
        try:
            bench3d(cls, device, log=log)
        except Exception:                                      # noqa: BLE001
            log(f"FAILED bench3d {cls}")
            traceback.print_exc()
        for s in SEEDS:
            for a in ARCHS:
                try:
                    final(a, cls, s, device, log)
                except Exception:                              # noqa: BLE001
                    log(f"FAILED {a} {cls} {s}")
                    traceback.print_exc()


# ------------------------------------------------------------------ scoring --------------------------------
def summary(cls):
    mf, cf = os.path.join(OUT, cls, "manifest.json"), os.path.join(OUT, cls, "fem_coarse.json")
    if not (os.path.exists(mf) and os.path.exists(cf)):
        return None
    man = json.load(open(mf))
    ref = man["splits"]["test"]["reference_vs_exact"]
    rows = json.load(open(cf))["rows"]
    lv = sorted({r["n"] for r in rows})
    fem = {n: {k: float(np.mean([r[k] for r in rows if r["n"] == n and r.get(k) is not None])) for k in ("rel_L2", "rel_H1")}
           for n in lv}
    fem[Z3.LEVELS[cls]] = {k: float(np.mean([r[k] for r in ref])) for k in ("rel_L2", "rel_H1")}

    def op(a):
        R = [json.load(open(f)) for s in SEEDS for f in [os.path.join(OUT, cls, f"{a}_seed{s}.json")] if os.path.exists(f)]
        R = [r for r in R if "exact_summary" in r]
        return {k: float(np.mean([r["exact_summary"][k] for r in R])) for k in R[0]["exact_summary"]} if len(R) == len(SEEDS) else None
    return {"reference": fem[Z3.LEVELS[cls]], "fem": fem, "ops": {a: op(a) for a in ARCHS}}


def score():
    pre = json.load(open(PREREG))
    S = {c: summary(c) for c in pre["classes"]}
    use = [c for c, s in S.items() if s and all(s["ops"].get(a) for a in ARCHS)]
    sm = [c for c in use if c.endswith("smooth")]
    ok = len(use) >= pre["min_usable_classes"]
    out = {"frozen": pre["frozen"], "usable": use, "hypotheses": {}, "per_class": S}

    def H(name, k, n, num, den, pred):
        res = (k * den >= num * n) if ok and n else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}", "predicted": pred,
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}
    H("M3a", sum(S[c]["reference"]["rel_H1"] <= 1e-2 for c in sm), len(sm), 5, 6, True)
    H("M3b", sum(S[c]["ops"]["transolver_film"]["rel_L2"] <= 0.02 for c in sm), len(sm), 2, 3, True)
    H("M3c", sum(S[c]["ops"]["transolver_film"]["rel_H1"] < S[c]["ops"]["deeponet"]["rel_H1"] for c in use), len(use), 2, 3, True)
    cases = [(c, a, q) for c in use for a in ARCHS for q in ("L2", "H1")]
    H("M3d", sum(abs(S[c]["ops"][a][f"vs_ref_rel_{q}"] - S[c]["ops"][a][f"rel_{q}"]) <= 0.10 * S[c]["ops"][a][f"rel_{q}"]
                 for c, a, q in cases), len(cases), 4, 5, True)
    be = {}                                                  # 3D break-even of transolver_film (H1 vs exact)
    for c in use:
        bf = os.path.join(OUT, c, "bench3d.json")
        if not os.path.exists(bf):
            continue
        rows = [r for r in json.load(open(bf))["rows"] if not r.get("warmup") and "seconds" in r]
        t = {n: float(np.mean([r["seconds"] for r in rows if r["n"] == n])) for n in {r["n"] for r in rows}}
        R = [json.load(open(os.path.join(OUT, c, f"transolver_film_seed{s}.json"))) for s in SEEDS]
        fixed = 100 * t.get(Z3.LEVELS[c], np.nan) + float(np.mean([r["train_seconds"] for r in R]))
        t_inf = float(np.mean([r["inference_seconds_mean"] for r in R]))
        e = S[c]["ops"]["transolver_film"]["rel_H1"]
        lv = next((n for n in sorted(S[c]["fem"]) if S[c]["fem"][n]["rel_H1"] <= e), None)
        tf = t.get(lv if lv is not None else Z3.LEVELS[c], np.nan)
        be[c] = {"matched_level": lv, "t_fem": tf, "t_inf": t_inf, "fixed": fixed,
                 "break_even": fixed / (tf - t_inf) if tf > t_inf else float("inf"), "upper_bound": lv is None}
    out["break_even_film_H1"] = be
    H("M3e", sum(v["break_even"] <= 1e5 for v in be.values()), len(be), 1, 2, True)
    json.dump(out, open(os.path.join(HERE, "ms3_score.json"), "w"), indent=1, default=float)
    for k, v in out["hypotheses"].items():
        print(k, v["count"], v["threshold"], "->", v["verdict"])
    return out


def compact():
    for c in json.load(open(PREREG))["classes"]:
        s = summary(c)
        if not s:
            print(c, "| incomplete")
            continue
        line = [c, "fem " + " ".join(f"L{n}:{v['rel_L2']:.1e}/{v['rel_H1']:.1e}" for n, v in sorted(s["fem"].items()))]
        for a in ARCHS:
            o = s["ops"][a]
            line.append(f"{a[:4]} " + ("-" if not o else f"{o['rel_L2']:.1e}/{o['rel_H1']:.1e}"))
        print(" | ".join(line))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "data":
        for c in (json.load(open(PREREG))["classes"] if a.arg == "all" else [a.arg]):
            try:
                data(c, a.workers)
            except Exception as ex:                            # noqa: BLE001
                print(f"FAILED data {c}: {type(ex).__name__}: {str(ex)[:200]}")
    elif a.cmd == "gpu":
        gpu(int(a.arg), a.device)
    elif a.cmd == "compact":
        compact()
    elif a.cmd == "score":
        score()
