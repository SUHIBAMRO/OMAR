"""Round Z3 (20 Dec 2026): neural operators in three dimensions (Professor Rabczuk: 3D for the neural-operator
comparisons). Three parametrized 3D classes (extruded sections, compressible neo-Hookean, P2 tetrahedra), their
data, the FE operators of the 10-node tetrahedron, and the operator comparison with the architectures of no_zoo
that were extended to 3D (no_zoo.ARCHS_3D; DIM = 3; in 2D every model is unchanged).

    python -m omar_pfem.verification_agent.no_zoo3d data <class> [--n_train 100 --n_test 20]
    python -m omar_pfem.verification_agent.no_zoo3d final <arch> <class> --seed S [--device cuda]
    python -m omar_pfem.verification_agent.no_zoo3d compact
"""
import argparse
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "no_runs3d")
OUT = os.path.join(HERE, "no_zoo3d_runs")
E_MOD = 50.0


# ================================================================== classes =========================
def _t1(p):
    s, nu, load, T = (float(v) for v in p)
    return {"name": "T1_plate_hole_tension", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu, "thickness": T,
            "domain": {"outer": [[0, 0], [12, 0], [12, 4], [0, 4]], "holes": [{"circle": [6.0, 2.0, 0.8 * s]}]},
            "bcs": [{"segment": [[0, 0], [0, 4]], "type": "clamped"},
                    {"segment": [[12, 0], [12, 4]], "type": "traction", "t": [load, 0.0, 0.0]}],
            "points": {"u_tip": [12, 0, 0.0, "x"]}}


def _t2(p):
    s, nu, load, T = (float(v) for v in p)
    L = 12.0
    tz = load * E_MOD * T ** 2 / (4 * L ** 2)          # load = tip deflection / L of the linear cantilever
    d = 0.8 * s
    return {"name": "T2_notched_bending", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu, "thickness": T,
            "domain": {"outer": [[0, 0], [L, 0], [L, 3], [6.5, 3], [6.0, 3 - d], [5.5, 3], [0, 3]], "holes": []},
            "bcs": [{"segment": [[0, 0], [0, 3]], "type": "clamped"},
                    {"segment": [[L, 0], [L, 3]], "type": "traction", "t": [0.0, 0.0, tz]}],
            "points": {"w_tip": [L, 0, 0.0, "z"]}}


def _t3(p):
    s, nu, load, T = (float(v) for v in p)
    L = 16.0
    ty = 0.12 * load                                     # in-plane shear: tip deflection about 0.1 L at load 1
    tz = 0.004 * load * T ** 2 * E_MOD / 50.0           # out-of-plane: tip deflection about 0.08 L at load 1
    return {"name": "T3_two_holes_shear_twist", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu, "thickness": T,
            "domain": {"outer": [[0, 0], [L, 0], [L, 5], [0, 5]],
                       "holes": [{"circle": [5.0, 2.5, 0.9 * s]}, {"circle": [11.0, 2.5, 0.7 * s]}]},
            "bcs": [{"segment": [[0, 0], [0, 5]], "type": "clamped"},
                    {"segment": [[L, 0], [L, 5]], "type": "traction", "t": [0.0, ty, tz]}],
            "points": {"v_tip": [L, 0, 0.0, "y"], "w_tip": [L, 0, 0.0, "z"]}}


NAMES = ("s", "nu", "load", "T")
CLASSES3D = {
    "T1_plate_hole_tension": {"description": _t1, "box": {"s": (0.7, 1.3), "nu": (0.2, 0.45), "load": (0.3, 1.2), "T": (0.5, 1.5)}},
    "T2_notched_bending": {"description": _t2, "box": {"s": (0.6, 1.4), "nu": (0.2, 0.45), "load": (0.02, 0.1), "T": (0.6, 1.4)}},
    "T3_two_holes_shear_twist": {"description": _t3, "box": {"s": (0.7, 1.3), "nu": (0.2, 0.45), "load": (0.25, 1.0), "T": (0.6, 1.4)}},
}
# mesh level of the 3D data (P2 tetrahedra), chosen from a level sweep at the largest load before any data existed:
# T1 n 6->8: energy 1.3e-3, tip 1.5e-3 (4851 nodes, 10 s); T2 n 12->16: 4.4e-3 (3029 nodes, 7 s); T3 n 6->8: energy
# 1.2e-2, tip 4.6e-3 (7137 nodes, up to 190 s and 16 load steps). The operators are compared with the FE solution at
# this level; its discretisation error is reported with the results (a 1e-4 reference as in 2D is not affordable in 3D)
LEVELS = {"T1_plate_hole_tension": 8, "T2_notched_bending": 12, "T3_two_holes_shear_twist": 8}
ELEMENT = "P2"


def sample_params(cls, n, seed):
    """Latin-hypercube samples of the class box."""
    box = CLASSES3D[cls]["box"]
    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((len(NAMES), n)), axis=1).T + rng.random((n, len(NAMES)))) / n
    lo = np.array([box[k][0] for k in NAMES])
    hi = np.array([box[k][1] for k in NAMES])
    return lo + u * (hi - lo)


# ================================================================== FE operators ====================
def fe_ops3d(nodes, elems, order=4):
    """Isoparametric 10-node tetrahedron operators at the quadrature points (scipy CSR): values N, gradients Gx,
    Gy, Gz and weights w. Node order of scikit-fem's ElementTetP2: 4 vertices, then the edges (0,1), (1,2), (0,2),
    (0,3), (1,3), (2,3) (checked in check_ops())."""
    import scipy.sparse as sp
    from skfem.quadrature import get_quadrature
    from skfem.refdom import RefTet
    Xq, Wq = get_quadrature(RefTet, order)
    x, y, z = Xq
    l = [1 - x - y - z, x, y, z]
    dl = [np.array([-1.0, -1.0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
    N = [li * (2 * li - 1) for li in l] + [4 * l[i] * l[j] for i, j in edges]
    dN = [np.outer(dl[i], 4 * l[i] - 1) for i in range(4)] + [4 * (np.outer(dl[i], l[j]) + np.outer(dl[j], l[i]))
                                                               for i, j in edges]      # each (3, q)
    N, dN = np.array(N), np.array(dN)                                          # (10, q), (10, 3, q)
    Xe = nodes[elems]                                                          # (ne, 10, 3)
    J = np.einsum("eac,adq->eqcd", Xe, dN)                                      # (ne, q, 3, 3): dX_c / dxi_d
    det = np.linalg.det(J)
    Jinv = np.linalg.inv(J)                                                     # dxi / dX
    g = np.einsum("adq,eqdc->eacq", dN, Jinv)                                   # (ne, 10, 3, q): dN_a / dX_c
    ne, nq = det.shape
    rows = np.repeat(np.arange(ne * nq).reshape(ne, 1, nq), 10, 1)
    cols = np.repeat(elems[:, :, None], nq, 2)
    shape = (ne * nq, len(nodes))

    def mat(v):
        return sp.csr_matrix((v.ravel(), (rows.ravel(), cols.ravel())), shape=shape)
    return {"N": mat(np.broadcast_to(N[None], (ne, 10, nq))), "Gx": mat(g[:, :, 0]), "Gy": mat(g[:, :, 1]),
            "Gz": mat(g[:, :, 2]), "w": (np.abs(det) * Wq[None]).ravel()}


def boundary_flags3d(desc, nodes):
    """(Nn, 3): on the clamped face, on the loaded face, on another boundary (side faces, holes, z faces)."""
    from omar_pfem.verification_agent.no_zoo import boundary_flags
    a = max(np.ptp(np.asarray(desc["domain"]["outer"], float), axis=0))
    d2 = {"domain": desc["domain"], "bcs": [b for b in desc["bcs"] if "segment" in b]}
    f = boundary_flags(d2, nodes[:, :2], a)
    T = desc["thickness"]
    zf = (np.abs(nodes[:, 2]) < 1e-6 * a) | (np.abs(nodes[:, 2] - T) < 1e-6 * a)
    f[zf & (f[:, 0] == 0) & (f[:, 1] == 0), 2] = 1
    return f


# ================================================================== data ============================
def solve(cls, p):
    """One 3D sample: nodes (Nn, 3), P2 tetrahedra (ne, 10), nodal displacement (Nn, 3), seconds, load steps."""
    import skfem as fem
    from omar_pfem.verification_agent import geometry3d as G3
    prob = G3.make(CLASSES3D[cls]["description"](p))
    t0 = time.perf_counter()
    row = prob.solve(LEVELS[cls], None, ELEMENT)
    sec = time.perf_counter() - t0
    if row.get("failed"):
        raise RuntimeError(f"3D solve failed: {row.get('reason', row.get('newton', ''))}"[:200])
    sol = prob.last_solution
    msh, b, u = sol["msh"], sol["b"], sol["u"]
    bs = fem.Basis(msh, fem.ElementTetP2(), intorder=b.intorder if hasattr(b, "intorder") else 4)
    nodes = bs.doflocs.T.copy()
    elems = bs.element_dofs.T.copy()
    vmap = np.zeros((bs.N, 3), int)
    for i in range(10):
        for c in range(3):
            vmap[bs.element_dofs[i], c] = b.element_dofs[3 * i + c]
    return nodes, elems, u[vmap], sec, row["load_steps"], {k: row[k] for k in row if isinstance(row[k], float)}


def _one(args):
    import warnings
    warnings.filterwarnings("ignore")
    cls, p = args
    try:
        return solve(cls, p)
    except Exception as e:                                  # noqa: BLE001
        return str(e)[:200]


def data(cls, n_train=100, n_test=20, workers=4, log=print):
    """Train/test npz of a 3D class (resumable per split)."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    os.makedirs(os.path.join(DATA, cls), exist_ok=True)
    for split, n, seed in (("test", n_test, 2), ("train", n_train, 1)):
        path = os.path.join(DATA, cls, f"{split}.npz")
        if os.path.exists(path):
            continue
        P = sample_params(cls, n, seed)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_one, [(cls, p) for p in P]))
        arr, kept, fails, secs, steps = {}, [], [], [], []
        for i, r in enumerate(res):
            if isinstance(r, str):
                fails.append([i, r])
                continue
            k = len(kept)
            arr[f"nodes_{k}"], arr[f"elements_{k}"], arr[f"u_{k}"] = r[0], r[1].astype(np.int32), r[2]
            kept.append(i)
            secs.append(r[3])
            steps.append(r[4])
        np.savez_compressed(path, params=P[kept], level=LEVELS[cls], seconds=np.array(secs), load_steps=np.array(steps),
                            **arr)
        json.dump({"class": cls, "split": split, "n": n, "kept": len(kept), "failures": fails,
                   "seconds": time.time() - t0, "solve_seconds_mean": float(np.mean(secs)) if secs else None,
                   "nodes_mean": float(np.mean([len(arr[f"nodes_{k}"]) for k in range(len(kept))])) if kept else None},
                  open(os.path.join(DATA, cls, f"{split}_manifest.json"), "w"), indent=1)
        log(f"{cls} {split}: {len(kept)}/{n} samples, {len(fails)} failed, {time.time() - t0:.0f} s")


def check_ops(cls="T1_plate_hole_tension"):
    """The 10-node operators against scikit-fem on one solved sample: volume, L2 and H1 norms of the solution."""
    import skfem as fem
    from omar_pfem.verification_agent import geometry3d as G3
    box = CLASSES3D[cls]["box"]
    p = [np.mean(box[k]) for k in NAMES]
    prob = G3.make(CLASSES3D[cls]["description"](p))
    row = prob.solve(LEVELS[cls], None, ELEMENT)
    sol = prob.last_solution
    b, u = sol["b"], sol["u"]
    nodes, elems, un, _, _, _ = solve(cls, p)
    o = fe_ops3d(nodes, elems)
    Uf = b.interpolate(u)
    l2_sk = float(np.sqrt((sum(Uf.value[i] ** 2 for i in range(3)) * b.dx).sum()))
    h1_sk = float(np.sqrt((sum(Uf.grad[i, j] ** 2 for i in range(3) for j in range(3)) * b.dx).sum()))
    l2 = float(np.sqrt(sum(((o["N"] @ un[:, c]) ** 2) @ o["w"] for c in range(3))))
    h1 = float(np.sqrt(sum(((o[g] @ un[:, c]) ** 2) @ o["w"] for c in range(3) for g in ("Gx", "Gy", "Gz"))))
    vol = float(o["w"].sum())
    out = {"class": cls, "nodes": len(nodes), "elements": len(elems), "volume_ops": vol, "volume_exact": prob.volume(),
           "L2_ops": l2, "L2_skfem": l2_sk, "H1_ops": h1, "H1_skfem": h1_sk, "load_steps": row["load_steps"],
           "seconds": row.get("wall_clock_s")}
    print(json.dumps(out, indent=1))
    return out


# ================================================================== operators =======================
ARCHS = ("deeponet", "deeponet_ff", "transolver_film", "lno", "mgn_t")
# the configurations tuned in 2D (round Z HPO, stored in no_zoo_runs/final/class_A/<arch>_l2_seed0.json); used
# unchanged in 3D, so that no architecture gets an extra tuning budget
CFG2D = {"deeponet": {"lr": 0.003, "wd": 0.0, "batch": 4, "width": 64, "depth": 6},
         "deeponet_ff": {"lr": 0.003, "wd": 0.0, "batch": 4, "width": 128, "depth": 3, "ff_features": 64, "ff_sigma": 1.0},
         "transolver_film": {"lr": 0.003, "wd": 1e-05, "batch": 1, "width": 64, "layers": 5, "slices": 32, "mlp_ratio": 2},
         "lno": {"lr": 0.003, "wd": 1e-05, "batch": 4, "width": 128, "layers": 6, "latents": 128},
         "mgn_t": {"lr": 0.001, "wd": 0.0001, "batch": 1, "width": 192, "slices": 64}}
EPOCHS = 400
LOSS = "l2h1"


class ClassData3D:
    """The interface of no_zoo.ClassData for a 3D class (train/test samples with inputs, targets, operators)."""

    def __init__(self, cls, n_train=None):
        self.cls = cls
        box = CLASSES3D[cls]["box"]
        lo = np.array([box[k][0] for k in NAMES])
        hi = np.array([box[k][1] for k in NAMES])
        desc = CLASSES3D[cls]["description"]
        self.samples = {}
        for split in ("train", "test"):
            Z = np.load(os.path.join(DATA, cls, f"{split}.npz"))
            n = len(Z["params"]) if (split == "test" or n_train is None) else min(n_train, len(Z["params"]))
            out = []
            for i in range(n):
                x, e, u, p = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"], Z["params"][i]
                d = desc(p)
                ext = np.ptp(np.asarray(d["domain"]["outer"], float), axis=0).max()
                out.append({"x": x, "e": e, "u": u, "p": p, "desc": d,
                            "xn": (x / ext).astype(np.float32), "pn": ((p - lo) / (hi - lo)).astype(np.float32),
                            "flags": boundary_flags3d(d, x), "ops": fe_ops3d(x, e)})
            self.samples[split] = out
        self.scale = float(np.sqrt(np.mean(np.concatenate([s["u"].ravel() ** 2 for s in self.samples["train"]]))))
        self.n_par = len(NAMES)


def qoi3d(s, u_pred):
    """Relative errors of a nodal prediction of a 3D sample: L2, H1 seminorm, strain energy, Cauchy stress (L2),
    tip displacement(s)."""
    o, w = s["ops"], s["ops"]["w"]
    d = s["desc"]
    E, nu = d["E"], d["nu"]
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))

    def fields(u):
        G = np.array([[o[g] @ u[:, c] for g in ("Gx", "Gy", "Gz")] for c in range(3)])     # (3, 3, q)
        F = G + np.eye(3)[:, :, None]
        J = np.linalg.det(np.moveaxis(F, -1, 0))
        with np.errstate(all="ignore"):
            lnJ = np.log(np.where(J > 0, J, np.nan))
            Bm = np.einsum("ikq,jkq->ijq", F, F)
            sig = (mu * (Bm - np.eye(3)[:, :, None]) + lam * lnJ * np.eye(3)[:, :, None]) / J
            W = mu / 2 * (np.einsum("ijq,ijq->q", F, F) - 3 - 2 * lnJ) + lam / 2 * lnJ ** 2
        return G, sig, W, J
    Gr, sr, Wr, _ = fields(s["u"])
    Gp, sp_, Wp, Jp = fields(u_pred)
    val = lambda u: np.array([o["N"] @ u[:, c] for c in range(3)])
    vr, vp = val(s["u"]), val(u_pred)
    out = {"rel_L2": float(np.sqrt((((vp - vr) ** 2).sum(0)) @ w / (((vr ** 2).sum(0)) @ w))),
           "rel_H1": float(np.sqrt((((Gp - Gr) ** 2).sum((0, 1))) @ w / (((Gr ** 2).sum((0, 1))) @ w))),
           "energy": float(abs(np.nansum(Wp * w) - (Wr * w).sum()) / abs((Wr * w).sum())),
           "stress_L2": float(np.sqrt(np.nansum(((sp_ - sr) ** 2).sum((0, 1)) * w) / ((((sr ** 2).sum((0, 1))) * w).sum()))),
           "nonfinite_stress_fraction": float(np.mean(~(Jp > 0)))}
    for name, (px, py, pz, comp) in d.get("points", {}).items():
        j = int(np.argmin(np.linalg.norm(s["x"] - np.array([px, py, pz]), axis=1)))
        c = "xyz".index(comp)
        out[name] = float(abs(u_pred[j, c] - s["u"][j, c]) / abs(s["u"][j, c]))
    return out


def final(arch, cls, seed, device="cuda", log=print, epochs=EPOCHS, n_train=None, out_dir=None):
    from omar_pfem.verification_agent import no_zoo as Z
    Z.DIM = 3
    out_dir = out_dir or OUT
    os.makedirs(os.path.join(out_dir, cls), exist_ok=True)
    path = os.path.join(out_dir, cls, f"{arch}_{LOSS}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = ClassData3D(cls, n_train)
    cfg = CFG2D[arch]
    pred = path[:-5] + "_pred.npz"
    r = Z.train_eval(D, arch, cfg, np.arange(len(D.samples["train"])), "test", range(len(D.samples["test"])),
                     epochs, seed, device, loss=LOSS, log=log, save_pred=pred)
    if not r.get("diverged"):
        P = np.load(pred)
        rows = [qoi3d(s, P[f"pred_{i}"]) for i, s in enumerate(D.samples["test"])]
        r["qoi_rows"] = rows
        r["qoi_mean"] = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    r |= {"arch": arch, "class": cls, "seed": seed, "loss": LOSS, "cfg": cfg, "epochs": epochs,
          "n_train": len(D.samples["train"]), "nodes_mean": float(np.mean([len(s["x"]) for s in D.samples["test"]]))}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"FINAL3D {cls} {arch} seed {seed}: L2 {r.get('mean_rel_L2', float('nan')):.3e} H1 {r.get('mean_rel_H1', float('nan')):.3e}")
    return r


def compact(out_dir=None):
    out_dir = out_dir or OUT
    for f in sorted(glob.glob(os.path.join(out_dir, "*", "*_seed*.json"))):
        r = json.load(open(f))
        q = r.get("qoi_mean", {})
        g = lambda k: f"{q[k]:.3e}" if k in q else "-"
        print("Z3", r["class"], r["arch"], r["seed"], "DIVERGED" if r.get("diverged") else
              f"{r['mean_rel_L2']:.3e} {r['mean_rel_H1']:.3e} {g('energy')} {g('stress_L2')} {g('nonfinite_stress_fraction')}",
              r.get("n_param"), f"{r.get('train_seconds', 0):.0f}", f"{r.get('inference_seconds_mean', 0):.4f}",
              r.get("n_train"), f"{r.get('nodes_mean', 0):.0f}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    x = ap.parse_args()
    if x.cmd == "data":
        data(x.a, x.n_train, x.n_test, x.workers)
    elif x.cmd == "final":
        final(x.a, x.b, x.seed, x.device)
    elif x.cmd == "compact":
        compact()
    elif x.cmd == "check":
        check_ops(x.a or "T1_plate_hole_tension")
