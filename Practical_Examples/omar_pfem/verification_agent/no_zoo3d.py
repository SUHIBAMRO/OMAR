"""Round Z3 (20 Dec 2026): neural operators in three dimensions (Professor Rabczuk: 3D for the neural-operator
comparisons). Six parametrized 3D classes (compressible neo-Hookean, P2 tetrahedra; see CLASSES3D), their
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
# 20 Dec (Omar: genuinely different 3D problems; the first draft had three extruded plates): one extruded plate as
# the link to the 2D classes, three problems from the 3D examples of Samaniego, ..., Rabczuk (CMAME 2020, the energy
# approach: cube with a spherical hole in tension, twisted hyperelastic cuboid, hollow sphere under internal
# pressure), the grooved shaft of the paper's 3D case and an L-bracket held at a bolt hole. Built with geometry3d
# (extruded) and general3d (constructive solid geometry), compressible neo-Hookean, E = 50, P2 tetrahedra.
def _t1(p):
    s, nu, load, T = (float(v) for v in p)
    return {"name": "T1_plate_hole_tension", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu, "thickness": T,
            "domain": {"outer": [[0, 0], [12, 0], [12, 4], [0, 4]], "holes": [{"circle": [6.0, 2.0, 0.8 * s]}]},
            "bcs": [{"segment": [[0, 0], [0, 4]], "type": "clamped"},
                    {"segment": [[12, 0], [12, 4]], "type": "traction", "t": [load, 0.0, 0.0]}],
            "points": {"u_tip": [12, 0, 0.0, "x"]}}


def _cube_cavity(p):
    """One eighth of a cube (side 4) with a central spherical cavity, uniaxial tension (Samaniego et al. 2020)."""
    s, nu, load, hz = (float(v) for v in p)
    return {"name": "C2_cube_spherical_cavity", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu,
            "geometry": [{"op": "add", "shape": {"box": [0, 0, 0, 2.0, 2.0, hz]}},
                         {"op": "cut", "shape": {"sphere": [0, 0, 0, 0.8 * s]}}],
            "bcs": [{"select": {"plane": ["x", 0]}, "type": "symmetry"}, {"select": {"plane": ["y", 0]}, "type": "symmetry"},
                    {"select": {"plane": ["z", 0]}, "type": "symmetry"},
                    {"select": {"plane": ["x", 2.0]}, "type": "traction", "t": [load, 0.0, 0.0]}],
            "probes": {"u_end": [2.0, 0.0, 0.0, "x"]}}


def _twisted_cuboid(p):
    """Hyperelastic cuboid clamped at x = 0 and twisted at x = L by a prescribed rotation about its axis
    (Samaniego et al. 2020, after the FEniCS hyperelasticity demo; without their body force and side tractions)."""
    theta, nu, L, W = (float(v) for v in p)
    return {"name": "C3_twisted_cuboid", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu,
            "geometry": [{"op": "add", "shape": {"box": [0, 0, 0, L, W, 1.0]}}],
            "bcs": [{"select": {"plane": ["x", 0]}, "type": "clamped"},
                    {"select": {"plane": ["x", L]}, "type": "rotation", "axis": [1, 0, 0], "center": [L, W / 2, 0.5],
                     "angle": theta}],
            "probes": {"v_mid": [L / 2, 0.0, 0.0, "y"], "w_mid": [L / 2, 0.0, 0.0, "z"]}}


def _hollow_sphere(p):
    """One eighth of a hollow sphere (inner radius 1) under internal dead pressure (Samaniego et al. 2020)."""
    Ra, nu, pr = (float(v) for v in p)
    return {"name": "C4_hollow_sphere_pressure", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu,
            "geometry": [{"op": "add", "shape": {"sphere": [0, 0, 0, Ra]}}, {"op": "cut", "shape": {"sphere": [0, 0, 0, 1.0]}},
                         {"op": "intersect", "shape": {"box": [0, 0, 0, Ra, Ra, Ra]}}],
            "bcs": [{"select": {"plane": ["x", 0]}, "type": "symmetry"}, {"select": {"plane": ["y", 0]}, "type": "symmetry"},
                    {"select": {"plane": ["z", 0]}, "type": "symmetry"},
                    {"select": {"sphere": [0, 0, 0, 1.0]}, "type": "pressure", "p": pr}],
            "probes": {"ur_inner": [1.0, 0.0, 0.0, "x"], "ur_outer": [Ra, 0.0, 0.0, "x"]}}


def _grooved_shaft(p):
    """Round shaft (radius 1, length 6) with a rectangular circumferential groove at mid-length, clamped at z = 0,
    end traction = axial tension plus a lateral (bending) component (the type of the paper's 3D case)."""
    d, nu, ta, tb = (float(v) for v in p)
    w = 0.5
    return {"name": "C5_grooved_shaft", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu,
            "geometry": [{"op": "add", "shape": {"cylinder": [0, 0, 0, 0, 0, 6.0, 1.0]}},
                         {"op": "cut", "shape": {"cylinder": [0, 0, 3.0 - w / 2, 0, 0, w, 1.5]}},
                         {"op": "add", "shape": {"cylinder": [0, 0, 3.0 - w / 2, 0, 0, w, 1.0 - d]}}],
            "bcs": [{"select": {"plane": ["z", 0]}, "type": "clamped"},
                    {"select": {"plane": ["z", 6.0]}, "type": "traction", "t": [tb, 0.0, ta]}],
            "probes": {"w_end": [1.0, 0.0, 6.0, "z"], "u_end": [1.0, 0.0, 6.0, "x"]}}


def _l_bracket(p):
    """L-bracket: base plate 4 x 3 x 0.5 held at a bolt hole (hole surface clamped), upright 0.5 x 3 x 4 loaded at
    its top by a traction with an out-of-plane and an in-plane component (bending and twist about the bolt)."""
    r, nu, tx, ratio = (float(v) for v in p)
    return {"name": "C6_L_bracket_bolt", "dim": 3, "material": "neo_hookean", "E": E_MOD, "nu": nu,
            "geometry": [{"op": "add", "shape": {"box": [0, 0, 0, 4.0, 3.0, 0.5]}},
                         {"op": "add", "shape": {"box": [3.5, 0, 0, 0.5, 3.0, 4.0]}},
                         {"op": "cut", "shape": {"cylinder": [1.0, 1.5, -0.1, 0, 0, 0.7, r]}}],
            "bcs": [{"select": {"cylinder": [1.0, 1.5, 0.0, 0, 0, 1, r]}, "type": "clamped"},
                    {"select": {"plane": ["z", 4.0]}, "type": "traction", "t": [-tx, ratio * tx, 0.0]}],
            "probes": {"u_top": [3.5, 0.0, 4.0, "x"], "v_top": [3.5, 0.0, 4.0, "y"]}}


CLASSES3D = {
    "T1_plate_hole_tension": {"description": _t1, "names": ("s", "nu", "load", "T"),
                              "box": {"s": (0.7, 1.3), "nu": (0.2, 0.45), "load": (0.3, 1.2), "T": (0.5, 1.5)}},
    "C2_cube_spherical_cavity": {"description": _cube_cavity, "names": ("s", "nu", "load", "hz"),
                                 "box": {"s": (0.6, 1.2), "nu": (0.2, 0.45), "load": (1.0, 4.0), "hz": (1.5, 3.0)}},
    "C3_twisted_cuboid": {"description": _twisted_cuboid, "names": ("theta", "nu", "L", "W"),
                          "box": {"theta": (20.0, 60.0), "nu": (0.2, 0.45), "L": (1.0, 1.5), "W": (0.8, 1.2)}},
    "C4_hollow_sphere_pressure": {"description": _hollow_sphere, "names": ("Ra", "nu", "p"),
                                  "box": {"Ra": (2.0, 4.0), "nu": (0.2, 0.45), "p": (1.0, 5.0)}},
    "C5_grooved_shaft": {"description": _grooved_shaft, "names": ("d", "nu", "ta", "tb"),
                         "box": {"d": (0.15, 0.4), "nu": (0.2, 0.45), "ta": (0.5, 2.0), "tb": (0.02, 0.1)}},
    "C6_L_bracket_bolt": {"description": _l_bracket, "names": ("r", "nu", "tx", "ratio"),
                          "box": {"r": (0.3, 0.6), "nu": (0.2, 0.45), "tx": (0.005, 0.03), "ratio": (0.0, 2.0)}},
}
# mesh level of each class (P2 tetrahedra), chosen from a level sweep at the largest load before any data existed;
# relative change of the strain energy to the next coarser level (nodes, seconds per sample): T1 8: 1.3e-3 (4851,
# 10 s); C2 6: 6.3e-5 (5052, 9 s); C3 10: 1.1e-3 (5515, 52 s, 16 load steps at 60 degrees); C4 4: 1.5e-3 (7283, 12 s;
# against the exact radial solution 6e-4 at level 4, 8e-5 at 8); C5 6: 9.3e-3 (10097, 27 s; sharp groove corners);
# C6 8: 1.1e-2 (5875, 19 s; singular edges at the clamped bolt hole). The operators are compared with the FE
# solution at this level; its discretisation error is reported with the results (a 1e-4 reference as in 2D is not
# affordable in 3D).
LEVELS = {"T1_plate_hole_tension": 8, "C2_cube_spherical_cavity": 6, "C3_twisted_cuboid": 10,
          "C4_hollow_sphere_pressure": 4, "C5_grooved_shaft": 6, "C6_L_bracket_bolt": 8}
ELEMENT = "P2"


def names(cls):
    return CLASSES3D[cls]["names"]


def make(desc):
    """The 3D problem of a description: general3d for constructive solid geometry, geometry3d for extrusions."""
    if "geometry" in desc:
        from omar_pfem.verification_agent import general3d as G
        return G.General3D({k: v for k, v in desc.items() if k != "probes"})
    from omar_pfem.verification_agent import geometry3d as G3
    return G3.make(desc)


def sample_params(cls, n, seed):
    """Latin-hypercube samples of the class box."""
    box, nm = CLASSES3D[cls]["box"], names(cls)
    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((len(nm), n)), axis=1).T + rng.random((n, len(nm)))) / n
    lo = np.array([box[k][0] for k in nm])
    hi = np.array([box[k][1] for k in nm])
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
def _solve_level(prob, n):
    return prob.solve(n) if "geometry" in prob.desc else prob.solve(n, None, ELEMENT)


def node_flags(prob, desc, msh, bs, nodes):
    """(Nn, 3) boundary flags from the solver's own boundary sets: on a Dirichlet support (clamped, symmetry,
    rotation), on a loaded face (traction, pressure), on another boundary face."""
    if "geometry" not in desc:
        return boundary_flags3d(desc, nodes)
    f = np.zeros((len(nodes), 3), np.float32)
    bf = msh.boundary_facets()
    sets, free = prob.facet_sets(msh, bf)
    for bc, idx in zip(prob.desc["bcs"], sets):
        if len(idx):
            k = 0 if bc["type"] in ("clamped", "symmetry", "rotation") else 1
            f[bs.get_dofs(facets=bf[idx]).all(), k] = 1
    if free.any():
        other = np.zeros(len(nodes), bool)
        other[bs.get_dofs(facets=bf[free]).all()] = True
        f[other & (f[:, 0] == 0) & (f[:, 1] == 0), 2] = 1
    return f


def solve(cls, p):
    """One 3D sample: nodes (Nn, 3), P2 tetrahedra (ne, 10), nodal displacement (Nn, 3), seconds, load steps,
    float quantities of the solver row, boundary flags (Nn, 3)."""
    import skfem as fem
    desc = CLASSES3D[cls]["description"](p)
    prob = make(desc)
    t0 = time.perf_counter()
    row = _solve_level(prob, LEVELS[cls])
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
    return (nodes, elems, u[vmap], sec, row["load_steps"], {k: row[k] for k in row if isinstance(row[k], float)},
            node_flags(prob, desc, msh, bs, nodes))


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
            arr[f"flags_{k}"] = r[6]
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
    p = [np.mean(box[k]) for k in names(cls)]
    prob = make(CLASSES3D[cls]["description"](p))
    row = _solve_level(prob, LEVELS[cls])
    sol = prob.last_solution
    b, u = sol["b"], sol["u"]
    nodes, elems, un = solve(cls, p)[:3]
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
        lo = np.array([box[k][0] for k in names(cls)])
        hi = np.array([box[k][1] for k in names(cls)])
        desc = CLASSES3D[cls]["description"]
        self.samples = {}
        for split in ("train", "test"):
            Z = np.load(os.path.join(DATA, cls, f"{split}.npz"))
            n = len(Z["params"]) if (split == "test" or n_train is None) else min(n_train, len(Z["params"]))
            out = []
            for i in range(n):
                x, e, u, p = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"], Z["params"][i]
                d = desc(p)
                ext = float(np.ptp(x, axis=0).max())                           # largest extent of the body
                out.append({"x": x, "e": e, "u": u, "p": p, "desc": d,
                            "xn": (x / ext).astype(np.float32), "pn": ((p - lo) / (hi - lo)).astype(np.float32),
                            "flags": Z[f"flags_{i}"] if f"flags_{i}" in Z else boundary_flags3d(d, x),
                            "ops": fe_ops3d(x, e)})
            self.samples[split] = out
        self.scale = float(np.sqrt(np.mean(np.concatenate([s["u"].ravel() ** 2 for s in self.samples["train"]]))))
        self.n_par = len(names(cls))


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
    for name, (px, py, pz, comp) in {**d.get("points", {}), **d.get("probes", {})}.items():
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
