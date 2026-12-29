"""Round LS, phase 0b probe (30 Dec 2026, run locally on 4 CPUs; python ls_probe.py <class> <levels> <max dofs for the direct solver>): how a 3D P2 (tet10) elasticity system scales with the level, direct (SuperLU) against algebraic
multigrid (pyamg smoothed aggregation with the six rigid-body modes) + CG. Linear tangent at u = 0 of the grooved
shaft C5 and the L-bracket C6 (mid parameters), clamped boundary from the class description."""
import json, os, resource, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import skfem as fem
from skfem.models.elasticity import linear_elasticity, lame_parameters
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from omar_pfem.verification_agent import no_zoo3d as Z

cls, levels, direct_max = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], int(sys.argv[3])
box = Z.CLASSES3D[cls]["box"]; p = [0.5 * (a + b) for a, b in box.values()]
desc = Z.CLASSES3D[cls]["description"](p)
prob = Z.make(desc)
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
out = []
for n in levels:
    t0 = time.time(); msh, el = prob.build_mesh(n); tm = time.time() - t0
    ib = fem.Basis(msh, fem.ElementVector(el), intorder=4)
    lam, mu = lame_parameters(Z.E_MOD, p[1])
    t0 = time.time(); K = linear_elasticity(lam, mu).assemble(ib).tocsr(); ta = time.time() - t0
    # clamped / symmetry DOFs: the first clamped selector of the description, else the three symmetry planes
    X = ib.doflocs
    sel = None
    for b in desc["bcs"]:
        s = b["select"]
        if b["type"] == "clamped" and "plane" in s:
            ax = "xyz".index(s["plane"][0]); sel = np.where(np.abs(X[ax] - s["plane"][1]) < 1e-8 * prob.a)[0]; break
        if b["type"] == "clamped" and "cylinder" in s:
            c = np.array(s["cylinder"][:3]); r = s["cylinder"][6]
            d = np.hypot(X[0] - c[0], X[1] - c[1]); sel = np.where(np.abs(d - r) < 1e-6 * prob.a)[0]; break
    assert sel is not None and len(sel) > 0
    free = np.setdiff1d(np.arange(K.shape[0]), sel)
    A = K[free][:, free].tocsr()
    rhs = np.zeros(K.shape[0]); rhs[2::3] = 1.0 / K.shape[0]          # uniform body force in z (any smooth load)
    b_ = rhs[free]
    row = {"level": n, "nodes": int(ib.N // 3), "dofs": int(len(free)), "elements": int(msh.t.shape[1]),
           "nnz": int(A.nnz), "mesh_s": tm, "assemble_s": ta}
    if len(free) <= direct_max:
        t0 = time.time(); lu = spla.splu(A.tocsc(), permc_spec="COLAMD"); xd = lu.solve(b_); row["direct_s"] = time.time() - t0
        row["direct_fill"] = (lu.L.nnz + lu.U.nnz) / A.nnz; del lu
    import pyamg
    Xf = ib.doflocs[:, free]
    # rigid body modes at the free DOFs
    comp = free % 3; Bm = np.zeros((len(free), 6))
    for c in range(3): Bm[comp == c, c] = 1.0
    x, y, z = Xf
    Bm[comp == 0, 3] = -y[comp == 0]; Bm[comp == 1, 3] = x[comp == 1]
    Bm[comp == 1, 4] = -z[comp == 1]; Bm[comp == 2, 4] = y[comp == 2]
    Bm[comp == 0, 5] = z[comp == 0]; Bm[comp == 2, 5] = -x[comp == 0 if False else comp == 2]
    t0 = time.time(); ml = pyamg.smoothed_aggregation_solver(A, B=Bm, symmetry="symmetric", max_coarse=2000); row["amg_setup_s"] = time.time() - t0
    res = []; t0 = time.time()
    xa = ml.solve(b_, tol=1e-10, accel="cg", maxiter=500, residuals=res); row["amg_solve_s"] = time.time() - t0
    row["amg_iters"] = len(res) - 1; row["amg_rel_res"] = float(np.linalg.norm(b_ - A @ xa) / np.linalg.norm(b_))
    if "direct_s" in row: row["amg_vs_direct"] = float(np.linalg.norm(xa - xd) / np.linalg.norm(xd))
    row["peak_rss_GB"] = rss()
    print(json.dumps(row), flush=True); out.append(row)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ls_probe_{cls}.json"), "w"), indent=1)
