"""(Round QA, run before the freeze: python omar_pfem/verification_agent/qa_x2240_ladder_test.py with PYTHONPATH=Practical_Examples.)
Tests of qoi_exact on X2240_generated (first test sample): linear-field exactness, agreement with _probe_vec values
and with central differences away from the boundary, and the ST ladder with old and exact evaluation."""
import json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
from omar_pfem.verification_agent import class_generator  # noqa
from omar_pfem.verification_agent import dataset_platform as P, no_qoi as Q, robust_load_path as RL, round_st as S
from omar_pfem.verification_agent import kinn as K, qoi_exact as E
cls = "X2240_generated"
mesh = "graded"
p = P.sample(cls, 10, 1)[0]
prob = S._prob(cls, p)
ref = RL.solve(cls, p, 64, mesh)
R = Q.RefFields(prob, ref["level"], ref["u"])
X = R.X.reshape(2, -1).T
out = {}
for n in (8, 16, 32, 48):
    s = RL.solve(cls, p, n, mesh)
    b, u = s["level"]["bv"], s["u"]
    L = E.Locator(b)
    # 1: linear field exact everywhere (values and gradients), also at the corner points
    A = np.array([[0.3, -0.7], [1.1, 0.2]]); c0 = np.array([0.05, -0.02])
    ul = np.zeros(b.N)
    ul[b.nodal_dofs[0]] = A[0] @ b.doflocs[:, b.nodal_dofs[0]] + c0[0]
    ul[b.nodal_dofs[1]] = A[1] @ b.doflocs[:, b.nodal_dofs[1]] + c0[1]
    for k in range(b.facet_dofs.shape[0] if hasattr(b, "facet_dofs") else 0):
        pass
    ul = np.zeros(b.N)
    dl = b.doflocs
    comp = np.zeros(b.N, int); comp[b.element_dofs[1::2].ravel()] = 1
    ul = np.where(comp == 0, A[0] @ dl + c0[0], A[1] @ dl + c0[1])
    v, G, loc = L.evaluate(ul, X)
    lin_val = np.abs(v - (A @ X.T + c0[:, None])).max()
    lin_grad = np.abs(G - A[:, :, None]).max()
    # 2: values equal _probe_vec where both find the containing cell
    vp = K._probe_vec(b, u, X).T
    v2, G2, loc2 = L.evaluate(u, X)
    inside = loc2["outside"] <= E.TOL
    val_diff = np.abs(v2 - vp)[:, inside].max() / np.abs(vp).max()
    # 3: central differences agree away from the boundary/corners (points whose stencil stays in one cell)
    d = Q.DELTA * prob.a
    Gf = np.zeros_like(G2)
    for j in range(2):
        e = np.zeros(2); e[j] = d
        Gf[:, j] = (K._probe_vec(b, u, X + e) - K._probe_vec(b, u, X - e)).T / (2 * d)
    far = R.keep.reshape(-1) & inside
    gdiff = np.abs(Gf - G2).max(axis=(0, 1))
    eo = Q.evaluate_fem(R, prob, s["level"], u)
    ee = E.evaluate_fem_exact(R, prob, s["level"], u)
    out[n] = {"linear_val": float(lin_val), "linear_grad": float(lin_grad), "val_vs_probe": float(val_diff),
              "fd_vs_exact_median_far": float(np.median(gdiff[far])), "fd_vs_exact_p999_far": float(np.quantile(gdiff[far], 0.999)),
              "fd_vs_exact_max_all": float(gdiff.max()), "n_points_fd_off_1e-3": int((gdiff > 1e-3).sum()), "n_points": int(len(gdiff)),
              "outside_fraction": ee["outside_fraction"], "outside_max": ee["outside_max"],
              "old": {q: eo[q] for q in ("rel_L2", "rel_H1", "energy", "stress_L2", "local_vm", "peak_vm")},
              "exact": {q: ee[q] for q in ("rel_L2", "rel_H1", "energy", "stress_L2", "local_vm", "peak_vm")}}
    print(n, json.dumps(out[n]), flush=True)
import os
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "qa_x2240_ladder.json"), "w"), indent=1)
