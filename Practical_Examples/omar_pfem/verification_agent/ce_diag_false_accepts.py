"""Round CE, post hoc diagnosis (26 Dec 2026, labelled): why did the certificate accept three predictions on class H
(epoch 20) whose true error is 6.6-7.0% while eta was 1.0-1.3%?  Hypothesis: the prediction lies near a different
discrete equilibrium (another branch), which a residual-based certificate cannot tell from the reference.

Test: from each prediction, full Newton (Armijo line search on the energy, J > 0 kept) to convergence; then compare
the converged field with the stored reference (relative L2), report both energies and the tangent inertia of both
(robust_load_path.inertia: negative eigenvalues = unstable). Same for three accepted predictions of class H that
were correct, as control.

    python -m omar_pfem.verification_agent.ce_diag_false_accepts   -> ce_diag_false_accepts.json
"""
import json
import os

import numpy as np

from omar_pfem.verification_agent import round_ce as CE

HERE = CE.HERE


def newton(prob, lev, u_nodal, iters=40, tol=1e-10):
    import pypardiso
    import skfem as fem
    from omar_pfem.verification_agent import robust_load_path as RL
    b, Dd = lev["bv"], lev["D"]
    kin, Wd, residual, stiffness = RL._forms(prob, b)
    U = np.zeros(b.N)
    U[lev["vmap"]] = u_nodal

    def state(U):
        Uf = b.interpolate(U)
        F, J, _ = kin(Uf.grad)
        return Uf, F, J

    def energy(U):
        Uf, F, J = state(U)
        if (J <= 0).any():
            return np.inf
        return float((Wd(F, J) * b.dx).sum() - lev["fext"] @ U)

    hist = []
    for k in range(iters):
        Uf, F, J = state(U)
        R = residual(Uf, F) - lev["fext"]
        R[Dd] = 0.0
        rn = float(np.linalg.norm(R))
        K = stiffness(Uf, F)
        d = fem.solve(*fem.condense(K, -R, D=Dd), solver=lambda A, rhs: pypardiso.spsolve(A.tocsr(), rhs))
        step = float(np.linalg.norm(d) / max(np.linalg.norm(U), 1e-300))
        hist.append({"it": k, "residual": rn, "rel_step": step})
        if step < tol:
            break
        e0, s = energy(U), 1.0
        while s > 1e-6:
            if energy(U + s * d) <= e0 + 1e-4 * s * float(-R @ d) or s < 1e-6:
                break
            s *= 0.5
        U = U + s * d
    Uf, F, J = state(U)
    K = stiffness(Uf, F)
    I = np.setdiff1d(np.arange(b.N), Dd)
    neg, zero, pos = RL.inertia(K[I][:, I].tocsc())
    return U[lev["vmap"]], {"iterations": len(hist), "final_rel_step": hist[-1]["rel_step"], "energy": energy(U),
                            "inertia": {"negative": int(neg), "zero": int(zero), "positive": int(pos)}, "history": hist}


def main():
    from omar_pfem.verification_agent import no_data as D
    rows = json.load(open(os.path.join(HERE, "ce_result.json")))["rows"]
    e = lambda r: r.get("true_rel_L2_after_repair", r["true_rel_L2"])
    bad = [r for r in rows if r["eta"] <= 0.015 and e(r) > 0.03]
    good = sorted([r for r in rows if r["class"] == "H_nh_beam_hole" and r["eta"] <= 0.015 and e(r) <= 0.03],
                  key=lambda r: r["i"])[:3]
    out = []
    for kind, sel in (("false_accept", bad), ("control", good)):
        for r in sel:
            cls, i = r["class"], r["i"]
            Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
            P = np.load(os.path.join(CE.REPO, r["file"]))
            nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
            prob, lev = CE.stored_level(cls, i, Z)
            u_conv, info = newton(prob, lev, P[f"pred_{i}"])
            _, info_ref = newton(prob, lev, u_ref, iters=3)
            row = {"kind": kind, "class": cls, "source": r["source"], "i": i, "eta": r["eta"], "true_rel_L2": e(r),
                   "converged_vs_reference_rel_L2": D.rel_l2(nodes, elems, u_conv, u_ref),
                   "converged_vs_prediction_rel_L2": D.rel_l2(nodes, elems, u_conv, P[f"pred_{i}"]),
                   "from_prediction": {k: v for k, v in info.items() if k != "history"},
                   "reference": {k: v for k, v in info_ref.items() if k != "history"},
                   "residual_history": [h["residual"] for h in info["history"]]}
            out.append(row)
            print(kind, cls, i, f"eta {r['eta']:.4f} true {e(r):.4f} | Newton {info['iterations']} it, "
                  f"converged vs reference {row['converged_vs_reference_rel_L2']:.2e}, energy {info['energy']:.6e} "
                  f"(reference {info_ref['energy']:.6e}), inertia {info['inertia']} / reference {info_ref['inertia']}")
    json.dump({"note": "post hoc diagnosis of the CE3 false accepts (labelled, not pre-registered)", "rows": out},
              open(os.path.join(HERE, "ce_diag_false_accepts.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
