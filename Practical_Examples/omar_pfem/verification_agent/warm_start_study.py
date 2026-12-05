"""Neural operator as the starting point of FEM Newton iterations (warm start), exploratory study, 5 Dec 2026.

Question: can a trained operator make FEM faster WITHOUT giving up FEM accuracy? The operator's prediction is used as
the initial guess of Newton's method at full load; FEM then converges to its own solution, so the final accuracy is
that of FEM by construction. Three ways of solving the same test sample on the same mesh, with the SAME absolute
convergence tolerance (||R_free|| <= 1e-10 ||f_ext,free||):

  cold4  from zero, 4 load steps (the dataset platform's production setting);
  cold1  from zero, 1 load step (control: separates the effect of skipping load steps from that of the guess);
  warm1  from the operator's prediction, 1 load step.

Platform class A (plate with a hole, Neo-Hookean), reference mesh of the class (P2, level 16), operator DeepONet
trained here on the class's 400 training samples (CPU). Not pre-registered: exploratory, to decide whether the idea is
worth a proper study.

    python -m omar_pfem.verification_agent.warm_start_study train      # ~10-20 min on CPU
    python -m omar_pfem.verification_agent.warm_start_study run 25
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLS = "A_nh_plate_hole"
OUT = os.path.join(HERE, "warm_start_study")


def _np():
    from omar_pfem.verification_agent import no_platform_models as NP
    NP.out_dir = lambda cls: os.path.join(HERE, "no_runs", "class_A" if cls == CLS else cls)   # class A's folder name
    return NP


def train(epochs=400, seed=0):
    import torch
    NP = _np()
    from omar_pfem.verification_agent import no_models as NM
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = NP.prepare(CLS, "train")
    ctx = tr["ctx"]
    model = NM.build("deeponet")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(tr["u"]))
    t0 = time.perf_counter()
    for ep in range(epochs):
        tot = 0.0
        for i in np.random.permutation(len(tr["u"])):
            x = torch.tensor((tr["nodes"][i] - ctx.x0) / ctx.scale_x, dtype=torch.float32)[None]
            f = torch.tensor(np.broadcast_to(tr["Pn"][i], (len(tr["nodes"][i]), len(tr["Pn"][i]))).copy(), dtype=torch.float32)[None]
            y = torch.tensor(tr["u"][i] / tr["scale"], dtype=torch.float32)[None]
            loss = ((model(x, f) - y) ** 2).sum().sqrt() / (y ** 2).sum().sqrt()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        if ep % 20 == 0 or ep == epochs - 1:
            print(f"epoch {ep}: train rel L2 {tot / len(tr['u']):.3e} ({time.perf_counter() - t0:.0f} s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    torch.save({"state": model.state_dict(), "scale": tr["scale"], "epochs": epochs, "seed": seed,
                "train_seconds": time.perf_counter() - t0}, os.path.join(OUT, "deeponet_A.pt"))


def newton(prob, L, u0, nsteps, tol_rel=1e-10, max_it=30):
    """Same residual and tangent as gpu_fem_assessment.solve_skfem_pardiso, with an initial guess and an absolute
    tolerance relative to the full external load."""
    import pypardiso
    import skfem as fem
    from omar_pfem.verification_agent.pipeline2d_nh import _kin
    b, mu, lam, D = L["bv"], prob.mu, prob.lame, L["D"]

    @fem.LinearForm
    def internal(v, w):
        F, J, Fit = _kin(w["U"].grad)
        return np.einsum("ij...,ij...->...", mu * (F - Fit) + lam * np.log(J) * Fit, v.grad)

    @fem.BilinearForm
    def tangent(du, v, w):
        F, J, Fit = _kin(w["U"].grad)
        lnJ = np.log(J)
        dF, gv = du.grad, v.grad
        return (mu * np.einsum("ij...,ij...->...", dF, gv)
                + (mu - lam * lnJ) * np.einsum("il...,kj...,kl...,ij...->...", Fit, Fit, dF, gv)
                + lam * np.einsum("ij...,ij...->...", Fit, gv) * np.einsum("kl...,kl...->...", Fit, dF))

    free = np.setdiff1d(np.arange(b.N), D)
    tol = tol_rel * float(np.linalg.norm(L["fext"][free]))
    u = u0.copy()
    its, t0 = 0, time.perf_counter()
    for s in range(1, nsteps + 1):
        fext = L["fext"] * s / nsteps
        for _ in range(max_it + 1):
            Uf = b.interpolate(u)
            R = fem.asm(internal, b, U=Uf) - fext
            R[D] = 0.0
            if not np.all(np.isfinite(R)):
                return None, {"failed": True, "newton_iterations": its, "seconds": time.perf_counter() - t0}
            if np.linalg.norm(R) <= tol:
                break
            K = fem.asm(tangent, b, U=Uf)
            u += fem.solve(*fem.condense(K, -R, D=D), solver=lambda A, rhs: pypardiso.spsolve(A.tocsr(), rhs))
            its += 1
        else:
            return None, {"failed": True, "newton_iterations": its, "seconds": time.perf_counter() - t0}
    return u, {"failed": False, "newton_iterations": its, "seconds": time.perf_counter() - t0}


def run(n_test=25):
    import torch
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    NP = _np()
    from omar_pfem.verification_agent import no_models as NM
    ck = torch.load(os.path.join(OUT, "deeponet_A.pt"), weights_only=False)
    model = NM.build("deeponet")
    model.load_state_dict(ck["state"])
    model.eval()
    te = NP.prepare(CLS, "test", ck["scale"])
    ctx = te["ctx"]
    rows = []
    for i in range(n_test):
        p = te["params"][i]
        prob = G2.make(P.CLASSES[CLS]["description"](p))
        L = GA.level(prob, te["level"], None, False)
        assert np.allclose(L["nodes"], te["nodes"][i]), "mesh differs from the stored test mesh"
        t0 = time.perf_counter()
        with torch.no_grad():
            x = torch.tensor((L["nodes"] - ctx.x0) / ctx.scale_x, dtype=torch.float32)[None]
            f = torch.tensor(np.broadcast_to(te["Pn"][i], (len(L["nodes"]), len(te["Pn"][i]))).copy(), dtype=torch.float32)[None]
            pred = model(x, f)[0].numpy().astype(np.float64) * ck["scale"]
        t_op = time.perf_counter() - t0
        u_guess = np.zeros(L["bv"].N)
        u_guess[L["vmap"][:, 0]], u_guess[L["vmap"][:, 1]] = pred[:, 0], pred[:, 1]
        u_guess[L["D"]] = 0.0
        row = {"i": i, "params": p.tolist(), "operator_seconds": t_op}
        sols = {}
        for tag, u0, ns in (("cold4", np.zeros(L["bv"].N), 4), ("cold1", np.zeros(L["bv"].N), 1), ("warm1", u_guess, 1)):
            u, info = newton(prob, L, u0, ns)
            row[tag] = info
            sols[tag] = u
        ref = sols["cold4"]
        u_ref_nodes = np.c_[ref[L["vmap"][:, 0]], ref[L["vmap"][:, 1]]]
        row["operator_rel_l2_nodes"] = float(np.linalg.norm(pred - u_ref_nodes) / np.linalg.norm(u_ref_nodes))
        for tag in ("cold1", "warm1"):
            if sols[tag] is not None:
                row[tag]["rel_diff_vs_cold4"] = float(np.linalg.norm(sols[tag] - ref) / np.linalg.norm(ref))
        rows.append(row)
        print(f"{i}: operator err {row['operator_rel_l2_nodes']:.2e}; Newton its cold4 {row['cold4']['newton_iterations']} "
              f"cold1 {row['cold1']['newton_iterations']}{' FAIL' if row['cold1']['failed'] else ''} "
              f"warm1 {row['warm1']['newton_iterations']}{' FAIL' if row['warm1']['failed'] else ''}; "
              f"s {row['cold4']['seconds']:.2f} / {row['cold1']['seconds']:.2f} / {row['warm1']['seconds']:.2f}", flush=True)
    ok = [r for r in rows if not r["warm1"]["failed"]]
    summ = {"n": len(rows), "warm1_failures": len(rows) - len(ok),
            "cold1_failures": sum(r["cold1"]["failed"] for r in rows),
            "mean_operator_rel_l2": float(np.mean([r["operator_rel_l2_nodes"] for r in rows]))}
    for tag in ("cold4", "cold1", "warm1"):
        good = [r for r in rows if not r[tag]["failed"]]
        summ[f"{tag}_mean_newton"] = float(np.mean([r[tag]["newton_iterations"] for r in good]))
        summ[f"{tag}_mean_seconds"] = float(np.mean([r[tag]["seconds"] for r in good]))
    summ["warm1_max_rel_diff_vs_cold4"] = float(max(r["warm1"]["rel_diff_vs_cold4"] for r in ok)) if ok else None
    summ["mean_operator_seconds"] = float(np.mean([r["operator_seconds"] for r in rows]))
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(OUT, "warm_start_result.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 25)
