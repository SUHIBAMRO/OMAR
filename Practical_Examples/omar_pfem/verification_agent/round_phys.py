"""Round PH: learning baselines on the SAME backbone (group standard V4, item 6 / Sec. 4): data-only L2, data-only
Sobolev (L2 + H1), physics-only (energy) and hybrid (Sobolev + energy) training of deeponet and transolver_film, same
configuration, split and budget. Pre-registered in phys_preregistration.json before any result of this round.

Physics loss: the discrete potential energy of the P2 finite-element model on the sample's own reference mesh,
    Pi(u) = sum_q W(F(u)) w_q - f_ext . u        (fem_fast.Discretisation.energy: compressible neo-Hookean, plane
                                                   strain, Dirichlet DOFs removed, consistent nodal loads)
evaluated on the operator's nodal prediction. Its minimiser over the mesh is the reference FEM solution itself,
so physics-only training needs the parameters and meshes but NO labels (no reference solves). A barrier keeps
det F > 0 (the energy is undefined otherwise).
  physics:  loss_i = Pi_i(u) / c_i,  c_i = |f_ext,i|^2 / mu  (a label-free energy scale)
  hybrid:   loss_i = (L2 + H1)_i + sqrt( max(Pi_i(u) - Pi_i(u_ref), 0) / |Pi_i(u_ref)| )   (relative energy-norm
            error of the prediction; Pi_i(u_ref) from the label)

    python -m omar_pfem.verification_agent.round_phys gpu <task 1-4> [--device cuda]
    python -m omar_pfem.verification_agent.round_phys score
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "phys_runs")
PREREG = os.path.join(HERE, "phys_preregistration.json")
CLASSES = ("B_nh_cook", "D_nh_two_holes", "F_nh_notched_bar", "G_nh_stepped_plate")
ARCHS = ("deeponet", "transolver_film")
MODES = ("l2", "l2h1", "physics", "hybrid")
SEED, EPOCHS, J_MIN = 0, 400, 0.05


def _p(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def discretisations(cls, samples, device):
    """fem_fast.Discretisation of every training sample on its reference mesh (the mesh the label was solved on).
    23 Dec (post hoc, implementation fix): the mesh is built from the STORED nodes and elements of the sample
    (GA.level_from_nodes) instead of being regenerated with gmsh; inside the GPU jobs of 22 Dec the regenerated
    meshes of B and D did not match the stored ones (8 of 32 runs stopped), although they match on the login node
    and locally. Supports and loads are computed on the stored mesh as before; nodes and elements are checked to be
    identical, and run() checks that every label is an equilibrium of the discretisation."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import fem_fast as FF
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    ref = json.load(open(os.path.join(HERE, "no_runs", cls, "pilot.json")))["reference"]
    out = []
    for j, s in enumerate(samples):
        prob = G2.make(P.CLASSES[cls]["description"](s["p"]))
        straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
        L = GA.level_from_nodes(prob, s["x"], s["e"], straight=straight and ref["mesh"] == "graded")
        tol = 1e-12 * float(np.ptp(s["x"], axis=0).max())
        if (L["nodes"].shape != s["x"].shape or not np.array_equal(L["elements"], s["e"])
                or not np.allclose(L["nodes"], s["x"], rtol=0, atol=tol)):
            d = float(np.abs(L["nodes"] - s["x"]).max()) if L["nodes"].shape == s["x"].shape else None
            raise RuntimeError(f"{cls} sample {j}: mesh from the stored nodes differs (shape {L['nodes'].shape} vs "
                               f"{s['x'].shape}, max diff {d}, elements equal {np.array_equal(L['elements'], s['e'])})")
        out.append(FF.Discretisation(prob, L, device))
    return out


def energy(D, uf):
    """fem_fast.Discretisation.energy with a barrier for det F < J_MIN (finite everywhere)."""
    import torch
    Fm, Jd, _ = D._kin(uf)
    Jc = torch.clamp(Jd, min=J_MIN)
    lnJ = torch.log(Jc)
    W = D.mu / 2 * ((Fm ** 2).sum((-1, -2)) + 1 - 3 - 2 * lnJ) + D.lam / 2 * lnJ ** 2
    W = W + 1e3 * D.mu * torch.relu(J_MIN - Jd) ** 2
    return (W * D.w).sum() - D.fext @ uf


def run(cls, arch, mode, device="cuda", log=print, epochs=None):
    import torch
    from omar_pfem.verification_agent import no_qoi as Q
    from omar_pfem.verification_agent import no_zoo as Z
    from omar_pfem.verification_agent import round_ng as NG
    path = _p(cls, f"{arch}_{mode}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = Z.ClassData(cls, extra_tests=True)
    tr = D.samples["train"]
    extra, info = None, {}
    if mode in ("physics", "hybrid"):
        t0 = __import__("time").perf_counter()
        Ds = discretisations(cls, tr, device)
        uf_ref = [torch.tensor(s["u"].reshape(-1), dtype=torch.float64, device=device)[d.free_t] for s, d in zip(tr, Ds)]
        pi_ref = [float(energy(d, u)) for d, u in zip(Ds, uf_ref)]
        # every label must be an equilibrium of its discretisation (supports, loads, node order)
        res = [float(torch.linalg.norm(d.residual(u)) / (torch.linalg.norm(d.fext) + 1e-300)) for d, u in zip(Ds, uf_ref)]
        if max(res) > 1e-6:
            raise RuntimeError(f"{cls}: label residual {max(res):.2e} at training sample {int(np.argmax(res))}")
        c = [float(d.fext @ d.fext) / d.mu + 1e-30 for d in Ds]
        info = {"setup_seconds": __import__("time").perf_counter() - t0, "pi_ref_mean": float(np.mean(pi_ref)),
                "label_residual_max": max(res), "mesh": "stored nodes and elements (23 Dec fix)"}

        def extra(i, pr):
            uf = (pr.double() * D.scale).reshape(-1)[Ds[i].free_t]
            e = energy(Ds[i], uf)
            if mode == "physics":
                return e / c[i]
            return torch.sqrt(torch.relu(e - pi_ref[i]) / abs(pi_ref[i]) + 1e-12)
    loss = "l2" if mode == "l2" else "l2h1"
    pred = _p(cls, f"{arch}_{mode}_pred.npz")
    r = Z.train_eval(D, arch, NG.CFG[arch], np.arange(len(tr)), "test", range(len(D.samples["test"])),
                     epochs or EPOCHS, SEED, device, loss=loss, log=log, save_pred=pred, extra_loss=extra,
                     data_weight=0.0 if mode == "physics" else 1.0)
    if not r.get("diverged"):
        rows = Q.predictions(cls, pred)
        r["qoi_rows"] = rows
        r["qoi_summary"] = Q.summary(rows)
    r |= {"class": cls, "arch": arch, "mode": mode, "cfg": NG.CFG[arch], "epochs": epochs or EPOCHS, **info}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"PH {cls} {arch} {mode}: test L2 {r.get('mean_rel_L2', float('nan')):.3e} H1 {r.get('mean_rel_H1', float('nan')):.3e}")
    return r


def gpu(task, device="cuda", log=print, epochs=None):
    import traceback
    cls = CLASSES[task - 1]
    for a in ARCHS:
        for m in MODES:
            try:
                run(cls, a, m, device, log, epochs)
            except Exception:                                  # noqa: BLE001
                log(f"FAILED run {cls} {a} {m}")
                traceback.print_exc()


def _finite_energy(r):
    v = [x.get("energy") for x in r.get("qoi_rows", [])]
    return bool(v) and all(x is not None and np.isfinite(float(x)) for x in v)


def score():
    pre = json.load(open(PREREG))
    R = {}
    for c in CLASSES:
        for a in ARCHS:
            for m in MODES:
                f = os.path.join(OUT, c, f"{a}_{m}.json")
                if os.path.exists(f):
                    r = json.load(open(f))
                    if not r.get("diverged"):
                        R[(c, a, m)] = r
    cases = [(c, a) for c in CLASSES for a in ARCHS if all((c, a, m) in R for m in MODES)]
    out = {"preregistration_frozen": pre["frozen_utc"], "cases": len(cases), "hypotheses": {},
           "table": {f"{c} {a}": {m: {"L2": R[(c, a, m)]["mean_rel_L2"], "H1": R[(c, a, m)]["mean_rel_H1"],
                                      "train_s": R[(c, a, m)]["train_seconds"], "finite_energy": _finite_energy(R[(c, a, m)])}
                                  for m in MODES} for c, a in cases}}
    n = len(cases)

    def put(name, k, num, den):
        res = (k * den >= num * n) if n >= pre["min_cases"] else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}",
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}
    g = lambda c, a, m, q: R[(c, a, m)][f"mean_rel_{q}"]           # noqa: E731
    put("PH1_physics_vs_data", sum(g(c, a, "physics", "L2") <= 2 * g(c, a, "l2", "L2") for c, a in cases), 1, 2)
    put("PH2_hybrid_H1", sum(g(c, a, "hybrid", "H1") <= g(c, a, "l2h1", "H1") for c, a in cases), 2, 3)
    put("PH3_physics_admissible", sum(_finite_energy(R[(c, a, "physics")]) for c, a in cases), 2, 3)
    put("PH4_sobolev_H1", sum(g(c, a, "l2h1", "H1") < g(c, a, "l2", "H1") for c, a in cases), 2, 3)
    H = pre["hypotheses_and_predictions"]
    for h, v in out["hypotheses"].items():
        p = H[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    json.dump(out, open(os.path.join(HERE, "phys_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, v["count"], v["threshold"], "->", v["verdict"], "(predicted", v["prediction"], ")")
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None, help="local smoke tests only")
    a = ap.parse_args()
    if a.cmd == "gpu":
        gpu(int(a.arg), a.device, epochs=a.epochs)
    elif a.cmd == "score":
        score()
