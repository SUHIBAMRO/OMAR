"""Round CE (26 Dec 2026): a reference-free error certificate for neural-operator predictions.

Up to now the error of a prediction was known only because the reference solution was there. In use there is no
reference, so the agent cannot tell a good prediction from a bad one. The certificate uses the discrete equations the
reference would solve (same mesh, P2 basis, quadrature, load and boundary conditions):

  1. admissibility: det F > 0 at every quadrature point; an inverted prediction is first repaired
     (admissible_repair2.repair; its time is part of the certificate's cost);
  2. one Newton step from the (repaired) prediction u_p: K(u_p) d = f - R(u_p);
  3. estimate  eta = ||d||_L2 / ||u_p + d||_L2  (the same mass-matrix norm as the reported relative L2 error).
Near the solution the Newton step is the error to first order (Newton-Kantorovich), so eta estimates
||u_ref - u_p|| / ||u_ref|| at the price of one assembly and one linear solve on the reference mesh, against the
4-64 load steps of a reference solve. u_p + d is also a better field (the warm start of rounds WS/WS2); its error is
recorded.

Decision rule tested: accept the prediction if eta <= 0.5 tau (tau = 1% or 3%), else repair or solve.

Predictions:
  paper  the stored DeepONet predictions of class G (paper/platform_paper/case, 25 test samples; movie data, 4 + 4);
  cpu    DeepONets trained here on the CPU (classes B, D, E, F, G, H; seed 0), predictions saved after 5, 20, 80 and
         200 epochs, so that the errors span from poor to good (round_ce.py train). These are not the paper's
         models; they only supply predictions of known, varied quality.

    python -m omar_pfem.verification_agent.round_ce train --cls G_nh_stepped_plate
    python -m omar_pfem.verification_agent.round_ce run          -> ce_result.json
    python -m omar_pfem.verification_agent.round_ce score        -> ce_score.json (ce_preregistration.json)
"""
import argparse
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "ce_runs")
PAPER = [("G_nh_stepped_plate", os.path.join(REPO, "paper", "platform_paper", "case", "G_nh_stepped_plate_deeponet_pred.npz"), "paper_case"),
         ("G_nh_stepped_plate", os.path.join(REPO, "verification_workflow", "movie", "data", "G_deeponet_l2_pred.npz"), "paper_movie_l2"),
         ("G_nh_stepped_plate", os.path.join(REPO, "verification_workflow", "movie", "data", "G_deeponet_l2h1_pred.npz"), "paper_movie_l2h1")]
CPU_CLASSES = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar", "G_nh_stepped_plate",
               "H_nh_beam_hole")
CHECKPOINTS = (5, 20, 80, 200)
TAUS = (0.01, 0.03)


def stored_level(cls, i, Z):
    """Problem and level of test sample i on the STORED mesh (no re-meshing); stops if the rebuilt numbering
    differs from the stored one."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent.no_qoi import KEY
    prob = G2.make(P.CLASSES[KEY.get(cls, cls)]["description"](Z["params"][i]))
    mesh = str(Z["mesh"]) if "mesh" in Z else "uniform"
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    nodes, elems = Z[f"nodes_{i}"], Z[f"elements_{i}"]
    lev = GA.level_from_nodes(prob, nodes, elems, straight=straight and mesh == "graded")
    if not (np.allclose(lev["nodes"], nodes, atol=1e-12) and np.array_equal(lev["elements"], elems)):
        raise RuntimeError(f"{cls} test {i}: rebuilt mesh differs from the stored one")
    return prob, lev


def certify(prob, lev, u_nodal, nodes, elems):
    """eta, the corrected field and timings for one prediction (nodal (Nn, 2))."""
    import pypardiso
    import skfem as fem
    from omar_pfem.verification_agent import admissible_repair2 as AR2
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import robust_load_path as RL
    out = {}
    b, Dd = lev["bv"], lev["D"]
    kin, Wd, residual, stiffness = RL._forms(prob, b)
    t0 = time.perf_counter()
    U = np.zeros(b.N)
    U[lev["vmap"]] = u_nodal
    Uf = b.interpolate(U)
    F, J, _ = kin(Uf.grad)
    out["inverted_qp"] = int((J <= 0).sum())
    out["repair_seconds"] = 0.0
    if out["inverted_qp"]:
        t1 = time.perf_counter()
        ur, info = AR2.repair(nodes, elems, u_nodal, prob)
        out["repair_seconds"] = time.perf_counter() - t1
        out["repair_success"] = bool(info.get("success"))
        if not info.get("success"):
            out["eta"] = float("inf")
            out["certificate_seconds"] = time.perf_counter() - t0
            return out, None
        u_nodal = ur
        U = np.zeros(b.N)
        U[lev["vmap"]] = u_nodal
        Uf = b.interpolate(U)
        F, J, _ = kin(Uf.grad)
    R = residual(Uf, F) - lev["fext"]
    R[Dd] = 0.0
    K = stiffness(Uf, F)
    d = fem.solve(*fem.condense(K, -R, D=Dd), solver=lambda A, rhs: pypardiso.spsolve(A.tocsr(), rhs))
    dn = d[lev["vmap"]]
    out["eta"] = float(np.sqrt(D.mass_norm2(nodes, elems, dn) / D.mass_norm2(nodes, elems, u_nodal + dn)))
    out["certificate_seconds"] = time.perf_counter() - t0
    out["residual_norm"] = float(np.linalg.norm(R))
    return out, (u_nodal, u_nodal + dn)


def evaluate(cls, pred_file, source, log=print):
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_data as D
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    Pz = np.load(pred_file)
    rows = []
    for key in sorted(Pz.keys(), key=lambda k: int(k.split("_")[1])):
        i = int(key.split("_")[1])
        nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
        pred = Pz[key]
        if pred.shape != u_ref.shape:
            raise SystemExit(f"STOP: {pred_file} {key} shape {pred.shape} != reference {u_ref.shape}")
        prob, lev = stored_level(cls, i, Z)
        # the stored reference must satisfy the discrete equations (otherwise the certificate compares with a
        # different discrete problem): its own Newton step must be tiny
        c_ref, _ = certify(prob, lev, u_ref, nodes, elems)
        r = {"class": cls, "source": source, "file": os.path.relpath(pred_file, REPO), "i": i,
             "true_rel_L2": D.rel_l2(nodes, elems, pred, u_ref), "reference_seconds": float(Z["seconds"][i]),
             "reference_self_eta": c_ref["eta"]}
        c, fields = certify(prob, lev, pred, nodes, elems)
        r.update(c)
        if fields is not None:
            up, uc = fields
            r["true_rel_L2_after_repair"] = D.rel_l2(nodes, elems, up, u_ref)
            r["true_rel_L2_corrected"] = D.rel_l2(nodes, elems, uc, u_ref)
        rows.append(r)
        log(f"{cls} {source} {i}: true {r['true_rel_L2']:.3e} eta {r['eta']:.3e} inverted {r['inverted_qp']} "
            f"cert {r['certificate_seconds']:.2f} s / ref {r['reference_seconds']:.2f} s")
    return rows


def train(cls, seed=0, log=print):
    """A DeepONet on the CPU, predictions on the test set saved after each checkpoint epoch."""
    import torch
    from omar_pfem.verification_agent import no_models as NM
    from omar_pfem.verification_agent import no_platform_models as PM
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(os.environ.get("CE_THREADS", 1)))
    os.makedirs(os.path.join(OUT, cls), exist_ok=True)
    tr = PM.prepare(cls, "train")
    te = PM.prepare(cls, "test", tr["scale"])
    ctx = tr["ctx"]
    model = NM.build("deeponet")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    epochs = max(CHECKPOINTS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(tr["u"]))

    def node_inputs(S, i):
        x = torch.tensor((S["nodes"][i] - ctx.x0) / ctx.scale_x, dtype=torch.float32)[None]
        f = torch.tensor(np.broadcast_to(S["Pn"][i], (len(S["nodes"][i]), len(S["Pn"][i]))).copy(),
                         dtype=torch.float32)[None]
        return x, f
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for i in np.random.permutation(len(tr["u"])):
            x, f = node_inputs(tr, i)
            y = torch.tensor(tr["u"][i] / tr["scale"], dtype=torch.float32)[None]
            loss = ((model(x, f) - y) ** 2).sum().sqrt() / (y ** 2).sum().sqrt()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if ep in CHECKPOINTS:
            model.eval()
            with torch.no_grad():
                pr = {f"pred_{i}": (model(*node_inputs(te, i))[0].numpy() * te["scale"]).astype(np.float64)
                      for i in range(len(te["u"]))}
            np.savez_compressed(os.path.join(OUT, cls, f"deeponet_cpu_seed{seed}_ep{ep}_pred.npz"), **pr)
            log(f"{cls} epoch {ep}: saved ({time.perf_counter() - t0:.0f} s)")


def sources():
    out = [(c, f, s) for c, f, s in PAPER if os.path.exists(f)]
    for f in sorted(glob.glob(os.path.join(OUT, "*", "deeponet_cpu_seed*_ep*_pred.npz"))):
        cls = os.path.basename(os.path.dirname(f))
        out.append((cls, f, "cpu_" + os.path.basename(f).split("_seed")[1].split("_pred")[0]))
    return out


def run(log=print):
    rows = []
    for cls, f, s in sources():
        rows += evaluate(cls, f, s, log)
    json.dump({"n": len(rows), "rows": rows}, open(os.path.join(HERE, "ce_result.json"), "w"), indent=0)
    log(f"{len(rows)} predictions certified")
    return rows


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def score(log=print):
    pre = json.load(open(os.path.join(HERE, "ce_preregistration.json")))
    rows = json.load(open(os.path.join(HERE, "ce_result.json")))["rows"]
    fin = [r for r in rows if np.isfinite(r["eta"])]
    # the certificate estimates the error of the field it is applied to: the repaired prediction when repaired
    err = np.array([r.get("true_rel_L2_after_repair", r["true_rel_L2"]) for r in fin])
    eta = np.array([r["eta"] for r in fin])
    theta = eta / err
    cost = np.array([(r["certificate_seconds"]) / r["reference_seconds"] for r in rows])
    acc = {}
    for tau in TAUS:
        accepted = [r for r in fin if r["eta"] <= 0.5 * tau]
        false_acc = [r for r in accepted if r.get("true_rel_L2_after_repair", r["true_rel_L2"]) > tau]
        good = [r for r in fin if r.get("true_rel_L2_after_repair", r["true_rel_L2"]) <= 0.5 * tau]
        acc[str(tau)] = {"accepted": len(accepted), "false_accepts": len(false_acc),
                         "good_rejected": sum(r["eta"] > 0.5 * tau for r in good), "good": len(good)}
    summ = {"n": len(rows), "n_finite": len(fin), "inverted": sum(r["inverted_qp"] > 0 for r in rows),
            "effectivity_median": float(np.median(theta)), "effectivity_p5": float(np.percentile(theta, 5)),
            "effectivity_p95": float(np.percentile(theta, 95)),
            "within_0.5_2": float(np.mean((theta >= 0.5) & (theta <= 2))), "spearman": _spearman(eta, err),
            "cost_ratio_median": float(np.median(cost)), "cost_ratio_max": float(np.max(cost)),
            "decisions": acc,
            "reference_self_eta_max": float(max(r["reference_self_eta"] for r in rows)),
            "corrected_error_median": float(np.median([r["true_rel_L2_corrected"] for r in rows if "true_rel_L2_corrected" in r]))}
    checks = {"CE1": summ["within_0.5_2"] >= 0.9, "CE2": summ["spearman"] >= 0.9,
              "CE3": all(v["false_accepts"] == 0 for v in acc.values()), "CE4": summ["cost_ratio_median"] <= 0.15,
              "CE5": summ["reference_self_eta_max"] <= 1e-6}
    H = {}
    for k, v in pre["hypotheses"].items():
        verdict = "TRUE" if checks[k] else "FALSE"
        H[k] = {"statement": v["statement"], "verdict": verdict, "prediction": v["prediction"], "p": v["p"],
                "prediction_confirmed": (verdict == "TRUE") == v["prediction"]}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": H}
    json.dump(out, open(os.path.join(HERE, "ce_score.json"), "w"), indent=1)
    log(json.dumps(summ, indent=1))
    log(json.dumps({k: (v["verdict"], v["prediction_confirmed"]) for k, v in H.items()}))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "run", "score"])
    ap.add_argument("--cls", default=None)
    a = ap.parse_args(argv)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    if a.cmd == "train":
        for c in ([a.cls] if a.cls else CPU_CLASSES):
            train(c, log=log)
    elif a.cmd == "run":
        run(log)
    else:
        score(log)


if __name__ == "__main__":
    main()
