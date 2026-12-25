"""Round WS2 (pre-registered in ws2_preregistration.json): round WS repeated under the conditions of the PFEM paper
(Wang et al., JMPS 214 (2026) 106682: Newton with one load step, warm start from the operator, tolerance 1e-3, speed-up
reported as the ratio of Newton iterations), on the same 160 test samples (first 5 of each of the 32 classes).

Per sample: the residual history ||R_k|| / ||f_ext|| of Newton's method (one load step, full steps halved only where a
step inverts an element) is recorded with the wall time of every iteration,
  cold   from u = 0,
  warm   per architecture from the prediction with supported DOFs set to zero and repaired (as round WS),
  plain  per architecture from the prediction with supported DOFs set to zero WITHOUT the repair: only whether Newton
         can start (finite residual) is recorded; where it can, its history too.
Iterations and wall time to reach ||R|| <= tol ||f_ext|| are read from the histories for tol = 1e-3, 1e-6, 1e-10.

    python -m omar_pfem.verification_agent.round_ws2 run --src <dir with no_zoo_runs/final>
    python -m omar_pfem.verification_agent.round_ws2 score
"""
import argparse
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ws2_runs")
ARCHS = ("deeponet", "transolver_film")
TOLS = (1e-3, 1e-6, 1e-10)
MAX_IT = 30


def newton_hist(D, u0, fn, max_it=MAX_IT, tmin=1e-10):
    """Newton at the full load from u0; history of (||R||/fn, seconds since start)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    t0 = time.perf_counter()
    u = u0.clone()
    hist = []
    for it in range(max_it + 1):
        R = D.residual(u, 1.0)
        nr = float(R.norm())
        hist.append((nr / fn if np.isfinite(nr) else None, time.perf_counter() - t0))
        if not np.isfinite(nr) or nr <= tmin * fn or it == max_it:
            break
        K = sp.coo_matrix((D.tangent_values(u).numpy(), (D.row.numpy(), D.col.numpy())), shape=(D.m, D.m)).tocsc()
        import torch
        du = torch.tensor(spla.spsolve(K, -R.numpy()))
        a = 1.0
        for _ in range(30):
            if np.isfinite(float(D.residual(u + a * du, 1.0).norm())):
                break
            a *= 0.5
        u = u + a * du
    return u, hist


def to_tol(hist, tol):
    """(iterations, seconds) until ||R||/||f|| <= tol; None if never."""
    for k, (r, t) in enumerate(hist):
        if r is not None and r <= tol:
            return k, t
    return None, None


def run_class(cls, src, n_samples=5, log=print):
    import torch
    from omar_pfem.verification_agent import admissible_repair as AR
    from omar_pfem.verification_agent import round_phys as PH
    from omar_pfem.verification_agent import round_ws as WS
    from omar_pfem.verification_agent.no_qoi import StoredRef
    path = os.path.join(OUT, f"{cls}.json")
    if os.path.exists(path):
        return json.load(open(path))
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = {a: np.load(os.path.join(src, "no_zoo_runs", "final", cls, f"{a}_l2h1_seed0_pred.npz")) for a in ARCHS}
    rows = []
    for i in range(min(n_samples, len(Z["params"]))):
        samp = {"p": Z["params"][i], "x": Z[f"nodes_{i}"], "e": Z[f"elements_{i}"]}
        D = PH.discretisations(cls, [samp], "cpu")[0] if cls not in WS.KEY else WS._disc_A(cls, samp)
        R = StoredRef(cls, "test", i, Z)
        fn = float(D.fext.norm())
        uref = torch.tensor(Z[f"u_{i}"].reshape(-1), dtype=torch.float64)[D.free_t]
        lab = float(D.residual(uref, 1.0).norm()) / fn
        if lab > 1e-6:
            raise RuntimeError(f"{cls} sample {i}: stored label residual {lab:.2e}")
        uc, hc = newton_hist(D, torch.zeros(D.m, dtype=torch.float64), fn)
        row = {"i": i, "dofs": int(D.m), "cold": {"hist": hc, "diff_to_label": float((uc - uref).norm() / uref.norm())}}
        fixed = np.ones(2 * len(R.nodes), bool)
        fixed[D.free] = False
        for a in ARCHS:
            ub = P[a][f"pred_{i}"].astype(np.float64).reshape(-1).copy()
            ub[fixed] = 0.0
            u_plain = torch.tensor(ub, dtype=torch.float64)[D.free_t]
            rp = float(D.residual(u_plain, 1.0).norm())
            plain = {"can_start": bool(np.isfinite(rp))}
            if plain["can_start"]:
                _, plain["hist"] = newton_hist(D, u_plain, fn)
            t = time.perf_counter()
            ur, info = AR.repair(R.nodes, R.elems, ub.reshape(-1, 2), R.prob, harmonic=True)
            t_rep = time.perf_counter() - t
            uw, hw = newton_hist(D, torch.tensor(ur.reshape(-1), dtype=torch.float64)[D.free_t], fn)
            row[a] = {"plain": plain, "warm": {"hist": hw, "repair_seconds": t_rep, "repair_success": info["success"],
                                               "inverted_elements_after_bc": info["n_inverted_elements"],
                                               "diff_to_cold": float((uw - uc).norm() / uc.norm())}}
        rows.append(row)
        k = lambda h: to_tol(h, 1e-3)[0]
        log(f"WS2 {cls} {i}: to 1e-3: cold {k(hc)} it; " + "; ".join(
            f"{a} warm {k(row[a]['warm']['hist'])} it, plain {'start ok' if row[a]['plain']['can_start'] else 'CANNOT START'}"
            for a in ARCHS))
    d = {"class": cls, "host": os.uname()[1], "rows": rows}
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(path, "w"), indent=0)
    return d


def run(src, log=print):
    pre = json.load(open(os.path.join(HERE, "ws2_preregistration.json")))
    log(f"preregistration frozen {pre['frozen_utc']}")
    classes = sorted({f.split(os.sep)[-2] for f in glob.glob(os.path.join(src, "no_zoo_runs", "final", "*", "*_l2h1_seed0_pred.npz"))})
    if len(classes) != 32:
        raise SystemExit(f"STOP: {len(classes)} classes, expected 32")
    for cls in classes:
        run_class(cls, src, log=log)


def summary():
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*.json")))]
    rows = [r for d in D for r in d["rows"]]
    out = {"n_classes": len(D), "n_samples": len(rows), "by_tol": {}, "plain_cannot_start": {}, "start_residual_median": {}}
    for a in ARCHS:
        out["plain_cannot_start"][a] = sum(not r[a]["plain"]["can_start"] for r in rows)
        out["start_residual_median"][a] = float(np.median([r[a]["warm"]["hist"][0][0] for r in rows if r[a]["warm"]["hist"][0][0] is not None]))
    for tol in TOLS:
        e = {}
        ic = [to_tol(r["cold"]["hist"], tol)[0] for r in rows]
        e["cold_iterations_mean"] = float(np.mean([x for x in ic if x is not None]))
        for a in ARCHS:
            iw = [to_tol(r[a]["warm"]["hist"], tol)[0] for r in rows]
            ok = [(c, w) for c, w in zip(ic, iw) if c is not None and w is not None]
            e[a] = {"warm_iterations_mean": float(np.mean([w for _, w in ok])),
                    "iteration_ratio_of_means": float(np.mean([c for c, _ in ok]) / max(np.mean([w for _, w in ok]), 1e-12)),
                    "reached": f"{len(ok)}/{len(rows)}",
                    "already_at_start": sum(w == 0 for _, w in ok)}
            tc = [to_tol(r["cold"]["hist"], tol)[1] for r in rows]
            tw = [None if to_tol(r[a]["warm"]["hist"], tol)[1] is None else to_tol(r[a]["warm"]["hist"], tol)[1] + r[a]["warm"]["repair_seconds"] for r in rows]
            sp = [c / w for c, w in zip(tc, tw) if c is not None and w]
            e[a]["wall_speedup_median"] = float(np.median(sp))
        out["by_tol"][f"{tol:g}"] = e
    return out


def score(log=print):
    pre = json.load(open(os.path.join(HERE, "ws2_preregistration.json")))
    H = pre["hypotheses_and_predictions"]
    s = summary()
    t3, t10 = s["by_tol"]["0.001"], s["by_tol"]["1e-10"]
    n = s["n_samples"]
    res = {
        "W2_1_ratio_ge_2": all(t3[a]["iteration_ratio_of_means"] >= 2 for a in ARCHS),
        "W2_2_start_not_converged": all(t3[a]["already_at_start"] < 0.1 * n for a in ARCHS),
        "W2_3_plain_cannot_start": s["plain_cannot_start"]["deeponet"] >= 0.1 * n,
        "W2_4_wall_speedup_ge_1": all(t3[a]["wall_speedup_median"] >= 1 for a in ARCHS),
        "W2_5_benefit_drops": all(t10[a]["iteration_ratio_of_means"] < t3[a]["iteration_ratio_of_means"] for a in ARCHS),
    }
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": s, "hypotheses": {}}
    for k, v in res.items():
        verdict = "INCONCLUSIVE" if n < pre["min_samples"] else ("TRUE" if v else "FALSE")
        out["hypotheses"][k] = {"verdict": verdict, "prediction": H[k]["prediction"],
                                "prediction_confirmed": None if verdict == "INCONCLUSIVE" else (verdict == "TRUE") == H[k]["prediction"]}
        log(k, out["hypotheses"][k])
    log(json.dumps(s, indent=1))
    json.dump(out, open(os.path.join(HERE, "ws2_score.json"), "w"), indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "dev"))
    ap.add_argument("--src")
    ap.add_argument("--cls", default="B_nh_cook")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.src)
    elif a.cmd == "score":
        score()
    else:
        global OUT
        OUT = os.environ["WS_DEV_DIR"]
        import shutil
        shutil.rmtree(OUT, ignore_errors=True)
        run_class(a.cls, a.src, n_samples=1)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
