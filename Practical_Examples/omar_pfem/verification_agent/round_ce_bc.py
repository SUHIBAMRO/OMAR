"""Round CE, post hoc variant CE-bc (26 Dec 2026, labelled; the pre-registered ce_score.json is unchanged).

Diagnosis (ce_diag_false_accepts.py): round_ce.certify keeps the Dirichlet degrees of freedom at the PREDICTION's
values. The operators do not reproduce the supports exactly (class H, epoch 20: up to 0.8% of max |u| on the clamped
nodes); the Newton step then measures equilibrium for wrong boundary data and misses the error that a slipping
clamp causes in a cantilever (6.6-7.0% true error at eta 1.0-1.3%: the three false accepts of CE3).

CE-bc: set the prescribed values first (every support of the platform is homogeneous: 'clamped' fixes both
components, 'symmetry' the normal one; gpu_fem_assessment.dirichlet_and_load), then certify exactly as round_ce.
The delivered field is the boundary-corrected prediction u_bc; its true error is reported next to the original's.
Scored with the same rules as round_ce.score (effectivity, Spearman, accept if eta <= tau/2 for tau = 1%, 3%, cost).

    python -m omar_pfem.verification_agent.round_ce_bc run     -> ce_result_bc.json
    python -m omar_pfem.verification_agent.round_ce_bc score   -> ce_score_bc.json
"""
import json
import os
import sys
import time

import numpy as np

from omar_pfem.verification_agent import round_ce as CE

HERE = CE.HERE


def run(log=print):
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_data as D
    base = {(r["file"], r["i"]): r for r in json.load(open(os.path.join(HERE, "ce_result.json")))["rows"]}
    rows = []
    t = time.time()
    for cls, f, src in CE.sources():
        Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
        Pz = np.load(f)
        for key in sorted(Pz.keys(), key=lambda k: int(k.split("_")[1])):
            i = int(key.split("_")[1])
            nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
            prob, lev = CE.stored_level(cls, i, Z)
            if not np.allclose(u_ref[lev["fixed"]], 0.0, atol=1e-14):
                raise SystemExit(f"STOP: {cls} test {i}: the stored reference is not zero on the supports")
            pred = Pz[key]
            u_bc = pred.copy()
            u_bc[lev["fixed"]] = 0.0
            b0 = base[(os.path.relpath(f, CE.REPO), i)]
            r = {"class": cls, "source": src, "file": os.path.relpath(f, CE.REPO), "i": i,
                 "true_rel_L2": D.rel_l2(nodes, elems, pred, u_ref),
                 "true_rel_L2_bc": D.rel_l2(nodes, elems, u_bc, u_ref),
                 "support_violation": float(np.abs(pred[lev["fixed"]]).max() / np.abs(u_ref).max()),
                 "reference_seconds": float(Z["seconds"][i]), "eta_original": b0["eta"]}
            if abs(r["true_rel_L2"] - b0["true_rel_L2"]) > 1e-12 * max(1.0, b0["true_rel_L2"]):
                raise SystemExit(f"STOP: {cls} {src} {i}: true error differs from ce_result.json")
            c, fields = CE.certify(prob, lev, u_bc, nodes, elems)
            r.update(c)
            if fields is not None:
                up, uc = fields
                r["true_rel_L2_after_repair"] = D.rel_l2(nodes, elems, up, u_ref)
                r["true_rel_L2_corrected"] = D.rel_l2(nodes, elems, uc, u_ref)
            rows.append(r)
            log(f"{cls} {src} {i}: true {r['true_rel_L2']:.3e} (bc {r['true_rel_L2_bc']:.3e}) eta {r['eta']:.3e} "
                f"(was {b0['eta']:.3e}) support {r['support_violation']:.1e}")
    if len(rows) != len(base):
        raise SystemExit(f"STOP: {len(rows)} rows, ce_result.json has {len(base)}")
    json.dump({"note": "post hoc variant CE-bc (labelled)", "n": len(rows), "seconds": time.time() - t, "rows": rows},
              open(os.path.join(HERE, "ce_result_bc.json"), "w"), indent=0)
    log(f"{len(rows)} predictions certified with the supports imposed")


def score(log=print):
    rows = json.load(open(os.path.join(HERE, "ce_result_bc.json")))["rows"]
    fin = [r for r in rows if np.isfinite(r["eta"])]
    err = lambda r: r.get("true_rel_L2_after_repair", r["true_rel_L2_bc"])
    e = np.array([err(r) for r in fin])
    eta = np.array([r["eta"] for r in fin])
    th = eta / e
    cost = np.array([r["certificate_seconds"] / r["reference_seconds"] for r in rows])
    acc = {}
    for tau in CE.TAUS:
        a = [r for r in fin if r["eta"] <= 0.5 * tau]
        acc[str(tau)] = {"accepted": len(a), "false_accepts": sum(err(r) > tau for r in a),
                         "false_accepts_vs_original_prediction": sum(r["true_rel_L2"] > tau for r in a),
                         "good": sum(err(r) <= 0.5 * tau for r in fin),
                         "good_rejected": sum(err(r) <= 0.5 * tau and r["eta"] > 0.5 * tau for r in fin)}
    s = {"n": len(rows), "n_finite": len(fin), "effectivity_median": float(np.median(th)),
         "effectivity_p5": float(np.percentile(th, 5)), "effectivity_p95": float(np.percentile(th, 95)),
         "within_0.5_2": float(np.mean((th >= 0.5) & (th <= 2))), "spearman": CE._spearman(eta, e),
         "cost_ratio_median": float(np.median(cost)), "decisions": acc,
         "support_violation_median": float(np.median([r["support_violation"] for r in rows])),
         "support_violation_max": float(max(r["support_violation"] for r in rows)),
         "bc_changes_true_error_median": float(np.median([r["true_rel_L2_bc"] / r["true_rel_L2"] for r in rows]))}
    checks = {"CE1": s["within_0.5_2"] >= 0.9, "CE2": s["spearman"] >= 0.9,
              "CE3": all(v["false_accepts"] == 0 for v in acc.values()), "CE4": s["cost_ratio_median"] <= 0.15}
    out = {"note": "post hoc variant CE-bc (labelled, not pre-registered): the same tests as CE1-CE4 applied to the "
                   "certificate with the supports imposed; the pre-registered verdicts are in ce_score.json",
           "summary": s, "same_tests_as_preregistered": {k: "TRUE" if v else "FALSE" for k, v in checks.items()}}
    json.dump(out, open(os.path.join(HERE, "ce_score_bc.json"), "w"), indent=1)
    log(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "score"
    stamp = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
    {"run": run, "score": score}[what](stamp)
