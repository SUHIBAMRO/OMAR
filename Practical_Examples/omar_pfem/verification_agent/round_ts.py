"""Round TS (26 Dec 2026): certified trust-or-solve policy (pre-registration ts_preregistration.json).

Professor Rabczuk's direction B (sequential decisions: accept? refine? run the high-fidelity model?) with a
distribution-free guarantee: Learn-then-Test (Angelopoulos, Bates, Candes, Jordan, Lei, arXiv:2110.01052).

Policy for one query, given a tolerance tau on an error measure m of the paper's evaluation (no_qoi):
  1. operator prediction, supports imposed, repaired if inverted, one damped Newton step (round NC): the NC field and
     the certificate eta of round CE-bc (no reference used); cost nc_seconds;
  2. eta <= lambda: deliver the NC field; else: solve with the reference discretization (error 0 by definition),
     cost nc_seconds + reference_seconds (re-timed in round NC on the same machine).
Risk = P(delivered error > tau) = P(eta <= lambda and e_m(NC field) > tau).
lambda-hat by Learn-then-Test: fixed-sequence testing over a geometric grid of lambda (small to large), binomial
tail p-value p(lambda) = P(Bin(n, alpha) <= n R_hat(lambda)); continue while p <= delta; lambda-hat = the last
rejected lambda (none rejected: never accept). Guarantee P(risk(lambda-hat) <= alpha) >= 1 - delta when calibration
and test queries are exchangeable.

Splits: (a) class shift: calibrate on classes B, D, E, test on F, G, H (exchangeability does not hold; this is the
stress test); (b) 200 random 50/50 splits of the 633 predictions (seeds 0-199; exchangeable).
Baselines on the test queries: always the reference; the raw operator always accepted (its risk); an oracle that
knows the cheapest FEM level 2-8 meeting tau for each sample (exact evaluation, round QA; reference if none), which
no real policy can reach.

    python -m omar_pfem.verification_agent.round_ts score   -> ts_score.json (reads ncqc_runs/ via round_ncqc.load)
"""
import json
import os
import sys

import numpy as np
from scipy.stats import binom

from omar_pfem.verification_agent import round_ncqc as R
from omar_pfem.verification_agent import round_ncqc_score as S

HERE = R.HERE
ALPHA, DELTA = 0.10, 0.10
GRID = np.geomspace(1e-4, 1.0, 81)
CASES = (("rel_L2", 0.01), ("rel_L2", 0.03), ("stress_L2", 0.05), ("stress_L2", 0.10))
CAL, TEST = S.CAL_CLASSES, S.TEST_CLASSES
N_SPLITS = 200


def table(rows):
    fx = S.fem_exact()
    out = []
    for r in rows:
        ok = "corrected" in r
        t = {"class": r["class"], "source": r["source"], "i": r["i"],
             "eta": r["eta"] if ok and np.isfinite(r["eta"]) else np.inf,
             "nc_s": r.get("nc_seconds", r["certificate_seconds"]), "ref_s": r["timing"]["reference_seconds"]}
        for m, tau in CASES:
            t[f"nc_{m}"] = r["corrected"][m] if ok else np.inf
            t[f"raw_{m}"] = r["raw"][m] if "raw" in r else np.inf
            lv = [n for n in R.LEVELS if (r["class"], r["i"], n) in fx and fx[(r["class"], r["i"], n)][m] <= tau]
            t[f"oracle_s_{m}_{tau}"] = min(r["timing"][f"fem{n}_seconds"] for n in lv) if lv else t["ref_s"]
        out.append(t)
    return out


def ltt(eta, err, tau):
    """lambda-hat by fixed-sequence Learn-then-Test (None: no lambda certified, never accept)."""
    n = len(eta)
    lam = None
    for g in GRID:
        risk = np.mean((eta <= g) & (err > tau))
        if binom.cdf(int(round(n * risk)), n, ALPHA) <= DELTA:
            lam = float(g)
        else:
            break
    return lam


def evaluate(T, cal, test, m, tau):
    e_c = np.array([T[j]["eta"] for j in cal])
    x_c = np.array([T[j][f"nc_{m}"] for j in cal])
    lam = ltt(e_c, x_c, tau)
    e = np.array([T[j]["eta"] for j in test])
    x = np.array([T[j][f"nc_{m}"] for j in test])
    acc = (e <= lam) if lam is not None else np.zeros(len(test), bool)
    nc = np.array([T[j]["nc_s"] for j in test])
    ref = np.array([T[j]["ref_s"] for j in test])
    cost = nc + (~acc) * ref
    return {"lambda": lam, "n_cal": len(cal), "n_test": len(test), "accept_share": float(acc.mean()),
            "test_risk": float(np.mean(acc & (x > tau))),
            "raw_operator_risk": float(np.mean([T[j][f"raw_{m}"] > tau for j in test])),
            "nc_always_risk": float(np.mean(x > tau)),
            "cost_mean_s": float(cost.mean()), "reference_mean_s": float(ref.mean()),
            "cost_over_reference": float(cost.mean() / ref.mean()),
            "oracle_fem_mean_s": float(np.mean([T[j][f"oracle_s_{m}_{tau}"] for j in test]))}


def score(log=print):
    rows = R.load()
    if len(rows) != 633:
        raise SystemExit(f"STOP: {len(rows)} of 633 units in ncqc_runs")
    T = table(rows)
    idx_cal = [j for j, t in enumerate(T) if t["class"] in CAL]
    idx_test = [j for j, t in enumerate(T) if t["class"] in TEST]
    shift = {f"{m}_{tau}": evaluate(T, idx_cal, idx_test, m, tau) for m, tau in CASES}
    rand = {}
    for m, tau in CASES:
        res = []
        for s in range(N_SPLITS):
            p = np.random.default_rng(s).permutation(len(T))
            res.append(evaluate(T, list(p[:len(T) // 2]), list(p[len(T) // 2:]), m, tau))
        rand[f"{m}_{tau}"] = {"share_risk_le_alpha": float(np.mean([r["test_risk"] <= ALPHA for r in res])),
                              "test_risk_mean": float(np.mean([r["test_risk"] for r in res])),
                              "accept_share_mean": float(np.mean([r["accept_share"] for r in res])),
                              "cost_over_reference_mean": float(np.mean([r["cost_over_reference"] for r in res]))}
    pre = json.load(open(os.path.join(HERE, "ts_preregistration.json")))
    H = pre["hypotheses"]
    v = {"TS1": shift["rel_L2_0.03"]["test_risk"] <= ALPHA, "TS2": shift["rel_L2_0.01"]["test_risk"] <= ALPHA,
         "TS3": rand["rel_L2_0.01"]["share_risk_le_alpha"] >= 0.85,
         "TS4": shift["rel_L2_0.01"]["cost_over_reference"] <= 0.5,
         "TS5": shift["stress_L2_0.05"]["accept_share"] >= 0.5 and shift["stress_L2_0.05"]["test_risk"] <= ALPHA}
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "alpha": ALPHA, "delta": DELTA,
           "class_shift": shift, "random_splits": rand, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "ts_score.json"), "w"), indent=1)
    log("TS: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items()))
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["score"]:
        raise SystemExit("usage: python -m omar_pfem.verification_agent.round_ts score")
    score()
