"""Post hoc check of round NC (27 Dec 2026, labelled post hoc): is the reaction error after ONE Newton step a property
of the one-step correction, or an error of the reaction evaluation?

Seen before writing this check: on the partial NC results the corrected field's reaction error was larger than the raw
prediction's in many units (it falls against the supports-imposed prediction, e.g. 0.131 raw -> 0.331 supports imposed
-> 0.145 corrected). If the evaluation is right, further Newton steps of the same reference discretisation must drive
every error, the reaction included, to the level of the stored reference (which is itself a converged Newton solution
of this discretisation, residual about 1e-10). This script takes the units with the largest corrected reaction error,
starts from the supports-imposed (repaired) prediction exactly as round NC does (round_ce.certify), and takes up to
MAX_STEPS Newton steps, each damped like the NC step (first of 1, 1/2, 1/4, 1/8 with det F > 0 at every reference
quadrature point), evaluating all platform measures after every step with the same evaluation as round NC.

    python -m omar_pfem.verification_agent.round_nc_reaction_check [--n 12] [--max-steps 6]   -> nc_reaction_check.json

27 Dec, after the first run (6 steps, nc_reaction_check_6steps.json: 2 of 12 below 1e-6, both converged to 1e-9 and
1e-14; 6 of 12 could take no admissible step): added --max-steps and the self-check of the stored reference through the
same evaluation (its reaction error must be ~0; this only guards the evaluation code, since it compares the reference
with itself: the real test is that every converged unit reaches ~0), both post hoc.
25-step run: 6 of 12 converge (reaction 1e-11 to 1e-15, all pass); the other 6 find no admissible step (alpha 0).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from omar_pfem.verification_agent import round_ce as CE
from omar_pfem.verification_agent import round_ncqc as NC

OUT = os.path.join(CE.HERE, "nc_reaction_check.json")
MAX_STEPS = 6
PASS = 1e-6          # the reaction error after the last step must be below this (the reference's own residual ~1e-10)


def pick(n):
    rows = [r for r in NC.load() if isinstance(r.get("corrected"), dict) and isinstance(r.get("raw"), dict)
            and np.isfinite(r["corrected"].get("reaction", np.nan))]
    rows.sort(key=lambda r: -r["corrected"]["reaction"])
    out, seen = [], set()
    for r in rows:                                   # the worst units, at most two per class
        k = r["class"]
        if sum(1 for c in seen if c[0] == k) >= 2:
            continue
        seen.add((k, r["source"], r["i"]))
        out.append(r)
        if len(out) == n:
            break
    return out


def check(r):
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_qoi as Q
    cls, i = r["class"], r["i"]
    f = os.path.join(CE.REPO, r["file"])
    Z = np.load(os.path.join(CE.HERE, "no_runs", cls, "test.npz"))
    nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
    prob, lev = CE.stored_level(cls, i, Z)
    lev["nodes"] = nodes
    pred = np.load(f)[f"pred_{i}"]
    u = pred.copy()
    u[lev["fixed"]] = 0.0
    try:
        rp, lq, U, _ = Q.reference(cls, "test", i, Z)
        ref = Q.RefFields(rp, lq, U)
        ev = lambda v: Q.evaluate_nodal(ref, v)                                                         # noqa: E731
    except RuntimeError:
        ev = Q.StoredRef(cls, "test", i, Z).evaluate
    q = NC.QoI(cls, i, Z, u)
    ref_self = ev(u_ref)                                          # the stored reference through the same evaluation
    steps = []
    t0 = time.perf_counter()
    for k in range(1, MAX_STEPS + 1):
        c, fields = CE.certify(prob, lev, u, nodes, elems)
        if fields is None:
            steps.append({"step": k, "failed": True})
            break
        up, uc = fields
        if k == 1:
            steps.append({"step": 0, "errors": ev(up)})          # the supports-imposed (repaired) prediction
        d = uc - up
        alpha = next((a for a in NC.ALPHAS if NC.min_det(q, up + a * d) > 0), 0.0)
        u = up + alpha * d
        e = ev(u)
        steps.append({"step": k, "alpha": alpha, "residual_norm_before": c["residual_norm"], "eta": c["eta"],
                      "errors": e})
        if alpha == 0.0 or (e.get("rel_L2", 1) < 1e-10 and e.get("reaction", 1) < 1e-10):
            break
    last = steps[-1].get("errors", {})
    first = next((s for s in steps if s["step"] == 1), {}).get("errors", {})
    return {"class": cls, "source": r["source"], "i": i, "stored_reaction": {"raw": r["raw"]["reaction"],
            "pred_bc": r["pred_bc"]["reaction"], "corrected": r["corrected"]["reaction"]},
            "step1_reproduces_nc": bool(abs(first.get("reaction", np.nan) - r["corrected"]["reaction"])
                                        <= 1e-9 + 1e-6 * abs(r["corrected"]["reaction"])) if r.get("alpha") == 1.0 else None,
            "nc_alpha": r.get("alpha"), "steps": steps, "seconds": time.perf_counter() - t0,
            "final_reaction": last.get("reaction"), "final_rel_L2": last.get("rel_L2"),
            "reference_self": {"reaction": ref_self["reaction"], "rel_L2": ref_self["rel_L2"]},
            "converged": bool(last.get("rel_L2", 1) < 1e-8), "stuck": bool(steps[-1].get("alpha", 1) == 0.0),
            "passes": bool(last.get("reaction", 1) < PASS)}


def main(argv=None):
    global MAX_STEPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    a = ap.parse_args(argv)
    MAX_STEPS = a.max_steps
    rows = pick(a.n)
    if len(rows) < min(a.n, 4):
        raise SystemExit(f"STOP: only {len(rows)} NC units with a reaction error found")
    res = []
    for r in rows:
        x = check(r)
        res.append(x)
        print(f"{x['class']} {x['source']} {x['i']}: reaction " +
              " -> ".join(f"{s['errors']['reaction']:.2e}" for s in x["steps"] if "errors" in s) +
              f" | rel_L2 final {x['final_rel_L2']:.1e} | passes {x['passes']}", flush=True)
    out = {"posthoc": True, "pass_threshold": PASS, "max_steps": MAX_STEPS, "units": res,
           "all_pass": all(x["passes"] for x in res),
           "converged_units_pass": all(x["passes"] for x in res if x["converged"]),
           "reference_self_reaction_max": max(x["reference_self"]["reaction"] for x in res),
           "step1_reproduces_nc": [x["step1_reproduces_nc"] for x in res]}
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print(f"{sum(x['passes'] for x in res)}/{len(res)} units reach a reaction error below {PASS:g}; converged "
          f"{sum(x['converged'] for x in res)}, stuck {sum(x['stuck'] for x in res)}, all converged pass "
          f"{out['converged_units_pass']}, reference self-check max {out['reference_self_reaction_max']:.1e}")
    return 0 if out["converged_units_pass"] and out["reference_self_reaction_max"] < PASS else 1


if __name__ == "__main__":
    sys.exit(main())
