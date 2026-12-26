"""Round ST, POST HOC (26 Dec 2026, after round QA found the central-difference artifact of no_qoi.evaluate_fem):
the truth of round ST recomputed with the exact P2 evaluation (qoi_exact.evaluate_fem_exact) instead of
no_qoi.evaluate_fem, everything else unchanged (same classes, sample, levels, reference 64, robust load path,
prediction rule, scoring). Labelled post hoc: the pre-registered verdicts stay those of st_score.json.

    python -m omar_pfem.verification_agent.round_st_exact solve   -> st_runs_exact/<class>.json
    python -m omar_pfem.verification_agent.round_st_exact score   -> st_score_exact.json
"""
import json
import os
import sys
import time

from omar_pfem.verification_agent import round_st as S

OUT = os.path.join(S.HERE, "st_runs_exact")


def truth_exact(cls, log=print):
    from omar_pfem.verification_agent import class_generator  # noqa: F401
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import no_qoi as Q
    from omar_pfem.verification_agent import qoi_exact as E
    from omar_pfem.verification_agent import robust_load_path as RL
    pil = json.load(open(os.path.join(S.HERE, "no_runs", cls, "pilot.json")))
    mesh = pil["reference"]["mesh"]
    p = P.sample(cls, 10, 1)[0]
    t0 = time.time()
    ref = RL.solve(cls, p, S.REF, mesh)
    R = Q.RefFields(S._prob(cls, p), ref["level"], ref["u"])
    old = json.load(open(os.path.join(S.OUT, f"{cls}.json")))
    rows = []
    for n in S.LEVELS:
        try:
            s = RL.solve(cls, p, n, mesh)
            e = E.evaluate_fem_exact(R, R.prob, s["level"], s["u"])
            o = next(r for r in old["rows"] if r["n"] == n)
            rows.append({"n": n, "n_dof": int(s["level"]["n_dof"]), "seconds": o["seconds"],   # timing of the
                         "seconds_rerun": s["seconds"], "errors": {q: e[q] for q in S.QOIS},    # pre-registered run
                         "outside_fraction": e["outside_fraction"]})
            log(f"{cls} n={n}: " + ", ".join(f"{q} {e[q]:.2e}" for q in S.QOIS))
        except RL.LoadPathError as ex:
            rows.append({"n": n, "failed": str(ex)[:200]})
    return {"class": cls, "params": [float(x) for x in p], "mesh": mesh, "reference_level": S.REF,
            "reference_dof": int(ref["level"]["n_dof"]), "rows": rows, "evaluation": "qoi_exact",
            "seconds_total": time.time() - t0}


def solve(log=print):
    os.makedirs(OUT, exist_ok=True)
    classes, _ = S.sample(12)
    for c in classes:
        f = os.path.join(OUT, f"{c}.json")
        if os.path.exists(f):
            continue
        r = truth_exact(c, log)
        json.dump(r, open(f + ".tmp", "w"), indent=0)
        os.replace(f + ".tmp", f)
    log("DONE")


def score():
    """round_st.score on the exact truth (st_score_exact.json); the pre-registered st_score.json is kept."""
    keep_out, keep_here = S.OUT, S.HERE
    src = os.path.join(keep_here, "st_score.json")
    saved = open(src).read()
    try:
        S.OUT = OUT
        res = S.score()
        os.replace(src, os.path.join(keep_here, "st_score_exact.json"))
    finally:
        S.OUT = keep_out
        open(src, "w").write(saved)
    d = json.load(open(os.path.join(keep_here, "st_score_exact.json")))
    d["post_hoc"] = ("Truth recomputed with qoi_exact.evaluate_fem_exact after round QA; same classes, levels, "
                     "prediction and scoring as round ST; the pre-registered verdicts are those of st_score.json.")
    json.dump(d, open(os.path.join(keep_here, "st_score_exact.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)   # noqa: E731
    solve(log) if sys.argv[1] == "solve" else score()
