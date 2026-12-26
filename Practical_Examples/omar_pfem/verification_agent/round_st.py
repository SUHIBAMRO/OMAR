"""Round ST (26 Dec 2026): what the agent does when no coarse level meets the target.

In round NB, 26,360 of the 48,984 decisions had no level <= 8 meeting the target (stress_L2 in all 4,082 classes at
every target, rel_H1 1% in 2,898, rel_L2 0.1% in 2,297, energy 0.1% in 877). The memory answered '>8' and stopped.
Here it goes on: it extrapolates the error of the class beyond level 8 and picks the coarsest level of an extended
ladder (12, 16, 24, 32, 48) that meets the target, with a predicted solve time.

Prediction for a new class at level n > 8 (memory only, no solve of the new class):
  * the 3 nearest held classes (knowledge._nearest, as the memory does);
  * for each, a power law e(n) = a n^-r fitted (least squares in log-log) to its errors at levels 4, 6 and 8, r clamped
    to [0.3, 3]; the prediction is the geometric mean of the three extrapolations;
  * corrected by the memory's bias and safety factor (knowledge.calibration over all held classes, as
    choose_level_v2), i.e. the same correction as for the coarse levels;
  * time: the growth from level 8, (n / 8)^beta, beta = mean of the neighbours' log-log slopes of CPU seconds over
    levels 4-8; compared with the measured growth seconds(n) / seconds(8) of the same run (the memory's seconds
    were measured on cluster nodes, this run on another machine, so absolute times are not comparable).
Truth: the class's first test sample (same parameters as round NB) solved at levels 8, 12, 16, 24, 32, 48 on the
class's mesh family (uniform or graded, from its pilot) and at level 64 as the reference, by the robust load path
(robust_load_path.solve: the production equilibrium where the production solver converges). Errors by
no_qoi.evaluate_fem against level 64. A target is scored only if the 48-vs-64 difference is below a third of it.

    python -m omar_pfem.verification_agent.round_st solve [--n 12]     -> st_runs/<class>.json
    python -m omar_pfem.verification_agent.round_st score              -> st_score.json (st_preregistration.json)
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "st_runs")
LEVELS = (8, 12, 16, 24, 32, 48)
REF = 64
EXT = (12, 16, 24, 32, 48)
QOIS = ("rel_L2", "rel_H1", "energy", "stress_L2")
TARGETS = (1e-2, 3e-3, 1e-3)
SEED = 27


def sample(n):
    """n classes (seeded) of round NB in which the memory answered '>8' for stress_L2 at 1%."""
    d = json.load(open(os.path.join(HERE, "knowledge_experiment_nb.json")))
    pool = sorted({r["class"] for r in d["rows"] if r["qoi"] == "stress_L2" and r["target"] == 1e-2
                   and r["improved_growing"] == ">8"})
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(pool, n, replace=False).tolist()), len(pool)


def truth(cls, log=print):
    from omar_pfem.verification_agent import class_generator  # noqa: F401
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import no_qoi as Q
    from omar_pfem.verification_agent import robust_load_path as RL
    pil = json.load(open(os.path.join(HERE, "no_runs", cls, "pilot.json")))
    mesh = pil["reference"]["mesh"]
    p = P.sample(cls, 10, 1)[0]
    t0 = time.time()
    ref = RL.solve(cls, p, REF, mesh)
    log(f"{cls} reference level {REF} ({mesh}): {ref['level']['n_dof']} dof, {ref['seconds']:.0f} s")
    R = Q.RefFields(_prob(cls, p), ref["level"], ref["u"])
    rows = []
    for n in LEVELS:
        try:
            s = RL.solve(cls, p, n, mesh)
            e = Q.evaluate_fem(R, R.prob, s["level"], s["u"])
            rows.append({"n": n, "n_dof": int(s["level"]["n_dof"]), "seconds": s["seconds"],
                         "errors": {q: e[q] for q in QOIS}})
            log(f"{cls} n={n}: " + ", ".join(f"{q} {e[q]:.2e}" for q in QOIS) + f" ({s['seconds']:.1f} s)")
        except RL.LoadPathError as ex:
            rows.append({"n": n, "failed": str(ex)[:200]})
            log(f"{cls} n={n}: FAILED {ex}")
    return {"class": cls, "params": [float(x) for x in p], "mesh": mesh, "reference_level": REF,
            "reference_dof": int(ref["level"]["n_dof"]), "reference_seconds": ref["seconds"], "rows": rows,
            "seconds_total": time.time() - t0}


def _prob(cls, p):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    return G2.make(P.CLASSES[cls]["description"](p))


def predict(cls, fem, cal):
    """Extended-ladder predictions and times for class cls from the memory without cls."""
    from omar_pfem.verification_agent import knowledge as K
    others = [r for r in fem if r["class"] != cls]
    mine = {r["level"]: r for r in fem if r["class"] == cls}
    f = mine[min(mine)]["features"]
    near = K._nearest(others, f, None)
    out = {"neighbours": near, "pred": {}, "seconds": {}}
    for q in QOIS:
        ex = []
        for c in near:
            rr = {r["level"]: r["errors_mean"][q] for r in others if r["class"] == c}
            x = np.log([4, 6, 8])
            y = np.log([max(rr[n], 1e-30) for n in (4, 6, 8)])
            slope, icpt = np.polyfit(x, y, 1)
            r = float(np.clip(-slope, 0.3, 3.0))
            ex.append([math.log(rr[8]) - r * math.log(n / 8) for n in EXT])
        bias, safety = cal[q]
        out["pred"][q] = {n: float(math.exp(np.mean([e[j] for e in ex])) * math.exp(bias) * safety)
                          for j, n in enumerate(EXT)}
    tt = []
    for c in near:
        rr = {r["level"]: r["seconds_cpu"] for r in others if r["class"] == c and r["seconds_cpu"]}
        if all(n in rr for n in (4, 6, 8)):
            beta = float(np.polyfit(np.log([4, 6, 8]), np.log([rr[4], rr[6], rr[8]]), 1)[0])
            tt.append(beta)
    out["growth"] = {n: float((n / 8) ** np.mean(tt)) for n in EXT} if tt else {}
    return out


def calibration_all(fem, classes):
    """The memory's bias and safety factor over all held classes (knowledge.calibration), per QoI, holding out
    the sampled classes."""
    from omar_pfem.verification_agent import knowledge as K
    held = sorted({r["class"] for r in fem} - set(classes))
    out = {}
    for q in QOIS:
        bias, spread = K.calibration(fem, q, held, set(classes))
        out[q] = (bias, math.exp(min(max(spread, 0.0), math.log(3.0))))
    return out


def solve_all(n, log=print):
    os.makedirs(OUT, exist_ok=True)
    cl, pool = sample(n)
    log(f"sample of {n} from {pool} classes: {cl}")
    for c in cl:
        f = os.path.join(OUT, f"{c}.json")
        if os.path.exists(f):
            continue
        res = truth(c, log)
        json.dump(res, open(f + ".tmp", "w"), indent=1)
        os.replace(f + ".tmp", f)


def score(n=12, log=print):
    from omar_pfem.verification_agent import round_cf as CF
    pre = json.load(open(os.path.join(HERE, "st_preregistration.json")))
    cl, pool = sample(n)
    fem = CF._fem()
    cal = calibration_all(fem, cl)
    rows = []
    for c in cl:
        T = json.load(open(os.path.join(OUT, f"{c}.json")))
        ok = {r["n"]: r for r in T["rows"] if "errors" in r}
        if 48 not in ok:
            continue
        pr = predict(c, fem, cal)
        for q in QOIS:
            for t in TARGETS:
                d48 = ok[48]["errors"][q]            # level 48 against level 64
                scorable = d48 <= t / 3
                pick = next((m for m in EXT if pr["pred"][q][m] <= t), ">48")
                meets = [m for m in LEVELS if m in ok and ok[m]["errors"][q] <= t]
                oracle = meets[0] if meets else None
                row = {"class": c, "qoi": q, "target": t, "scorable": scorable, "pick": pick, "oracle": oracle,
                       "pred_at_pick": pr["pred"][q].get(pick) if pick != ">48" else None,
                       "actual_at_pick": ok[pick]["errors"][q] if pick in ok else None}
                row["acc_miss"] = pick != ">48" and pick in ok and ok[pick]["errors"][q] > t
                row["over"] = pick == ">48" and oracle is not None
                if pick in ok and pick in pr["growth"] and 8 in ok:
                    row["seconds_ratio"] = pr["growth"][pick] / (ok[pick]["seconds"] / ok[8]["seconds"])
                rows.append(row)
    S = [r for r in rows if r["scorable"]]
    s1 = [r for r in S if r["qoi"] == "stress_L2" and r["target"] == 1e-2 and r["pick"] != ">48"]
    picked = [r for r in S if r["pick"] != ">48"]
    sr = [r["seconds_ratio"] for r in rows if "seconds_ratio" in r]
    st1 = [r for r in S if r["qoi"] == "stress_L2" and r["target"] == 1e-2]
    summ = {"n_classes": len(cl), "pool": pool, "n_rows": len(rows), "n_scorable": len(S),
            "stress1_pick_meets": float(np.mean([not r["acc_miss"] for r in s1])) if s1 else None, "n_stress1": len(s1),
            "acc_miss_all": float(np.mean([r["acc_miss"] for r in picked])) if picked else None, "n_picked": len(picked),
            "over_rate": float(np.mean([r["over"] for r in S])) if S else None,
            "time_within_2": float(np.mean([0.5 <= x <= 2 for x in sr])) if sr else None, "n_time": len(sr),
            "stress1_oracle_le48": float(np.mean([r["oracle"] is not None for r in st1])) if st1 else None,
            "calibration": {q: list(v) for q, v in cal.items()}}
    summ["n_stress1_scorable"] = len(st1)
    # amendment (st_preregistration.json): a hypothesis without scorable data is INCONCLUSIVE
    checks = {"ST1": None if not s1 else summ["stress1_pick_meets"] >= 0.8,
              "ST2": None if not picked else summ["acc_miss_all"] <= 0.2,
              "ST3": None if not sr else summ["time_within_2"] >= 0.7,
              "ST4": None if not st1 else summ["stress1_oracle_le48"] >= 0.75}
    H = {}
    for k, v in pre["hypotheses"].items():
        verdict = "INCONCLUSIVE" if checks[k] is None else ("TRUE" if checks[k] else "FALSE")
        H[k] = {"statement": v["statement"], "verdict": verdict, "prediction": v["prediction"], "p": v["p"],
                "prediction_confirmed": verdict != "INCONCLUSIVE" and (verdict == "TRUE") == v["prediction"]}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": H, "rows": rows}
    json.dump(out, open(os.path.join(HERE, "st_score.json"), "w"), indent=1)
    log(json.dumps(summ, indent=1))
    log(json.dumps({k: (v["verdict"], v["prediction_confirmed"]) for k, v in H.items()}))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["solve", "score"])
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args(argv)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    if a.cmd == "solve":
        solve_all(a.n, log)
    else:
        score(a.n, log)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
