"""Choice between FEM and a trained neural operator for a parametrised problem class (4 Dec 2026; next
step 1 of the update of 4 Dec; reply of 30 Nov, point c: the agent selects the most accurate and
efficient approach itself).

The question for a new class is: for N expected queries, is it cheaper to solve each query by FEM, or
to generate training data, train a neural operator once and evaluate it N times, at the same accuracy?
Everything the prediction uses is known BEFORE any training on the class:

  * the coarse FEM levels of the class (mean relative L2 error and CPU time per sample on its test set,
    a few minutes of computation);
  * the cost of one reference sample (measured while generating the test set) and the planned number
    of training samples;
  * the neural-operator evidence of the OTHER classes: the architecture with the smallest geometric-mean
    error, that geometric mean as the expected error, the median training time per training sample and
    the median inference time.

Prediction: the matched FEM level is the coarsest level whose mean error is at most the expected error;
break-even N* = (generation + training) / (FEM time - inference time); for N queries the neural
operator is chosen when N > N*, FEM otherwise. The comparison is against FEM on the CPU (scikit-fem +
PARDISO), whose timings were all measured on the same machine; GPU timings differ between cluster runs.

    python -m omar_pfem.verification_agent.method_choice loo          # leave one class out, classes A-F
    python -m omar_pfem.verification_agent.method_choice predict G_nh_stepped_plate   # before training
    python -m omar_pfem.verification_agent.method_choice recommend E_nh_square_hole 5000
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "no_runs")
CPU = "cpu (scikit-fem + PARDISO)"
QUERIES = (100, 1_000, 10_000, 100_000)
CLASS_DIR = {"A_nh_plate_hole": "class_A"}


def _dir(cls):
    return os.path.join(RUNS, CLASS_DIR.get(cls, cls))


def fem_levels(cls):
    """{level: (mean rel L2, mean CPU seconds)} on the class's test set."""
    rows = json.load(open(os.path.join(_dir(cls), "fem_coarse_cpu.json")))["rows"]
    return {n: (float(np.mean([r["rel_L2"] for r in rows if r["n"] == n and "rel_L2" in r])),
                float(np.mean([r["seconds"] for r in rows if r["n"] == n and "seconds" in r])))
            for n in sorted({r["n"] for r in rows})}


def known_before_training(cls, n_train=None):
    z = np.load(os.path.join(_dir(cls), "test.npz"))
    if n_train is None:
        tr = os.path.join(_dir(cls), "train.npz")
        n_train = len(np.load(tr)["params"]) if os.path.exists(tr) else 100
    return {"fem": fem_levels(cls), "seconds_per_sample": float(np.mean(z["seconds"])), "n_train": n_train}


def evidence():
    """Measured neural-operator results per class (best seed of each architecture) and the actual
    generation cost of the training set."""
    out = {}
    A = json.load(open(os.path.join(HERE, "no_assessment_score.json")))
    out["A_nh_plate_hole"] = {"generation_seconds": A["generation_seconds_cpu_400"], "arch": {
        a: {"err": e["mean_rel_L2"], "train": e["train_seconds"], "inf": e["inference_total_seconds"]}
        for a, e in A["architectures"].items()}}
    for tag in ("BC", "D", "EF", "GH"):
        if not os.path.exists(os.path.join(HERE, f"no_platform_{tag}_score.json")):
            continue
        S = json.load(open(os.path.join(HERE, f"no_platform_{tag}_score.json")))
        for c, v in S["classes"].items():
            if not v["architectures"]:
                continue
            out[c] = {"generation_seconds": v["generation_cpu_seconds_train"], "arch": {
                a: {"err": e["mean_rel_L2"], "train": e["train_seconds"], "inf": e["inference_total_seconds"]}
                for a, e in v["architectures"].items()}}
    for c in out:
        out[c]["n_train"] = known_before_training(c)["n_train"]
    return out


def gmean(x):
    return float(math.exp(np.mean(np.log(x))))


def predict(cls, ev, n_train=None):
    """Prediction for class cls from the other classes in ev (cls itself is never used)."""
    others = {c: v for c, v in ev.items() if c != cls}
    archs = set.intersection(*(set(v["arch"]) for v in others.values()))
    g = {a: gmean([v["arch"][a]["err"] for v in others.values()]) for a in archs}
    arch = min(g, key=g.get)
    e_hat = g[arch]
    k = known_before_training(cls, n_train)
    lv = [(n, e, t) for n, (e, t) in sorted(k["fem"].items()) if e <= e_hat]
    n, e_fem, t_fem = lv[0] if lv else (max(k["fem"]), *k["fem"][max(k["fem"])])
    train_per_sample = float(np.median([v["arch"][arch]["train"] / v["n_train"] for v in others.values()]))
    inf = float(np.median([v["arch"][arch]["inf"] for v in others.values()]))
    gen = k["seconds_per_sample"] * k["n_train"]
    train = train_per_sample * k["n_train"]
    gain = t_fem - inf
    return {"architecture": arch, "expected_error": e_hat, "matched_level": n, "matched_level_error": e_fem,
            "fem_seconds": t_fem, "level_beyond_measured": not lv, "generation_seconds": gen,
            "training_seconds": train, "inference_seconds": inf,
            "break_even": (gen + train) / gain if gain > 0 else math.inf,
            "choice": {N: ("neural operator" if gain > 0 and N > (gen + train) / gain else "FEM") for N in QUERIES}}


def actual(cls, ev, arch):
    """The measured costs at matched accuracy for architecture arch."""
    v = ev[cls]["arch"][arch]
    fem = fem_levels(cls)
    n, (e_fem, t_fem) = next(((n, et) for n, et in sorted(fem.items()) if et[0] <= v["err"]),
                             (max(fem), fem[max(fem)]))
    fixed = ev[cls]["generation_seconds"] + v["train"]
    gain = t_fem - v["inf"]
    be = fixed / gain if gain > 0 else math.inf
    cost = lambda N, m: N * t_fem if m == "FEM" else fixed + N * v["inf"]
    return {"error": v["err"], "matched_level": n, "fem_seconds": t_fem, "break_even": be,
            "best": {N: ("neural operator" if N > be else "FEM") for N in QUERIES}, "cost": cost}


def evaluate(classes, ev, log=print):
    rows = []
    for c in classes:
        p = predict(c, ev)
        a = actual(c, ev, p["architecture"])
        agree = {N: p["choice"][N] == a["best"][N] for N in QUERIES}
        regret = {N: a["cost"](N, p["choice"][N]) / min(a["cost"](N, "FEM"), a["cost"](N, "neural operator"))
                  for N in QUERIES}
        ratio = p["break_even"] / a["break_even"]
        rows.append({"class": c, "predicted": {k: v for k, v in p.items()},
                     "actual": {k: v for k, v in a.items() if k != "cost"},
                     "break_even_ratio": ratio, "agree": agree, "regret": regret})
        log(f"{c}: {p['architecture']} expected {p['expected_error']:.2e} (actual {a['error']:.2e}); level "
            f"{p['matched_level']} vs {a['matched_level']}; break-even {p['break_even']:,.0f} vs "
            f"{a['break_even']:,.0f} (ratio {ratio:.2f}); choices agree {sum(agree.values())}/4; "
            f"worst regret {max(regret.values()):.2f}")
    return rows


def recommend(cls, n_queries, n_train=None):
    """The agent's decision for a class and an expected number of queries, with its reason."""
    p = predict(cls, evidence(), n_train)
    m = "neural operator" if n_queries > p["break_even"] else "FEM"
    why = (f"{m}: {n_queries:,} queries against a predicted break-even of {p['break_even']:,.0f} "
           f"({p['architecture']}, expected error {p['expected_error']:.1e}, matched FEM level "
           f"{p['matched_level']} at {p['fem_seconds']:.2f} s per query; generation {p['generation_seconds']:,.0f} s "
           f"+ training {p['training_seconds']:,.0f} s)")
    return {"method": m, "reason": why, "prediction": p}


def loo(log=print):
    ev = evidence()
    rows = evaluate(sorted(ev), ev, log)
    pre = json.load(open(os.path.join(HERE, "method_choice_preregistration.json")))
    within3 = sum(1 for r in rows if 1 / 3 <= r["break_even_ratio"] <= 3)
    agree = sum(sum(r["agree"].values()) for r in rows)
    worst = max(max(r["regret"].values()) for r in rows)
    out = {"preregistration_frozen": pre["frozen_utc"], "rows": rows,
           "M1": {"within_factor_3": within3, "of": len(rows), "confirmed": within3 >= len(rows) - 1},
           "M2": {"agree": agree, "of": 4 * len(rows), "confirmed": agree >= 0.9 * 4 * len(rows)},
           "M3": {"worst_regret": worst, "confirmed": worst <= 2.0}}
    json.dump(out, open(os.path.join(HERE, "method_choice_loo_score.json"), "w"), indent=1,
              default=lambda o: o if not isinstance(o, float) or math.isfinite(o) else str(o))
    log({k: out[k] for k in ("M1", "M2", "M3")})
    return out


def score_gh(log=print):
    """M4-M5: the predictions frozen in method_choice_GH_predictions.json against the measured G and H."""
    fr = json.load(open(os.path.join(HERE, "method_choice_GH_predictions.json")))
    S = json.load(open(os.path.join(HERE, "no_platform_GH_score.json")))
    ev = evidence()                       # now includes G and H (measured)
    rows = []
    for c, p in fr["predictions"].items():
        a = actual(c, ev, p["architecture"])
        choice = {int(N): m for N, m in p["choice"].items()}
        agree = {N: choice[N] == a["best"][N] for N in QUERIES}
        regret = {N: a["cost"](N, choice[N]) / min(a["cost"](N, "FEM"), a["cost"](N, "neural operator"))
                  for N in QUERIES}
        rows.append({"class": c, "predicted_break_even": p["break_even"], "actual_break_even": a["break_even"],
                     "ratio": p["break_even"] / a["break_even"], "predicted_level": p["matched_level"],
                     "actual_level": a["matched_level"], "expected_error": p["expected_error"],
                     "actual_error": a["error"], "agree": agree, "regret": regret})
        log(f"{c}: break-even predicted {p['break_even']:,.0f}, actual {a['break_even']:,.0f} "
            f"(ratio {p['break_even'] / a['break_even']:.2f}); level {p['matched_level']} vs {a['matched_level']}; "
            f"agree {sum(agree.values())}/4; worst regret {max(regret.values()):.2f}")
    ok = sum(sum(r["agree"].values()) for r in rows)
    out = {"predictions_frozen": fr["frozen_utc"], "rows": rows,
           "M4": {"ratios": [r["ratio"] for r in rows], "confirmed": all(1 / 3 <= r["ratio"] <= 3 for r in rows)},
           "M5": {"agree": ok, "of": 4 * len(rows), "confirmed": ok >= 7},
           "worst_regret": max(max(r["regret"].values()) for r in rows)}
    json.dump(out, open(os.path.join(HERE, "method_choice_GH_score.json"), "w"), indent=1)
    log({k: out[k] for k in ("M4", "M5", "worst_regret")})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "loo":
        loo()
    elif sys.argv[1] == "score_gh":
        score_gh()
    elif sys.argv[1] == "recommend":
        print(recommend(sys.argv[2], int(sys.argv[3]))["reason"])
    else:
        ev = evidence()
        p = predict(sys.argv[2], ev, n_train=int(sys.argv[3]) if len(sys.argv) > 3 else None)
        print(json.dumps(p, indent=1))
