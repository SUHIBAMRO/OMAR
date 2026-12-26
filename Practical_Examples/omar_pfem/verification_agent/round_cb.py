"""Round CB (26 Dec 2026): calibration of the agent's own pre-registered predictions.

Every round since 19 Dec freezes predictions before it runs and scores them afterwards. Those predictions were
stated as certain. This round asks whether a probability learned from the agent's own track record, known at the
time each round was frozen, would have described them better, and gives the probability that later
pre-registrations attach to each prediction (round LP is the first).

Data: every <round>_score.json whose hypotheses carry a prediction ('prediction' or 'predicted') and a verdict, and
the frozen time of its <round>_preregistration.json. A prediction counts as confirmed only if the verdict agrees with
it; an INCONCLUSIVE verdict counts as not confirmed (as in the score files).

Forecasts of "this prediction will be confirmed", for every prediction in the order of the rounds' frozen times,
using ONLY rounds frozen earlier (no look-ahead):
  certain      p = 1 (how the predictions were stated);
  half         p = 0.5;
  pooled       Laplace estimate (confirmed + 1) / (n + 2) over all earlier predictions;
  direction    the same, separately for predictions of True and of False (the agent's optimism shows as a lower
               confirmation rate for predicted successes).
Scores: Brier (mean squared error of p) and logarithmic loss (p clipped to [0.01, 0.99]).

    python -m omar_pfem.verification_agent.round_cb run        -> cb_result.json
    python -m omar_pfem.verification_agent.round_cb score      -> cb_score.json (pre-registration cb_preregistration.json)
    python -m omar_pfem.verification_agent.round_cb prob True   (probability for a new prediction of True)
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXCLUDE = {"cb", "lp", "cf", "ce", "st"}            # this batch's own rounds are not part of the history used here


def _bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().upper() in ("TRUE", "FALSE"):
        return v.strip().upper() == "TRUE"
    raise ValueError(f"not a boolean prediction: {v!r}")


def collect():
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "*_score.json"))):
        base = os.path.basename(f)[:-len("_score.json")]
        if base in EXCLUDE:
            continue
        d = json.load(open(f))
        H = d.get("hypotheses") if isinstance(d, dict) else None
        if not isinstance(H, dict) or not H:
            continue
        first = next(iter(H.values()))
        if not isinstance(first, dict) or not ({"prediction", "predicted"} & set(first)):
            continue
        pre = os.path.join(HERE, f"{base}_preregistration.json")
        if not os.path.exists(pre):
            raise SystemExit(f"STOP: {base} has predictions but no pre-registration file")
        P = json.load(open(pre))
        frozen = P.get("frozen_utc") or P.get("frozen") or P.get("preregistration_frozen")
        if not frozen:
            raise SystemExit(f"STOP: {base}_preregistration.json has no frozen time")
        for h, v in H.items():
            pred = _bool(v.get("prediction", v.get("predicted")))
            if "prediction_confirmed" in v:
                conf = bool(v["prediction_confirmed"])
                verdict = str(v.get("verdict"))
            elif "outcome" in v:                                   # gpu_timing: 'confirmed' / 'refuted'
                conf = v["outcome"] == "confirmed"
                verdict = "TRUE" if conf == pred else "FALSE"
            else:                                                  # ms, ms3, ng, pq_refine: verdict TRUE/FALSE/...
                verdict = str(v["verdict"]).upper()
                conf = verdict in ("TRUE", "FALSE") and (verdict == "TRUE") == pred
            rows.append({"round": base, "hypothesis": h, "frozen_utc": frozen[:19], "prediction": pred,
                         "verdict": verdict, "confirmed": conf})
    rows.sort(key=lambda r: (r["frozen_utc"], r["round"], r["hypothesis"]))
    return rows


def laplace(k, n):
    return (k + 1) / (n + 2)


def forecasts(rows):
    """Per row, the four forecasts from rounds frozen strictly earlier."""
    out = []
    for r in rows:
        past = [q for q in rows if q["frozen_utc"] < r["frozen_utc"]]
        same = [q for q in past if q["prediction"] == r["prediction"]]
        out.append(dict(r, certain=1.0, half=0.5,
                        pooled=laplace(sum(q["confirmed"] for q in past), len(past)),
                        direction=laplace(sum(q["confirmed"] for q in same), len(same)), n_past=len(past)))
    return out


def scores(F, keys=("certain", "half", "pooled", "direction")):
    out = {}
    for k in keys:
        y = [1.0 if f["confirmed"] else 0.0 for f in F]
        p = [f[k] for f in F]
        brier = sum((a - b) ** 2 for a, b in zip(p, y)) / len(F)
        pc = [min(max(a, 0.01), 0.99) for a in p]
        logl = -sum(b * math.log(a) + (1 - b) * math.log(1 - a) for a, b in zip(pc, y)) / len(F)
        out[k] = {"brier": brier, "log_loss": logl}
    return out


def probability(prediction, rows=None):
    """Probability that a new prediction of the given direction is confirmed, from the whole history."""
    rows = rows if rows is not None else collect()
    same = [r for r in rows if r["prediction"] == bool(prediction)]
    return laplace(sum(r["confirmed"] for r in same), len(same))


def run():
    rows = collect()
    F = forecasts(rows)
    rounds = sorted({r["round"] for r in rows}, key=lambda b: min(r["frozen_utc"] for r in rows if r["round"] == b))
    first = rows[0]["frozen_utc"]
    scored = [f for f in F if f["frozen_utc"] > first]              # the first round has no history
    res = {"n_predictions": len(rows), "n_rounds": len(rounds), "rounds": rounds,
           "by_direction": {str(d): {"n": sum(r["prediction"] == d for r in rows),
                                     "confirmed": sum(r["confirmed"] for r in rows if r["prediction"] == d),
                                     "inconclusive": sum(r["verdict"].startswith("INCONC") for r in rows
                                                         if r["prediction"] == d)}
                            for d in (True, False)},
           "n_scored": len(scored), "scores": scores(scored),
           "probability_now": {"True": probability(True, rows), "False": probability(False, rows)},
           "amendment": "After freezing, the first run stopped before any output because gpu_timing's pre-registration "
                         "stores its time under 'frozen'; the lookup now also reads 'frozen' and "
                         "'preregistration_frozen'. No forecast or score had been computed.",
           "rows": F}
    json.dump(res, open(os.path.join(HERE, "cb_result.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    return res


def score():
    pre = json.load(open(os.path.join(HERE, "cb_preregistration.json")))
    res = json.load(open(os.path.join(HERE, "cb_result.json")))
    S = res["scores"]
    checks = {"CB1": S["direction"]["brier"] < S["certain"]["brier"],
              "CB2": S["direction"]["brier"] < S["half"]["brier"],
              "CB3": S["direction"]["brier"] < S["pooled"]["brier"],
              "CB4": S["direction"]["log_loss"] < S["half"]["log_loss"]}
    H = {}
    for k, v in pre["hypotheses"].items():
        verdict = "TRUE" if checks[k] else "FALSE"
        H[k] = {"statement": v["statement"], "verdict": verdict, "prediction": v["prediction"], "p": v["p"],
                "prediction_confirmed": (verdict == "TRUE") == v["prediction"]}
    out = {"preregistration_frozen": pre["frozen_utc"], "scores": S, "n_scored": res["n_scored"], "hypotheses": H}
    json.dump(out, open(os.path.join(HERE, "cb_score.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "score":
        score()
    elif cmd == "prob":
        print(probability(_bool(sys.argv[2])))
