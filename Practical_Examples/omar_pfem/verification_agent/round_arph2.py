"""Round AR-PH2 (pre-registered in arph2_preregistration.json): the admissibility repair (admissible_repair.repair,
as in round AR, default options) applied to the 120 final runs of round PH2 (classes B, D, F, G; DeepONet and
Transolver-FiLM; modes l2, l2h1, physics, physics_adm, l2h1_adm; seeds 0-2), every test sample evaluated with
no_qoi.StoredRef before and after. The predictions are the stored ph2_runs/<cls>/<arch>_<mode>_seed<s>_pred.npz
(fetched from the cluster, ph2_preds.tar.gz md5 7cb9547c11590e81f0c7ce5ffb01dc61).

    python -m omar_pfem.verification_agent.round_arph2 run --src <dir with ph2_runs/*/*_pred.npz>
    python -m omar_pfem.verification_agent.round_arph2 score
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arph2_runs")
Q = ("rel_L2", "rel_H1", "energy", "stress_L2", "local_vm_all", "reaction")


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def run_case(cls, name, src, log=print):
    from omar_pfem.verification_agent import admissible_repair as AR
    from omar_pfem.verification_agent.no_qoi import StoredRef
    path = os.path.join(OUT, cls, f"{name}.json")
    if os.path.exists(path):
        return json.load(open(path))
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = np.load(os.path.join(src, "ph2_runs", cls, f"{name}_pred.npz"))
    rows = []
    for i in range(len(Z["params"])):
        R = StoredRef(cls, "test", i, Z)
        u = P[f"pred_{i}"]
        if u.shape != R.nodes.shape:
            raise RuntimeError(f"{cls} {name} sample {i}: prediction {u.shape} vs mesh {R.nodes.shape}")
        ur, info = AR.repair(R.nodes, R.elems, u, R.prob)
        before = R.evaluate(u)
        row = {"i": i, **info, "before": {q: _f(before[q]) for q in Q}}
        row["after"] = {q: _f(v) for q, v in R.evaluate(ur).items() if q in Q} if info["repaired"] else row["before"]
        rows.append(row)
    d = {"class": cls, "run": name, "rows": rows, "n_inverted_samples": sum(r["repaired"] for r in rows),
         "n_success": sum(r["repaired"] and r["success"] for r in rows)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w"), indent=0)
    log(f"ARPH2 {cls:20s} {name:34s} inverted {d['n_inverted_samples']:2d}/{len(rows)}, repaired {d['n_success']}")
    return d


def run(src, log=print):
    pre = json.load(open(os.path.join(HERE, "arph2_preregistration.json")))
    log(f"preregistration frozen {pre['frozen_utc']}")
    files = sorted(glob.glob(os.path.join(src, "ph2_runs", "*", "*_pred.npz")))
    if len(files) != 120:
        raise SystemExit(f"STOP: {len(files)} prediction files, expected 120")
    for f in files:
        run_case(f.split(os.sep)[-2], os.path.basename(f)[:-len("_pred.npz")], src, log)


def score(log=print):
    pre = json.load(open(os.path.join(HERE, "arph2_preregistration.json")))
    H = pre["hypotheses_and_predictions"]
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*", "*.json")))]
    mode = lambda d: d["run"].split("_", 2)[-1].rsplit("_seed", 1)[0] if not d["run"].startswith("transolver_film") else d["run"][len("transolver_film_"):].rsplit("_seed", 1)[0]
    arch = lambda d: "transolver_film" if d["run"].startswith("transolver_film") else "deeponet"
    for d in D:
        d["mode"], d["arch"] = (d["run"].split("deeponet_", 1)[1] if arch(d) == "deeponet" else d["run"][len("transolver_film_"):]).rsplit("_seed", 1)[0], arch(d)
        d["seed"] = int(d["run"].rsplit("_seed", 1)[1])
    cases = [d for d in D if d["n_inverted_samples"] > 0]
    data = [d for d in cases if d["mode"] in ("l2", "l2h1", "l2h1_adm")]
    phys = [d for d in cases if d["mode"] in ("physics", "physics_adm")]
    mean = lambda v: float(np.mean(v)) if len(v) else None
    res = {}
    res["AP1_success_data"] = [d["n_success"] == d["n_inverted_samples"] for d in data]
    res["AP2_displacement_kept"] = [mean([r["after"]["rel_L2"] for r in d["rows"]]) <= 1.01 * mean([r["before"]["rel_L2"] for r in d["rows"]]) for d in cases]
    def stress_falls(d):
        rep = [r for r in d["rows"] if r["repaired"] and r["success"]]
        b = [r["before"]["stress_L2"] for r in rep]; a = [r["after"]["stress_L2"] for r in rep]
        return bool(rep) and None not in a and None not in b and mean(a) < mean(b)
    res["AP3_stress"] = [stress_falls(d) for d in cases]
    res["AP4_success_physics"] = [d["n_success"] == d["n_inverted_samples"] for d in phys]
    st = lambda d: mean([r["after"]["stress_L2"] for r in d["rows"] if r["after"]["stress_L2"] is not None])
    pairs = []
    for d in D:
        if d["mode"] == "l2h1":
            e = next((x for x in D if (x["class"], x["arch"], x["seed"], x["mode"]) == (d["class"], d["arch"], d["seed"], "l2h1_adm")), None)
            if e is not None and st(d) is not None and st(e) is not None:
                pairs.append(st(d) < st(e))
    res["AP5_penalty_not_needed"] = pairs
    thr = {"AP1_success_data": 0.9, "AP2_displacement_kept": 0.9, "AP3_stress": 2 / 3, "AP4_success_physics": 0.9, "AP5_penalty_not_needed": 2 / 3}
    out = {"preregistration_frozen": pre["frozen_utc"], "n_runs": len(D), "n_cases": len(cases),
           "inverted_samples": sum(d["n_inverted_samples"] for d in D), "repaired_samples": sum(d["n_success"] for d in D), "hypotheses": {}}
    for k, v in res.items():
        n, s = len(v), int(sum(v))
        verdict = "INCONCLUSIVE" if n < pre["min_cases"] else ("TRUE" if s >= thr[k] * n else "FALSE")
        out["hypotheses"][k] = {"count": f"{s}/{n}", "threshold": thr[k], "verdict": verdict, "prediction": H[k]["prediction"],
                                "prediction_confirmed": None if verdict == "INCONCLUSIVE" else (verdict == "TRUE") == H[k]["prediction"]}
        log(k, out["hypotheses"][k])
    log("inverted samples", out["inverted_samples"], "repaired", out["repaired_samples"])
    json.dump(out, open(os.path.join(HERE, "arph2_score.json"), "w"), indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--src")
    a = ap.parse_args(argv)
    run(a.src) if a.cmd == "run" else score()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
