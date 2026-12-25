"""Round AR2 (pre-registered in ar2_preregistration.json): repair version 2 (admissible_repair2: regularised-
determinant untangling + projected Newton, no patch-size limit) on
  ph2   the 120 PH2 runs (as round AR-PH2, which uses version 1), and
  ar    the 64 class-operator cases of round AR (stored final predictions), where version 1 is run again on the same
        samples and the two repaired fields are compared.
Every test sample is evaluated with no_qoi.StoredRef before and after.

    python -m omar_pfem.verification_agent.round_ar2 run --ph2src <dir with ph2_runs> --arsrc <dir with no_zoo_runs/final>
    python -m omar_pfem.verification_agent.round_ar2 score
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ar2_runs")
Q = ("rel_L2", "rel_H1", "energy", "stress_L2", "local_vm_all", "reaction")


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def run_file(kind, cls, name, npz, compare_v1=False, log=print):
    from omar_pfem.verification_agent import admissible_repair as A1
    from omar_pfem.verification_agent import admissible_repair2 as A2
    from omar_pfem.verification_agent.no_qoi import StoredRef
    path = os.path.join(OUT, kind, cls, f"{name}.json")
    if os.path.exists(path):
        return json.load(open(path))
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = np.load(npz)
    rows = []
    for i in range(len(Z["params"])):
        R = StoredRef(cls, "test", i, Z)
        u = P[f"pred_{i}"]
        if u.shape != R.nodes.shape:
            raise RuntimeError(f"{cls} {name} sample {i}: prediction {u.shape} vs mesh {R.nodes.shape}")
        ur, info = A2.repair(R.nodes, R.elems, u, R.prob)
        before = R.evaluate(u)
        row = {"i": i, "fe_seconds": float(Z["seconds"][i]), **{k: (float(v) if isinstance(v, np.floating) else v) for k, v in info.items()},
               "before": {q: _f(before[q]) for q in Q}}
        row["after"] = {q: _f(v) for q, v in R.evaluate(ur).items() if q in Q} if info["repaired"] else row["before"]
        if info["repaired"]:
            row["max_change_rel"] = float(np.abs(ur - u).max() / np.abs(Z[f"u_{i}"]).max())
        if compare_v1 and info["repaired"]:
            u1, i1 = A1.repair(R.nodes, R.elems, u, R.prob)
            row["v1_success"] = i1["success"]
            if i1["success"]:
                row["diff_to_v1"] = float(np.abs(u1 - ur).max() / np.abs(u).max())
        rows.append(row)
    d = {"kind": kind, "class": cls, "run": name, "rows": rows, "n_inverted_samples": sum(r["repaired"] for r in rows),
         "n_success": sum(r["repaired"] and r["success"] for r in rows)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w"), indent=0)
    log(f"AR2 {kind:3s} {cls:20s} {name:34s} inverted {d['n_inverted_samples']:3d}/{len(rows)}, repaired {d['n_success']}")
    return d


def run(ph2src, arsrc, log=print):
    pre = json.load(open(os.path.join(HERE, "ar2_preregistration.json")))
    log(f"preregistration frozen {pre['frozen_utc']}")
    fa = sorted(glob.glob(os.path.join(arsrc, "no_zoo_runs", "final", "*", "*_l2h1_seed0_pred.npz")))
    fp = sorted(glob.glob(os.path.join(ph2src, "ph2_runs", "*", "*_pred.npz")))
    if len(fa) != 64 or len(fp) != 120:
        raise SystemExit(f"STOP: {len(fa)} AR and {len(fp)} PH2 prediction files, expected 64 and 120")
    for f in fa:
        run_file("ar", f.split(os.sep)[-2], os.path.basename(f).split("_l2h1")[0], f, compare_v1=True, log=log)
    for f in fp:
        run_file("ph2", f.split(os.sep)[-2], os.path.basename(f)[:-len("_pred.npz")], f, log=log)


def score(log=print):
    pre = json.load(open(os.path.join(HERE, "ar2_preregistration.json")))
    H = pre["hypotheses_and_predictions"]
    P2 = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "ph2", "*", "*.json")))]
    AR = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "ar", "*", "*.json")))]
    V1 = {(d["class"], d["run"]): d for d in (json.load(open(f)) for f in glob.glob(os.path.join(HERE, "arph2_runs", "*", "*.json")))}
    mean = lambda v: float(np.mean(v)) if len(v) else None
    cases = [d for d in P2 if d["n_inverted_samples"] > 0]
    res = {}
    res["B1_success"] = [d["n_success"] == d["n_inverted_samples"] for d in cases]
    res["B2_displacement_kept"] = [mean([r["after"]["rel_L2"] for r in d["rows"]]) <= 1.01 * mean([r["before"]["rel_L2"] for r in d["rows"]]) for d in cases]
    def sfall(d):
        rep = [r for r in d["rows"] if r["repaired"] and r["success"]]
        a = [r["after"]["stress_L2"] for r in rep]; b = [r["before"]["stress_L2"] for r in rep]
        return bool(rep) and None not in a and None not in b and mean(a) < mean(b)
    res["B3_stress"] = [sfall(d) for d in cases]
    same = [r.get("diff_to_v1", 1) <= 1e-8 for d in AR for r in d["rows"] if r.get("v1_success")]
    res["B4_same_as_v1"] = [all(same)] if same else []
    both = [(d["n_success"], V1[(d["class"], d["run"])]["n_success"]) for d in P2 if (d["class"], d["run"]) in V1]
    res["B5_more_than_v1"] = [sum(a for a, _ in both) > sum(b for _, b in both)] if len(both) == len(P2) else []
    res["B6_cost"] = [np.median([r["seconds"] for r in d["rows"] if r["repaired"]]) <= 0.1 * np.median([r["fe_seconds"] for r in d["rows"] if r["repaired"]]) for d in cases]
    thr = {"B1_success": 0.95, "B2_displacement_kept": 0.9, "B3_stress": 2 / 3, "B4_same_as_v1": 1, "B5_more_than_v1": 1, "B6_cost": 0.9}
    out = {"preregistration_frozen": pre["frozen_utc"], "ph2_runs": len(P2), "ph2_cases": len(cases),
           "ph2_inverted_samples": sum(d["n_inverted_samples"] for d in P2), "ph2_repaired_v2": sum(d["n_success"] for d in P2),
           "ph2_repaired_v1": sum(b for _, b in both) if len(both) == len(P2) else None,
           "ar_inverted_samples": sum(d["n_inverted_samples"] for d in AR), "ar_repaired_v2": sum(d["n_success"] for d in AR),
           "ar_compared_with_v1": len(same), "ar_max_diff_to_v1": max([r.get("diff_to_v1", 0) for d in AR for r in d["rows"] if r.get("v1_success")] or [None]),
           "hypotheses": {}}
    for k, v in res.items():
        n, s = len(v), int(sum(v))
        mn = 1 if k in ("B4_same_as_v1", "B5_more_than_v1") else pre["min_cases"]
        verdict = "INCONCLUSIVE" if n < mn else ("TRUE" if s >= thr[k] * n else "FALSE")
        out["hypotheses"][k] = {"count": f"{s}/{n}", "threshold": thr[k], "verdict": verdict, "prediction": H[k]["prediction"],
                                "prediction_confirmed": None if verdict == "INCONCLUSIVE" else (verdict == "TRUE") == H[k]["prediction"]}
        log(k, out["hypotheses"][k])
    log({k: v for k, v in out.items() if k != "hypotheses"})
    json.dump(out, open(os.path.join(HERE, "ar2_score.json"), "w"), indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--ph2src")
    ap.add_argument("--arsrc")
    a = ap.parse_args(argv)
    run(a.ph2src, a.arsrc) if a.cmd == "run" else score()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
