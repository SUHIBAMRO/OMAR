"""Round AR (pre-registered in ar_preregistration.json): admissibility repair (admissible_repair.repair) of the
stored final predictions (seed 0, H1 loss) of DeepONet and Transolver-FiLM on the test sets of the 8 hand-made and
24 round-NG classes. Each test sample is evaluated with no_qoi.StoredRef before and after the repair.

    python -m omar_pfem.verification_agent.round_ar run --src <dir with no_zoo_runs/final/*/*_pred.npz>
    python -m omar_pfem.verification_agent.round_ar score

Resumable: one file per case in ar_runs/<cls>/<arch>.json; an existing file is not recomputed.
"""
import argparse
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ar_runs")
ARCHS = ("deeponet", "transolver_film")
Q = ("rel_L2", "rel_H1", "energy", "stress_L2", "local_vm_all", "reaction")


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def run_case(cls, arch, src, log=print):
    from omar_pfem.verification_agent import admissible_repair as AR
    from omar_pfem.verification_agent.no_qoi import StoredRef
    path = os.path.join(OUT, cls, f"{arch}.json")
    if os.path.exists(path):
        return json.load(open(path))
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = np.load(os.path.join(src, "no_zoo_runs", "final", cls, f"{arch}_l2h1_seed0_pred.npz"))
    rows = []
    for i in range(len(Z["params"])):
        R = StoredRef(cls, "test", i, Z)
        u = P[f"pred_{i}"]
        if u.shape != R.nodes.shape:
            raise RuntimeError(f"{cls} {arch} sample {i}: prediction {u.shape} vs mesh {R.nodes.shape}")
        ur, info = AR.repair(R.nodes, R.elems, u, R.prob)
        before = R.evaluate(u)
        row = {"i": i, "fe_seconds": float(Z["seconds"][i]), **{k: v for k, v in info.items()},
               "before": {q: _f(before[q]) for q in Q}}
        if info["repaired"]:
            after = R.evaluate(ur)
            row["after"] = {q: _f(after[q]) for q in Q}
            row["max_change_rel"] = float(np.abs(ur - u).max() / np.abs(Z[f"u_{i}"]).max())
        else:
            row["after"] = row["before"]
        rows.append(row)
    d = {"class": cls, "arch": arch, "host": os.uname()[1], "rows": rows,
         "n_inverted_samples": sum(r["repaired"] for r in rows),
         "n_success": sum(r["repaired"] and r["success"] for r in rows)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w"), indent=0)
    log(f"AR {cls:22s} {arch:16s} inverted {d['n_inverted_samples']:2d}/{len(rows)}, repaired {d['n_success']}")
    return d


def run(src, log=print):
    pre = json.load(open(os.path.join(HERE, "ar_preregistration.json")))
    log(f"preregistration frozen {pre['frozen_utc']}")
    files = sorted(glob.glob(os.path.join(src, "no_zoo_runs", "final", "*", "*_l2h1_seed0_pred.npz")))
    cases = sorted({(f.split(os.sep)[-2], os.path.basename(f).split("_l2h1")[0]) for f in files})
    if len(cases) != 64:
        raise SystemExit(f"STOP: {len(cases)} cases with predictions, expected 64")
    t = time.time()
    for cls, arch in cases:
        run_case(cls, arch, src, log)
    log(f"done in {time.time() - t:.0f} s")


def score(log=print):
    pre = json.load(open(os.path.join(HERE, "ar_preregistration.json")))
    H = pre["hypotheses_and_predictions"]
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*", "*.json")))]
    cases = [d for d in D if d["n_inverted_samples"] > 0]
    mean = lambda v: float(np.mean(v)) if len(v) else None
    out = {"preregistration_frozen": pre["frozen_utc"], "n_cases_total": len(D), "n_cases": len(cases),
           "per_case": {}, "hypotheses": {}}
    res = {k: [] for k in H}
    for d in cases:
        rep = [r for r in d["rows"] if r["repaired"]]
        never = [r for r in d["rows"] if not r["repaired"]]
        ok = [r for r in rep if r["success"]]
        key = f"{d['class']} {d['arch']}"
        c = {"inverted": len(rep), "of": len(d["rows"]), "success": len(ok)}
        c["L2_before"] = mean([r["before"]["rel_L2"] for r in d["rows"]])
        c["L2_after"] = mean([r["after"]["rel_L2"] for r in d["rows"]])
        res["AR1_success"].append(len(ok) == len(rep))
        res["AR2_displacement_kept"].append(c["L2_after"] <= 1.01 * c["L2_before"])
        sb = [r["before"]["stress_L2"] for r in rep if r["before"]["stress_L2"] is not None]
        sa = [r["after"]["stress_L2"] for r in rep if r["after"]["stress_L2"] is not None]
        c["stress_before"], c["stress_after"] = mean(sb), mean(sa)
        res["AR3_stress"].append(c["stress_after"] is not None and c["stress_before"] is not None
                                 and len(sa) == len(rep) and c["stress_after"] < c["stress_before"])
        if len(never) >= 5:
            en = [r["before"]["energy"] for r in never if r["before"]["energy"] is not None]
            ea = [r["after"]["energy"] for r in rep]
            c["energy_never_median"] = float(np.median(en))
            c["energy_repaired_median"] = None if any(x is None for x in ea) else float(np.median(ea))
            res["AR4_energy"].append(c["energy_repaired_median"] is not None
                                     and c["energy_repaired_median"] <= 2 * c["energy_never_median"])
        tr = [r["seconds"] for r in rep]
        fe = [r["fe_seconds"] for r in rep]
        c["repair_s_median"], c["fe_s_median"] = float(np.median(tr)), float(np.median(fe))
        res["AR5_cost"].append(c["repair_s_median"] <= 0.1 * c["fe_s_median"])
        lb = [r["before"]["local_vm_all"] for r in rep if r["before"]["local_vm_all"] is not None]
        la = [r["after"]["local_vm_all"] for r in rep if r["after"]["local_vm_all"] is not None]
        c["local_vm_before"], c["local_vm_after"] = mean(lb), mean(la)
        res["AR6_local_peak"].append(len(la) == len(rep) and lb != [] and c["local_vm_after"] <= c["local_vm_before"])
        fin = [r for r in rep if r["before"]["reaction"] is not None and r["after"]["reaction"] is not None]
        if fin:
            c["reaction_before"] = mean([r["before"]["reaction"] for r in fin])
            c["reaction_after"] = mean([r["after"]["reaction"] for r in fin])
            res["AR7_reaction"].append(c["reaction_after"] <= 1.1 * c["reaction_before"])
        c["patch_elements_median"] = float(np.median([r["patch_elements"] for r in rep]))
        c["patch_fraction_max"] = float(max(r["patch_elements"] / r["n_elements"] for r in rep))
        out["per_case"][key] = c
    thr = {"AR1_success": 0.9, "AR2_displacement_kept": 0.9, "AR3_stress": 2 / 3, "AR4_energy": 2 / 3,
           "AR5_cost": 0.9, "AR6_local_peak": 2 / 3, "AR7_reaction": 2 / 3}
    for k, v in res.items():
        n, s = len(v), int(sum(v))
        mn = 10 if k == "AR4_energy" else pre["min_cases"]
        verdict = "INCONCLUSIVE" if n < mn else ("TRUE" if s >= thr[k] * n else "FALSE")
        out["hypotheses"][k] = {"count": f"{s}/{n}", "threshold": thr[k], "verdict": verdict,
                                "prediction": H[k]["prediction"],
                                "prediction_confirmed": None if verdict == "INCONCLUSIVE" else (verdict == "TRUE") == H[k]["prediction"]}
        log(k, out["hypotheses"][k])
    json.dump(out, open(os.path.join(HERE, "ar_score.json"), "w"), indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--src")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.src)
    else:
        score()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
