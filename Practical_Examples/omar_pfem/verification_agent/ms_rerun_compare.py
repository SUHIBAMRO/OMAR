"""Round MS-R (post hoc): the corrected rerun of rounds MS (2D) and MS3 (3D) next to the first run.

The first run is kept in run1_ms_22dec/ (as on the cluster): its scores were computed as pre-registered and stay
the registered result. The rerun (facet-mapping fix and exact-solution start, see transfer/round_MSR.md) is scored
with the SAME code and thresholds (round_ms.score, round_ms3.score -> ms_score.json, ms3_score.json) and reported
here as post hoc, with the sample exclusions of both runs.

    python -m omar_pfem.verification_agent.ms_rerun_compare        (after round_ms.score() and round_ms3.score())
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUN1 = os.path.join(HERE, "run1_ms_22dec")


def exclusions(root):
    """Excluded / requested samples per split over all manifests below root (2D and 3D layouts)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "manifest.json"))):
        m = json.load(open(f))
        c = m.get("class", os.path.basename(os.path.dirname(f)))
        sp = m.get("splits", {})
        out[c] = {k: {"n": v.get("n"), "requested": v.get("n_requested"), "excluded": len(v.get("excluded", []))}
                  for k, v in sp.items()}
    return out


def total(ex):
    req = sum(s["requested"] or 0 for c in ex.values() for s in c.values())
    exc = sum(s["excluded"] for c in ex.values() for s in c.values())
    return {"requested": req, "excluded": exc}


def compare():
    out = {"note": "post hoc: corrected rerun scored with the registered code and thresholds; the first-run "
                   "scores remain the registered result", "rounds": {}}
    for name, runs, sc in (("MS (2D)", "ms_runs", "ms_score.json"), ("MS3 (3D)", "ms3_runs", "ms3_score.json")):
        f1, f2 = os.path.join(RUN1, sc), os.path.join(HERE, sc)
        if not os.path.exists(f2):
            out["rounds"][name] = {"status": f"{sc} of the rerun missing: run the score first"}
            continue
        s1, s2 = json.load(open(f1)), json.load(open(f2))
        H = {}
        for h in s1["hypotheses"]:
            a, b = s1["hypotheses"][h], s2["hypotheses"].get(h, {})
            H[h] = {"first_run": f"{a['verdict']} ({a['count']})", "rerun": f"{b.get('verdict')} ({b.get('count')})",
                    "predicted": a.get("predicted"), "changed": a["verdict"] != b.get("verdict")}
        e1, e2 = exclusions(os.path.join(RUN1, runs)), exclusions(os.path.join(HERE, runs))
        out["rounds"][name] = {"usable": {"first_run": len(s1["usable"]), "rerun": len(s2["usable"])},
                               "hypotheses": H, "exclusions": {"first_run": total(e1), "rerun": total(e2)},
                               "classes_with_exclusions_rerun": {c: v for c, v in e2.items()
                                                                 if any(s["excluded"] for s in v.values())}}
    json.dump(out, open(os.path.join(HERE, "ms_rerun_compare.json"), "w"), indent=1)
    for name, r in out["rounds"].items():
        print("==", name, {k: r[k] for k in ("usable", "exclusions") if k in r} or r)
        for h, v in r.get("hypotheses", {}).items():
            print(f"  {h}: first run {v['first_run']} | rerun {v['rerun']}" + ("  <- changed" if v["changed"] else ""))
    return out


if __name__ == "__main__":
    compare()
