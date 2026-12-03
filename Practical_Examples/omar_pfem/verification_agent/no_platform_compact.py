"""Compact summary of the neural-operator / GPU FEM result files, printed on the cluster so that only a few
lines need to be copied back (the result files stay on the cluster; their md5 is printed). The format is the
one read by no_platform_score.parse.

    python -m omar_pfem.verification_agent.no_platform_compact
"""
import glob
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    for f in sorted(glob.glob(os.path.join(HERE, "cluster_jobs", "no_*_result.json"))):
        md5 = hashlib.md5(open(f, "rb").read()).hexdigest()
        r = json.load(open(f))
        print("===", r["class"], md5, r.get("gpu"))
        for u in r["runs"]:
            q = {k: float(f"{np.mean(v):.4g}") for k, v in u.items()
                 if isinstance(v, list) and k not in ("rel_L2", "history")}
            print("RUN", u["arch"], u["seed"], u["n_param"], f"{u['train_seconds']:.1f}", f"{u['mean_rel_L2']:.5g}",
                  f"{u['median_rel_L2']:.5g}", f"{u['inference_model_seconds_mean']:.4g}",
                  f"{u['inference_total_seconds_mean']:.4g}", q)
        rows = r["fem_gpu"]
        for im in sorted({x["impl"] for x in rows}):
            for n in sorted({x["n"] for x in rows if x["impl"] == im}):
                sel = [x for x in rows if x["impl"] == im and x["n"] == n]
                ok = [x for x in sel if "rel_L2" in x]
                tail = (f"{np.mean([x['rel_L2'] for x in ok]):.5g} {np.mean([x['seconds'] for x in ok]):.4g}"
                        if ok else "- -")
                print("FEM", im, n, len(ok), len(sel), tail)
        fails = sorted({x["failed"][:60] for x in rows if "failed" in x})
        for m in fails[:3]:
            print("FAIL", m)


if __name__ == "__main__":
    main()
