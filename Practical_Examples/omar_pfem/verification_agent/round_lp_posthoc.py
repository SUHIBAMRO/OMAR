"""Round LP, POST HOC description (27 Dec 2026, after lp_score.json; not pre-registered): where and when the excluded
classes lose stability on the load path.

lp_score.json counts a class 'limited on both meshes' when at least one point loses stability at both levels n and 2n
of the first candidate. This script adds, from the same records (lp_runs/<class>.json):
  - for the other limited classes, at which level the loss occurs (n only, 2n only, or n and 2n at different points);
  - whether the class has a singular corner (record field 'singular');
  - the last stable load fraction (lam_ok) at n and at 2n where both lose stability at the same point; a converged
    structural limit or bifurcation load would give the same fraction at both levels.
The unstable mode itself (eigenvector) is not stored, so its location is not known from these records.

    python -m omar_pfem.verification_agent.round_lp_posthoc       -> lp_posthoc.json
"""
import collections
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BAD = ("unstable", "collapse")


def main():
    kinds, sing = collections.Counter(), collections.Counter()
    pair, two_only_lam, n_only_lam = [], [], []
    status_n = collections.Counter()
    for f in sorted(glob.glob(os.path.join(HERE, "lp_runs", "*.json"))):
        r = json.load(open(f))
        if r["outcome"] != "limited":
            continue
        has_both = has_n = has_2n = False
        for row in r["rows"]:
            n = row["level"]
            a, b = row.get(f"L{n}", {}), row.get(f"L{2 * n}", {})
            ba, bb = a.get("status") in BAD, b.get("status") in BAD
            if ba and bb:
                has_both = True
                if a.get("lam_ok") is not None and b.get("lam_ok") is not None:
                    pair.append((a["lam_ok"], b["lam_ok"]))
            elif ba:
                has_n = True
                n_only_lam.append(a.get("lam_ok"))
            elif bb:
                has_2n = True
                two_only_lam.append(b.get("lam_ok"))
            for s in (a.get("status"), b.get("status")):
                status_n[s] += 1
        k = "both" if has_both else ("2n only" if has_2n and not has_n else ("n only" if has_n and not has_2n else "n and 2n at different points"))
        kinds[k] += 1
        sing[(k, bool(r.get("singular")))] += 1
    p = np.array(pair, float)
    lo = p[:, 0] > 0
    t = np.array([x for x in two_only_lam if x is not None], float)
    out = {"posthoc": True, "limited_classes": int(sum(kinds.values())), "by_level": dict(kinds),
           "by_level_and_singular_corner": {f"{k}|singular={s}": v for (k, s), v in sing.items()},
           "point_status_counts": {str(k): v for k, v in status_n.items()},
           "both_levels_same_point": {"points": len(p), "lam_ok_n_median": float(np.median(p[:, 0])),
                                      "lam_ok_2n_median": float(np.median(p[:, 1])),
                                      "ratio_2n_over_n_median": float(np.median(p[lo, 1] / p[lo, 0])),
                                      "points_with_lam_ok_n_zero": int((~lo).sum()),
                                      "share_2n_lower": float(np.mean(p[:, 1] < p[:, 0])),
                                      "share_equal": float(np.mean(p[:, 1] == p[:, 0]))},
           "2n_only_points": {"points": len(t), "lam_ok_2n_median": float(np.median(t)),
                              "lam_ok_2n_quartiles": [float(x) for x in np.percentile(t, [25, 75])]},
           "n_only_points": len([x for x in n_only_lam if x is not None])}
    json.dump(out, open(os.path.join(HERE, "lp_posthoc.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
