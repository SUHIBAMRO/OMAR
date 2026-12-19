"""Scoring of round W (warp_preregistration.json) from the compact file of warp_fem.

    python -m omar_pfem.verification_agent.warp_score <compact.txt>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
           "G_nh_stepped_plate", "H_nh_beam_hole")


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def parse(path):
    rows = {}
    for line in open(path):
        t = line.split()
        if not t or t[0] != "W":
            continue
        cls, n = t[1], int(t[2])
        if t[3] == "skipped":
            rows[(cls, n)] = {"skipped": True}
            continue
        rows[(cls, n)] = {"n_dof": int(t[3]), "warp": num(t[4]), "cudss": num(t[5]), "diff": num(t[6]),
                          "asm_warp": num(t[7]), "asm_ff": num(t[8]), "timed": int(t[11]),
                          "failures": "" if t[12] == "-" else t[12]}
    return rows


def count_wins(rows, n, a, b):
    have = [(c, rows[(c, n)]) for c in CLASSES if (c, n) in rows and rows[(c, n)].get(a) is not None
            and rows[(c, n)].get(b) is not None]
    wins = sum(r[a] < r[b] for _, r in have)
    return wins, len(have)


def verdict(wins, have, need=5):
    if have < 6:
        return "INCONCLUSIVE"
    return "TRUE" if wins >= need else "FALSE"


def score(path):
    rows = parse(path)
    out = {"source": os.path.basename(path), "hypotheses": {}}
    live = [r for r in rows.values() if not r.get("skipped")]
    diffs = [r["diff"] for r in live if r.get("diff") is not None]
    timed = sum(r["timed"] for r in live)
    failed = sum(len([f for f in r["failures"].split("|") if f]) for r in live)
    conv = timed / max(timed + failed, 1)
    classes_with_data = len({c for (c, n), r in rows.items() if not r.get("skipped") and r.get("diff") is not None})
    w1 = "INCONCLUSIVE" if classes_with_data < 6 else ("TRUE" if diffs and max(diffs) <= 1e-5 and conv >= 0.9 else "FALSE")
    out["hypotheses"]["W1"] = {"verdict": w1, "max_rel_diff": max(diffs) if diffs else None,
                               "converged_fraction": conv, "classes_with_data": classes_with_data}
    for h, n, a, b in (("W2", 8, "warp", "cudss"), ("W3", 32, "warp", "cudss"), ("W4", 32, "asm_warp", "asm_ff")):
        w, k = count_wins(rows, n, a, b)
        out["hypotheses"][h] = {"verdict": verdict(w, k), "wins": w, "classes": k}
    pre = json.load(open(os.path.join(HERE, "warp_preregistration.json")))["hypotheses"]
    for h, v in out["hypotheses"].items():
        p = pre[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    out["exploratory_ratio_table"] = {f"{c} n={n}": {"warp_over_cudss": (r["warp"] / r["cudss"]) if r.get("warp") and r.get("cudss") else None,
                                                     "asm_warp_over_ff": (r["asm_warp"] / r["asm_ff"]) if r.get("asm_warp") and r.get("asm_ff") else None,
                                                     "n_dof": r.get("n_dof")}
                                      for (c, n), r in sorted(rows.items()) if not r.get("skipped")}
    json.dump(out, open(os.path.join(HERE, "warp_score.json"), "w"), indent=1)
    for h, v in out["hypotheses"].items():
        print(h, v)
    return out


if __name__ == "__main__":
    score(sys.argv[1])
