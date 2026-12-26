"""Round QA, consequences (post hoc, 26 Dec 2026): what changes in the stored analyses of the hand-made classes when
the coarse-FEM errors come from the exact evaluation (no_runs/<class>/qoi_fem_coarse_exact.json, classes B-H) instead
of the central differences (qoi_fem_coarse.json). Class A has no stored test.npz here and keeps its old values.

  1. matched FEM level per class and quantity for Transolver-FiLM (H1 loss, seed 0), as in Fig. fem_vs_no;
  2. no_zoo_breakeven with the exact errors, compared row by row with no_zoo_breakeven.json;
  3. the paper's claim that every L2-trained operator has larger stress and local von Mises errors than FEM level 2.

    python -m omar_pfem.verification_agent.qa_consequences   -> qa_consequences.json
"""
import json
import math
import os

import numpy as np

from omar_pfem.verification_agent import no_zoo_breakeven as BE

HERE = BE.HERE


def exact_rows(cls):
    f = os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse_exact.json")
    return json.load(open(f))["rows"] if os.path.exists(f) else None


def fem_errors_exact(cls):
    rows = exact_rows(cls) or json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
    out = {}
    for n in BE.LEVELS:
        out[n] = {}
        for q in BE.QOIS:
            v = [r[q] for r in rows if r["n"] == n and not r.get("failed") and q in r]
            if not v:            # quantity not re-evaluated (reaction: FEM's own, unchanged): take the stored one
                old = json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
                v = [r[q] for r in old if r["n"] == n and not r.get("failed")]
            out[n][q] = float(np.mean(v))
    return out


def matched_levels():
    out = {}
    for cls in BE.CLASSES:
        S = json.load(open(os.path.join(HERE, "no_zoo_runs", "final", cls, "transolver_film_l2h1_seed0.json")))["qoi_summary"]
        old = BE.fem_errors(cls)
        new = fem_errors_exact(cls)
        row = {}
        for q in ("rel_L2", "rel_H1", "stress_L2", "local_vm"):
            e = S[q]["mean"]
            lo = next((n for n in BE.LEVELS if old[n][q] <= e), ">8")
            ln = next((n for n in BE.LEVELS if new[n][q] <= e), ">8")
            row[q] = {"operator": e, "level_old": lo, "level_exact": ln, "fem8_old": old[8][q], "fem8_exact": new[8][q]}
        out[cls] = row
    return out


def breakeven():
    """The stored break-even rows (no_zoo_breakeven.json) redone with the exact FEM errors: same operator error,
    fixed cost and inference time (stored in the file), matched level from the exact errors, FEM time of that level
    from the same timing file (no_zoo_breakeven.fem_times)."""
    stored = json.load(open(os.path.join(HERE, "no_zoo_breakeven.json")))
    T, T1 = BE.fem_times(), BE.fem_times(batch1=True)
    changes, n_rows = [], 0
    for cls, C in stored["classes"].items():
        FE = fem_errors_exact(cls)
        for tag, o in C["operators"].items():
            for q, x in o["qoi"].items():
                if "status" in x:
                    continue
                n_rows += 1
                e = x["op_error"]
                lv = next((n for n in BE.LEVELS if FE[n][q] <= e), None)
                n_use = lv if lv is not None else 8
                t, t1 = T[(cls, n_use)], T1[(cls, n_use)]
                ne = o["fixed_s"] / (t - o["inf_s"]) if t > o["inf_s"] else math.inf
                ne1 = o["fixed_s"] / (t1 - o["inf_s"]) if t1 > o["inf_s"] else math.inf
                y = {"level": lv if lv is not None else ">8", "fem_error": FE[n_use][q], "break_even": ne,
                     "break_even_batch1": ne1}
                if x["level"] != y["level"] or not math.isclose(x["break_even_batch1"], ne1, rel_tol=1e-9) \
                        or not (x["break_even"] == ne or math.isclose(x["break_even"], ne, rel_tol=1e-9)):
                    changes.append({"class": cls, "operator": tag, "qoi": q,
                                    "old": {k: x[k] for k in ("level", "fem_error", "break_even", "break_even_batch1")},
                                    "exact": y})
    return n_rows, changes


def level2_claim():
    arch = ("deeponet", "deeponet_ff", "lno", "transolver", "transolver_film", "transolver_pp", "transolver3", "geotransolver")
    res = []
    for cls in BE.CLASSES:
        new = fem_errors_exact(cls)[2]
        for a in arch:
            for s in (0, 1):
                f = os.path.join(HERE, "no_zoo_runs", "final", cls, f"{a}_l2_seed{s}.json")
                if not os.path.exists(f):
                    continue
                r = json.load(open(f))
                if r.get("diverged"):
                    continue
                S = r["qoi_summary"]
                res.append({"class": cls, "arch": a, "seed": s,
                            "worse_than_level2_exact": S["stress_L2"]["mean"] > new["stress_L2"] and S["local_vm"]["mean"] > new["local_vm"]})
    return {"models": len(res), "worse_all": all(x["worse_than_level2_exact"] for x in res),
            "not_worse": [x for x in res if not x["worse_than_level2_exact"]]}


if __name__ == "__main__":
    ml = matched_levels()
    n_rows, ch = breakeven()
    l2 = level2_claim()
    out = {"note": "post hoc (round QA): exact coarse-FEM errors for classes B-H; class A unchanged",
           "matched_levels_transolver_film_l2h1_seed0": ml, "breakeven_changes": ch, "level2_claim": l2,
           "breakeven_rows_checked": n_rows}
    json.dump(out, open(os.path.join(HERE, "qa_consequences.json"), "w"), indent=1, default=float)
    for cls, r in ml.items():
        print(cls, {q: (v["level_old"], v["level_exact"]) for q, v in r.items()})
    print("break-even rows changed:", len(ch), "of", n_rows)
    for c in ch:
        print(" ", c["class"], c["operator"], c["qoi"], c["old"], "->", c["exact"])
    print("level-2 claim:", l2["models"], "models, all worse:", l2["worse_all"])
