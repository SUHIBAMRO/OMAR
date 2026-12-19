"""Break-even of the best current neural operators against the optimised FEM solver, matched per quantity of
interest, with complete costs (exploratory, not pre-registered; 19 Dec 2026).

Professor Rabczuk's reply of 5 Dec: "all comparisons must account for complete computational costs, including
reference-data generation, training, inference and break-even points, against genuinely optimized GPU FEM at
matched QoI accuracy". The break-even of round F (fem_fast_score.json, F6) used the operators of 3-5 Dec and
matched the displacement L2 error only. This script repeats it for the operators of rounds Z and Z2 and for
every quantity of interest separately.

For each class, operator and quantity q:
  e_op   = seed-averaged mean error of q over the test samples (qoi_rows of the two finals). If q is not
           finite in some test case (inverted elements), the operator is marked as failing q there;
  level  = the coarsest FEM level (2, 3, 4, 6, 8) whose mean error of q (qoi_fem_coarse.json, the same
           reference and evaluation points) is at most e_op; '>8' if none is;
  t_fem  = the fastest per-sample time of the optimised solver at that level (fem_fast v2, job 3713757: CPU,
           GPU single, GPU batches of 5 and 25);
  fixed  = generation of the training set (CPU seconds of its reference solves, train.npz) + training
           (seed-averaged, train_seconds of the finals);
  t_inf  = operator inference per sample (batch 1);
  N*     = fixed / (t_fem - t_inf), the number of queries after which the operator pays off.
Two variants: N* against the fastest FEM including batches of 5 and 25 (the operator at batch 1, which favours
FEM), and N*_1 with both solving one query at a time.
Caveats: data generation was timed with the CPU reference solver, training on the GPUs of the round-Z jobs,
FEM on the GPU of job 3713757 (different nodes). Generating the data with the optimised solver would lower
'fixed' and hence N*.

    python -m omar_pfem.verification_agent.no_zoo_breakeven
"""
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
           "G_nh_stepped_plate", "H_nh_beam_hole")
QOIS = ("rel_L2", "rel_H1", "energy", "reaction", "stress_L2", "local_u", "local_vm")
LEVELS = (2, 3, 4, 6, 8)
FEM_COMPACT = os.path.join(HERE, "cluster_jobs", "fem_fast_v2_job3713757_compact.txt")


def fem_times(batch1=False):
    """Fastest per-sample time per (class, level); batch1: single-sample solves only (CPU or GPU)."""
    t = {}
    for line in open(FEM_COMPACT):
        p = line.split()
        if len(p) >= 6 and p[0] == "B" and p[2].startswith("fast_p2") and (not batch1 or p[4] == "1"):
            k = (p[1], int(p[3]))
            t[k] = min(t.get(k, math.inf), float(p[5]))
    return t


def fem_errors(cls):
    rows = json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
    return {n: {q: float(np.mean([r[q] for r in rows if r["n"] == n and not r.get("failed")])) for q in QOIS}
            for n in LEVELS}


def operator(cls, tag):
    """tag e.g. 'transolver_film_l2h1'; None if a seed is missing or diverged."""
    R = []
    for s in (0, 1):
        f = os.path.join(HERE, "no_zoo_runs", "final", cls, f"{tag}_seed{s}.json")
        if not os.path.exists(f):
            return None
        r = json.load(open(f))
        if r.get("diverged") or "qoi_rows" not in r:
            return None
        R.append(r)
    out = {"train_s": float(np.mean([r["train_seconds"] for r in R])),
           "inf_s": float(np.mean([r["inference_seconds_mean"] for r in R])), "err": {}, "nonfinite": {}}
    for q in QOIS:
        v = np.array([[x.get(q, np.nan) for x in r["qoi_rows"]] for r in R], float)
        out["nonfinite"][q] = float(np.mean(~np.isfinite(v)))
        out["err"][q] = float(np.mean(v)) if np.all(np.isfinite(v)) else None
    return out


def best_l2_tag(cls):
    best, tag = math.inf, None
    for f in glob.glob(os.path.join(HERE, "no_zoo_runs", "final", cls, "*_l2_seed0.json")):
        t = os.path.basename(f)[:-len("_seed0.json")]
        o = operator(cls, t)
        if o and o["err"]["rel_L2"] is not None and o["err"]["rel_L2"] < best:
            best, tag = o["err"]["rel_L2"], t
    return tag


def analyse():
    T, T1 = fem_times(), fem_times(batch1=True)
    out = {"note": "exploratory, not pre-registered; see the module docstring for definitions and caveats",
           "classes": {}}
    for cls in CLASSES:
        z = np.load(os.path.join(HERE, "no_runs", cls, "train.npz"))
        gen = float(np.sum(z["seconds"]))
        FE = fem_errors(cls)
        C = {"generation_s": gen, "n_train": int(len(z["params"])), "operators": {}}
        for tag in dict.fromkeys([best_l2_tag(cls), "transolver_film_l2h1", "deeponet_l2h1"]):
            o = operator(cls, tag) if tag else None
            if o is None:
                continue
            fixed = gen + o["train_s"]
            rows = {}
            for q in QOIS:
                e = o["err"][q]
                if e is None:
                    rows[q] = {"status": "operator not finite", "nonfinite_share": o["nonfinite"][q]}
                    continue
                lv = next((n for n in LEVELS if FE[n][q] <= e), None)
                n_use = lv if lv is not None else 8
                t = T[(cls, n_use)]
                ne = fixed / (t - o["inf_s"]) if t > o["inf_s"] else math.inf
                t1 = T1[(cls, n_use)]
                ne1 = fixed / (t1 - o["inf_s"]) if t1 > o["inf_s"] else math.inf
                rows[q] = {"op_error": e, "level": lv if lv is not None else ">8", "fem_error": FE[n_use][q],
                           "t_fem": t, "break_even": ne, "t_fem_batch1": t1, "break_even_batch1": ne1,
                           "upper_bound": lv is None,
                           "fem_level2_more_accurate": FE[2][q] <= e}
            C["operators"][tag] = {"train_s": o["train_s"], "inf_s": o["inf_s"], "fixed_s": fixed, "qoi": rows}
        out["classes"][cls] = C
    json.dump(out, open(os.path.join(HERE, "no_zoo_breakeven.json"), "w"), indent=1, default=float)
    return out


def table(out, tag):
    lines = []
    for cls, C in out["classes"].items():
        o = C["operators"].get(tag) or next((v for k, v in C["operators"].items() if k.startswith(tag)), None)
        if not o:
            continue
        cells = []
        for q in QOIS:
            r = o["qoi"][q]
            if r.get("status"):
                cells.append(f"fails ({100 * r['nonfinite_share']:.0f}%)")
            else:
                be = r["break_even"]
                s = "never" if not math.isfinite(be) else f"{'<' if r['upper_bound'] else ''}{be:,.0f}"
                cells.append(f"L{r['level']}: {s}")
        lines.append((cls, cells))
    return lines


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    o = analyse()
    for tag in ("transolver_film_l2h1", "deeponet_l2h1"):
        print("==", tag, "| matched FEM level: break-even queries |", " ".join(QOIS))
        for cls, cells in table(o, tag):
            print(f"{cls:18s}", " | ".join(cells))
    print("== best L2-trained operator per class")
    for cls, C in o["classes"].items():
        tag = next(iter(C["operators"]))
        r = C["operators"][tag]["qoi"]
        print(f"{cls:18s} {tag:26s}", " | ".join(
            (f"fails" if v.get("status") else f"L{v['level']}: {v['break_even']:,.0f}") for v in r.values()))
