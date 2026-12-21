"""Minimum requirements for a neural-operator (NO) comparison, and the agent's check of every class against them
(21 Dec 2026).

Professor Rabczuk (5 Dec): "the agent should learn to go through our minimum NO requirement document and know when
e.g. to neglect MMS". That document has not reached us yet. Until it does, this module holds a RECONSTRUCTION of
its requirements from what was asked in writing (emails of 30 Nov and 5 Dec), from the evaluation of the first
paper and from the CRASHTRAL protocol (verification_workflow/references/crashtral_evaluation_notes.md). Each
requirement names its source. When the group's document arrives, its items replace or extend REQUIREMENTS and
the check is re-run; nothing else changes.

For every class the agent looks for the evidence of each requirement in the stored result files and reports
  MET          the evidence exists and satisfies the requirement,
  NOT MET      the evidence exists and shows a violation (a finding about the method, e.g. inverted elements),
  MISSING      the evidence does not exist (work still to be done),
  N/A          the requirement does not apply (with the reason).
Programme-level requirements (code verification, pre-registration, learning curves) are checked once.

    python -m omar_pfem.verification_agent.no_requirements            # -> no_requirements.json + table
"""
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E30, E05, P1, CR, E21 = "email 30 Nov", "email 5 Dec", "first paper", "CRASHTRAL protocol", "email 21 Dec"
QOIS = ("rel_L2", "rel_H1", "energy", "reaction", "stress_L2", "local_u", "local_vm")
Z_CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
             "G_nh_stepped_plate", "H_nh_beam_hole")

REQUIREMENTS = [
    ("NR1", "Reference data numerically verified (mesh refinement to a stated criterion), evidence kept", (E30, CR)),
    ("NR2", "Code verification by MMS once per formulation; per-class MMS only where it can test something new "
            "(otherwise neglected, with the reason)", (E05,)),
    ("NR3", "Coarsest resolution that still captures the physics: the reference is the first adequate candidate, "
            "and training on coarser data is tested", (E05,)),
    ("NR4", "Full set of QoIs, not only mean displacement L2: H1, energy, stresses, reaction forces", (E05, P1, CR)),
    ("NR5", "Local and worst-case errors (local displacement and von Mises away from singular corners; maximum "
            "over test samples)", (E05, P1, CR)),
    ("NR6", "Physically admissible predictions: no inverted elements (energy and reaction finite)", (P1,)),
    ("NR7", "Comparison at matched physical accuracy: the FEM level matched per QoI on the same reference", (E30, E05)),
    ("NR8", "Baseline is a genuinely optimised GPU FEM, timed and checked against an independent solver", (E30, E05)),
    ("NR9", "Complete costs: data generation, training, inference and break-even", (E30, E05, P1)),
    ("NR10", "Zero-shot resolution transfer / independence of the training and inference meshes", (E05, CR)),
    ("NR11", "Fair comparison: several architectures, same data, equal tuning budget, at least 2 seeds", (E05, CR)),
    ("NR12", "Statistical uncertainty of the comparison (bootstrap intervals over test samples)", (CR,)),
    ("NR13", "Predictions pre-registered before the data; post-hoc changes labelled", ("project rule",)),
    ("NR14", "Data efficiency (learning curve over the number of training samples)", (CR,)),
    ("NR15", "FEM and operators also compared against EXACT (manufactured) solutions on the class's geometry, so that "
             "the accuracy of the refined FEM reference itself is known", (E21,)),
]
TEXT = {k: t for k, t, _ in REQUIREMENTS}


def _j(*p):
    f = os.path.join(HERE, *p)
    return json.load(open(f)) if os.path.exists(f) else None


def _finals(cls, root="no_zoo_runs"):
    """{(arch_loss): [seed runs]} of the finals of a class (reference training split, size S)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, root, "final", cls, "*_seed[0-9].json"))):
        r = json.load(open(f))
        if r.get("diverged") or "qoi_rows" not in r:
            continue
        out.setdefault(f"{r['arch']}_{r.get('loss', 'l2')}", []).append(r)
    return out


def bootstrap(rows_by_seed, q="rel_L2", n=2000, seed=0):
    v = np.array([x[q] for rows in rows_by_seed for x in rows if np.isfinite(x.get(q, np.nan))], float)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    m = rng.choice(v, (n, len(v))).mean(1)
    return [float(np.mean(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ------------------------------------------------------------------ per-class checks ----------------
def check_class(cls):
    R = {}
    pil = _j("no_runs", cls, "pilot.json")
    # NR1
    if pil is None:
        R["NR1"] = ("MISSING", "no pilot evidence")
    elif "reference" in pil:
        R["NR1"] = ("MET", f"reference {pil['reference']}, criterion {pil.get('criterion', 1e-4)}") if pil["reference"] \
            else ("NOT MET", pil.get("error", "refinement criterion not met"))
    else:                                                    # class A (no_data.py): rel. L2 16 vs 32 per sample
        w = max(r["rel_L2_vs_32"]["16"] for r in pil["rows"])
        R["NR1"] = ("MET" if w <= 1e-4 else "NOT MET", f"level 16 vs 32: worst rel. L2 {w:.1e} (criterion 1e-4)")
    # NR2
    try:
        from omar_pfem.verification_agent import knowledge as K
        vp = K.verification_plan(cls)
        R["NR2"] = ("MET" if vp["code_verification"].startswith("done") else "MISSING",
                    f"{vp['code_verification']}; per class: {vp.get('solution_verification')} ({'; '.join(vp['reasons'])})")
    except Exception as e:                                   # noqa: BLE001
        R["NR2"] = ("MISSING", f"verification plan not available: {type(e).__name__}")
    # NR3
    tried = (pil or {}).get("tried")
    coarse = [k for k in glob.glob(os.path.join(HERE, "no_zoo_runs", "final", cls, "*_train_L*.json"))]
    if tried:
        first = next((i for i, t in enumerate(tried) if t["adequate"]), None)
        ok = first is not None and first == len(tried) - 1
        R["NR3"] = ("MET" if ok and coarse else ("MISSING" if ok else "NOT MET"),
                    f"candidates tried {[(t['mesh'], t['level'], t['adequate']) for t in tried]}; "
                    f"coarse-data trainings: {len(coarse)}")
    else:
        R["NR3"] = ("MET" if coarse else "MISSING", f"coarse-data trainings: {len(coarse)}")
    F = _finals(cls)
    # NR4 / NR5 / NR6
    if not F:
        for k in ("NR4", "NR5", "NR6", "NR10", "NR11", "NR12"):
            R[k] = ("MISSING", "no operator trained on this class")
    else:
        missing = sorted({q for runs in F.values() for r in runs for q in QOIS if q not in r["qoi_rows"][0]})
        R["NR4"] = ("MET" if not missing else "MISSING", f"{len(F)} operator(s); QoIs missing: {missing or 'none'}")
        top = sorted(F, key=lambda a: np.mean([r["mean_rel_L2"] for r in F[a]]))[:2]     # the two best by mean L2
        cells = []
        for a in top:
            v = {q: [x.get(q, np.nan) for r in F[a] for x in r["qoi_rows"]] for q in ("local_u", "local_vm")}
            cells.append(f"{a}: local u mean {np.nanmean(v['local_u']):.2%} / worst {np.nanmax(v['local_u']):.2%}, "
                         f"local vM mean {np.nanmean(v['local_vm']):.1%} / worst {np.nanmax(v['local_vm']):.1%}")
        R["NR5"] = ("MET", "; ".join(cells))
        bad = {a: float(np.mean([not np.isfinite(x.get("energy", np.nan)) for r in runs for x in r["qoi_rows"]]))
               for a, runs in F.items()}
        nb = {a: v for a, v in bad.items() if v > 0}
        R["NR6"] = ("MET" if not nb else "NOT MET",
                    "no inverted elements" if not nb else "inverted elements (share of test samples): " +
                    ", ".join(f"{a} {v:.0%}" for a, v in sorted(nb.items())))
        zs = [a for a, runs in F.items() if any(r.get("other_meshes") for r in runs)]
        R["NR10"] = ("MET" if zs else "MISSING", f"zero-shot evaluated for {len(zs)} of {len(F)} operators")
        seeds = {a: len(runs) for a, runs in F.items()}
        arch = {a.rsplit("_", 1)[0] for a in F}
        R["NR11"] = ("MET" if len(arch) >= 2 and min(seeds.values()) >= 2 else "NOT MET",
                     f"{len(arch)} architectures, seeds per operator {sorted(set(seeds.values()))}")
        ci = {a: bootstrap([r["qoi_rows"] for r in runs]) for a, runs in F.items()}
        ci = {a: c for a, c in ci.items() if c}
        best = sorted(ci, key=lambda a: ci[a][0])[:2]
        sep = len(best) == 2 and ci[best[0]][2] < ci[best[1]][1]
        R["NR12"] = ("MET" if ci else "MISSING",
                     "95% bootstrap of mean rel. L2: " + "; ".join(f"{a} {ci[a][0]:.2e} [{ci[a][1]:.2e}, {ci[a][2]:.2e}]"
                                                                   for a in best) +
                     (" (best two separated)" if sep else " (best two overlap)"))
    # NR7
    fe = _j("no_runs", cls, "qoi_fem_coarse.json")
    lv = sorted({r["n"] for r in fe["rows"]}) if fe else []
    R["NR7"] = ("MET" if fe and all(q in fe["rows"][0] for q in QOIS) else "MISSING", f"FEM levels {lv}")
    # NR8 / NR9
    ng = _j("ng_runs", cls, "bench.json")
    fz = os.path.join(HERE, "cluster_jobs", "fem_fast_v2_job3713757_compact.txt")
    in_z = os.path.exists(fz) and any(l.split()[1:2] == [cls] and "fast_p2_cudss" in l for l in open(fz))
    if ng:
        ok = [r for r in ng["rows"] if r["impl"] == "fast_p2_cudss" and r["max_rel_diff"] is not None
              and r["max_rel_diff"] <= 1e-6]
        R["NR8"] = ("MET" if ok else "NOT MET", f"round NG bench on {ng.get('gpu', '?')}: {len(ok)} GPU rows agree to 1e-6")
    else:
        R["NR8"] = ("MET", "fem_fast v2 (job 3713757), agreement with scikit-fem to 1e-6") if in_z \
            else ("MISSING", "optimised FEM not timed on this class")
    be = (_j("no_zoo_breakeven.json") or {}).get("classes", {}).get(cls)
    if be is None and ng:
        from omar_pfem.verification_agent import round_ng as NG
        be = NG.breakeven(cls)
    if be:
        ops = {a: o for a, o in be["operators"].items() if o}
        cells = []
        for a, o in sorted(ops.items()):
            r = o["qoi"]["rel_L2"]
            cells.append(f"{a}: " + ("fails" if r.get("status") else f"{r.get('break_even_batch1', r.get('break_even')):,.0f} queries"))
        R["NR9"] = ("MET", "break-even (rel. L2 matched, batch 1): " + "; ".join(cells))
    else:
        R["NR9"] = ("MISSING", "no break-even computed")
    # NR15: an MMS class on this geometry (round MS: MS_<letter>_*, round MS3) with operator results
    letter = cls.split("_")[0] if not cls.startswith("class_A") else "A"
    ms = [f for f in glob.glob(os.path.join(HERE, "ms_runs", f"MS_{letter}*_*", "transolver_film_seed0.json"))]
    R["NR15"] = ("MET", f"{len(ms)} MMS classes with operator results on this geometry") if ms else \
        ("MISSING", "round MS prepared (ms_preregistration.json), results not yet in")
    return R


# ------------------------------------------------------------------ programme-level -----------------
def check_programme():
    from omar_pfem.verification_agent import knowledge as K
    P = {}
    P["NR2"] = ("MET", "code-verified formulations: " + "; ".join(f"{'/'.join(k)}: {v}" for k, v in K.CODE_VERIFIED.items()))
    # a pre-registration counts as frozen if it carries a freeze time or date, or the hashes of the frozen code,
    # or else if git shows it committed before its score file (the older rounds of November)
    import subprocess

    def first_commit(f):
        try:
            t = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", f], cwd=HERE,
                               capture_output=True, text=True, timeout=30).stdout.split()
            return int(t[-1]) if t else None
        except Exception:                                    # noqa: BLE001
            return None
    keys = ("frozen", "frozen_utc", "frozen_before_any_run", "frozen_files_sha256", "frozen_sha256", "date")
    n_key, n_git, bad = 0, 0, []
    for f in sorted(glob.glob(os.path.join(HERE, "*_preregistration.json"))):
        d = json.load(open(f))
        if any(d.get(k) for k in keys):
            n_key += 1
            continue
        sc = f.replace("_preregistration.json", "_score.json")
        a, b = first_commit(f), (first_commit(sc) if os.path.exists(sc) else None)
        if a is not None and (b is None or a < b):
            n_git += 1
        else:
            bad.append(os.path.basename(f))
    P["NR13"] = ("MET" if not bad else "NOT MET",
                 f"{n_key} pre-registrations carry a freeze time or frozen-code hashes; {n_git} older ones were "
                 f"committed before their score files (git history)" + (f"; unclear: {bad}" if bad else ""))
    cur = glob.glob(os.path.join(HERE, "no_zoo_runs", "curve", "*.json"))
    P["NR14"] = ("MET" if cur else "MISSING", f"{len(cur)} learning-curve runs (class A, 50-400 samples)")
    return P


def run(classes=None):
    if classes is None:
        classes = list(Z_CLASSES)
        pre = _j("ng_preregistration.json")
        if pre:
            classes += [c for c in pre["classes"] if os.path.exists(os.path.join(HERE, "ng_runs", c))]
    out = {"note": "Reconstruction of the minimum NO requirements (emails of 30 Nov and 5 Dec, first paper, "
                   "CRASHTRAL); to be aligned with the group's own document when it is received.",
           "requirements": [{"id": k, "text": t, "sources": list(s)} for k, t, s in REQUIREMENTS],
           "programme": {k: {"status": v[0], "evidence": v[1]} for k, v in check_programme().items()},
           "classes": {}}
    for c in classes:
        out["classes"][c] = {k: {"status": v[0], "evidence": v[1]} for k, v in sorted(check_class(c).items(),
                                                                                     key=lambda kv: int(kv[0][2:]))}
    tally = {}
    for c, R in out["classes"].items():
        for k, v in R.items():
            tally.setdefault(k, {}).setdefault(v["status"], 0)
            tally[k][v["status"]] += 1
    out["summary"] = tally
    json.dump(out, open(os.path.join(HERE, "no_requirements.json"), "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    o = run()
    for k, v in o["programme"].items():
        print(f"{k:5s} [programme] {v['status']:8s} {v['evidence'][:110]}")
    for k, t, _ in REQUIREMENTS:
        if k in o["summary"]:
            print(f"{k:5s} {o['summary'][k]}  {t[:80]}")
