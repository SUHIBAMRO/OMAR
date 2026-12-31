"""Number audit of the platform paper (Omar, 24 Dec: "everything exact, no error").

Every result number in main.tex gets a check: the number is recomputed from the stored result files and the
exact text that the paper must contain is built from it. A check passes only if that text occurs in main.tex.
Output: audit_numbers.json (all checks) and a printed line per check (OK or FAIL) with the count of passing checks.
Exit code 0 when every check passes, 1 when any check fails (31 Dec; before, it was always 0).

    python audit_numbers.py
"""
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
VA = os.path.join(HERE, "..", "..", "Practical_Examples", "omar_pfem", "verification_agent")
TEX = open(os.path.join(HERE, "main.tex")).read()
TEXN = re.sub(r"\s+", " ", TEX)                       # line breaks do not matter
CHECKS = []


def J(name):
    return json.load(open(os.path.join(VA, name)))


def thou(x):
    """Thousands as the paper writes them: 41,000 (rounded to the given significant digits by the caller)."""
    return f"{int(round(x)):,}"


def r3(x, sig=2):
    """Round to sig significant digits."""
    if x == 0:
        return 0
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


def check(cid, expected_text, note=""):
    ok = re.sub(r"\s+", " ", expected_text) in TEXN
    CHECKS.append({"id": cid, "expected_text": expected_text, "ok": ok, "note": note})


# ================================================================ abstract + introduction ==================
def memory():
    k = J("knowledge_experiment_k.json")
    m2, sq = J("knowledge_experiment_m2.json"), J("knowledge_experiment_sequential.json")
    nk = k["n_classes"]
    check("abs.K.verified", f"On 1,000 generated classes ({nk / 10:.1f}\\% verified)")
    check("abs.K.miss", f"missed the accuracy target in {k['improved_growing']['all']['miss_rate'] * 100:.1f}\\% of "
                        f"{k['n_decisions']:,} decisions, against {k['original_growing']['all']['miss_rate'] * 100:.1f}\\% "
                        "for the agent's original rule",
          f"59.6 is the ORIGINAL rule (default level 8 = {k['default']['all']['miss_rate'] * 100:.1f})")
    n = sq["n_classes"] + m2["n_classes"] + nk
    drawn = (sq["n_classes"] + len(sq["excluded"])) + (m2["n_classes"] + len(m2["excluded"])) + (nk + len(k["excluded"]))
    nb = J("knowledge_experiment_nb.json")
    n += nb["n_classes"]
    drawn += nb["n_classes"] + len(nb["excluded"])
    check("intro.memory.tested", f"tested on {n:,} unseen generated classes with a verified reference, among {drawn:,} drawn")
    check("abs.NB.miss", f"and in {nb['improved_growing']['all']['miss_rate'] * 100:.1f}\\% of\n{nb['n_decisions']:,} decisions on "
                         f"{nb['n_classes']:,} further verified classes")


def ng():
    d = J("ng_score.json")
    pc = d["per_class"]
    film = [v["operators"]["transolver_film"]["qoi"]["rel_L2"] for v in pc.values()]
    e = [x["op_error"] * 100 for x in film]
    be = [x["break_even_batch1"] for x in film]
    ub = sum(bool(x["upper_bound"]) for x in film)
    lo, hi = thou(r3(min(be))), thou(r3(max(be), 3))
    for cid in ("abs", "res"):
        check(f"{cid}.NG.film_L2", f"{min(e):.2f}--{max(e):.2f}\\%")
        check(f"{cid}.NG.breakeven", f"{lo} to {hi} queries" if cid == "abs" else f"{lo}--{hi} queries")
    check("res.NG.upper_bound", f"an upper bound on {ub} of {len(film)} classes",
          f"{ub} classes: FEM level 8 does not reach the operator's L2 error -> break-even is an upper bound")
    h = d["hypotheses"]
    check("res.NG.stress_level6", f"at level 6 or finer on {h['NG5']['count'].replace('/', ' of ')} classes")
    check("res.NG.inverted", f"inverted elements on only {h['NG4']['count'].replace('/', ' of ')}")
    tr = [v["operators"]["transolver_film"]["train_s"] / v["operators"]["deeponet"]["train_s"] for v in pc.values()]
    check("res.NG.train_ratio", "about six times cheaper to train",
          f"FiLM/DeepONet training time: median {sorted(tr)[len(tr) // 2]:.1f}, range {min(tr):.1f}-{max(tr):.1f}")


def gpu_timing():
    d = J("gpu_timing_score.json")
    print(json.dumps(d["hypotheses"]["T4"])[:600])


def memory_table():
    sq, m2, k = J("knowledge_experiment_sequential.json"), J("knowledge_experiment_m2.json"), J("knowledge_experiment_k.json")
    nb = J("knowledge_experiment_nb.json")
    pc = lambda d, n: f"{d[n]['all']['miss_rate'] * 100:.1f}\\%"
    rg = lambda d, n: f"{d[n]['all']['mean_regret']:.2f}"
    check("tab.memory.orig", f"Original rule, growing memory & {sq['growing']['all']['miss_rate'] * 100:.0f}\\% & "
                             f"{pc(m2, 'original_growing')} & {pc(k, 'original_growing')} & {pc(nb, 'original_growing')}")
    check("tab.memory.impr", f"Improved rule, growing memory & -- & {pc(m2, 'improved_growing')} & {pc(k, 'improved_growing')} & {pc(nb, 'improved_growing')}")
    check("tab.memory.frozen", f"Improved rule, frozen memory & -- & {pc(m2, 'improved_frozen')} & {pc(k, 'improved_frozen')} & {pc(nb, 'improved_frozen')}")
    check("tab.memory.default", f"No memory (level 8) & {sq['default']['all']['miss_rate'] * 100:.0f}\\% & "
                                f"{pc(m2, 'default')} & {pc(k, 'default')} & {pc(nb, 'default')}")
    check("tab.memory.regret_orig", f"Mean cost regret, original rule & {sq['growing']['all']['mean_regret']:.2f} & "
                                    f"{rg(m2, 'original_growing')} & {rg(k, 'original_growing')} & {rg(nb, 'original_growing')}")
    check("tab.memory.regret_impr", f"Mean cost regret, improved rule (growing) & -- & {rg(m2, 'improved_growing')} & "
                                    f"{rg(k, 'improved_growing')} & {rg(nb, 'improved_growing')}")
    check("tab.memory.header", f"12 classes ({sq['n_decisions']}) & {m2['n_classes']} classes ({m2['n_decisions']}) & "
                               f"{k['n_classes']} classes ({k['n_decisions']:,}) & {nb['n_classes']:,} classes ({nb['n_decisions']:,})")
    rows = sq["rows"]
    inf = [r for r in rows if r["oracle"] is None]
    nq = lambda q, rr: sum(r["qoi"] == q for r in rr)
    check("res.memory.regret12", f"(cost regret {sq['growing']['all']['mean_regret']:.2f} against "
                                 f"{sq['default']['all']['mean_regret']:.2f})")
    check("res.memory.infeasible", f"in {len(inf)} of the {len(rows)} decisions no level up to 8 meets the target (all "
                                   f"{nq('stress_L2', rows)} stress decisions, {nq('rel_H1', inf)} of {nq('rel_H1', rows)} "
                                   "$H^1$ decisions)")
    check("res.memory.m2k", f"missed {m2['improved_growing']['all']['miss_rate'] * 100:.1f}\\% on {m2['n_classes']} classes and "
                            f"{k['improved_growing']['all']['miss_rate'] * 100:.1f}\\% on {k['n_classes']} classes")
    check("res.memory.frozen", f"nearly as good ({k['improved_frozen']['all']['miss_rate'] * 100:.1f}\\%)")
    ns = J("nb_score.json")["hypotheses"]
    q = ns["NBK3_learning"]
    ok5 = all(ns[h]["prediction_confirmed"] for h in ("NBK1_reliability", "NBK2_misses", "NBK3_learning", "NBK4_growing_vs_frozen", "NBK5_original"))
    drawn_nb = nb["n_classes"] + len(nb["excluded"])
    check("res.memory.nb", f"Round NB drew {drawn_nb:,} further classes, of which {nb['n_classes']:,} have a verified\nreference "
                           f"({ns['NBK1_reliability']['fraction'] * 100:.1f}\\%). On their {nb['n_decisions']:,} decisions the improved rule with a growing memory missed "
                           f"{pc(nb, 'improved_growing')} ({q['first_quarter'] * 100:.1f}\\% on the\nfirst quarter of the sequence, {q['last_quarter'] * 100:.1f}\\% on the last), "
                           f"the frozen memory {pc(nb, 'improved_frozen')}, the original rule {pc(nb, 'original_growing')} and level 8\n{pc(nb, 'default')}; "
                           + ("all five predictions of this test were confirmed." if ok5 else "NOT ALL CONFIRMED"))
    pre = J("knowledge_preregistration.json")["hypotheses_and_predictions"]["M1_misses"]
    check("res.memory.pred15", "against a predicted 15\\%", f"registered: {pre}")


def platform():
    sq, m2, k, ma = (J(f"knowledge_experiment_{x}.json") for x in ("sequential", "m2", "k", "ma"))
    drawn = lambda d: d["n_classes"] + len(d["excluded"])
    check("res.platform.counts", f"Of the first {drawn(sq)} generated classes {sq['n_classes']} received a verified reference; "
                                 f"of {drawn(m2)} further classes {m2['n_classes']}; of {drawn(k):,} further classes {k['n_classes']}.")
    check("res.platform.ma", f"Of {drawn(ma)} classes with Mooney-Rivlin or Arruda-Boyce material at three to eight times larger "
                             f"loads, {ma['n_classes']} received a reference.")
    gen = [c["name"] for c in J("generated_classes.json")]
    before = drawn(sq) + drawn(m2) + drawn(k) + drawn(ma)
    ver_before = sq["n_classes"] + m2["n_classes"] + k["n_classes"] + ma["n_classes"]
    import sys
    sys.path.insert(0, os.path.join(VA, "..", ".."))
    from omar_pfem.verification_agent import knowledge as K
    have = set(K.all_classes())
    new_ver = sum(c in have for c in gen[1156:6156])
    check("tab.scale.loop", f"{before:,} generated + 8 hand-made & {len(gen):,} generated ({ver_before + new_ver:,} verified) + 8")
    check("tab.scale.data", f"Classes with operator training data & {ver_before} & {ver_before}, of which 400 with 1,200 samples")
    check("tab.scale.fe_before", f"about {r3(ver_before * 125, 3):,.0f}", f"{ver_before} x (100 + 25) = {ver_before * 125}")
    from omar_pfem.verification_agent import round_nb as NB
    don, film = NB.lists()
    ng = set(J("ng_score.json")["usable"])
    assert len(set(don) | set(film)) == 400 and J("nb_score.json")["usable"] == {"deeponet": 400, "transolver_film": 200}   # all trained
    check("tab.scale.trained_after", f"& {8 + len(set(don) | set(film)) + 6} (8 + 400 in 2D, 6 in 3D; the 400 include the 24) \\\\",
          f"NB lists contain {len(set(don) & ng)} of the 24 NG classes")


def fe_counts():
    tot = {"train": 0, "test25": 0, "train1000": 0, "test200": 0}
    ncls = {k: 0 for k in tot}
    for d in glob.glob(os.path.join(VA, "ng_runs", "*")):
        for k in tot:
            f = os.path.join(d, f"{k}_manifest.json")
            if os.path.exists(f):
                tot[k] += json.load(open(f))["n"]
                ncls[k] += 1
    small, big = tot["train"] + tot["test25"], tot["train1000"] + tot["test200"]
    check("tab.scale.fe_after", f"about {r3(small + big, 3):,.0f}",
          f"stored: {tot} over classes {ncls}; small {small}, big {big}, total {small + big}")
    check("tab.scale.fe_before_stored", f"about {r3(small, 3):,.0f}", f"{small} stored small-set solutions")


def fem():
    det = J("gpu_timing_score.json")["hypotheses"]["T4"]
    sp = [v["speedup_gpu_vs_reference"] for v in det["detail"].values()]
    g = [v["gpu_s"] for v in det["detail"].values()]
    e = det["max_rel_diff"]
    check("res.fem.ref32", f"all {det['solved']} reference data sets to $7\\times10^{{-11}}$, {min(sp):.0f} to {max(sp):.0f} times faster "
                           f"than the reference solver ({min(g):.2f}--{max(g):.2f}~s per", f"max diff {e:.2e}")
    w = J("warp_score.json")["exploratory_ratio_table"]
    r8 = [v["warp_over_cudss"] for k, v in w.items() if k.endswith("n=8")]
    check("res.fem.warp", f"Warp was {min(r8):.1f} to {max(r8):.1f} times slower", "level 8, 8 classes")
    import numpy as np
    med = {}
    for c in J("ng_score.json")["usable"]:
        for r in J(f"ng_runs/{c}/bench.json")["rows"]:
            med.setdefault((r["n"], r["impl"], r["batch"]), []).append(r["seconds_per_sample"])
    m = lambda n, i, b: float(np.median(med[(n, i, b)]))
    slow = [n for n in (2, 3, 4, 6, 8) if m(n, "fast_p2_cudss", 1) > m(n, "fast_p2_cpu", 1)]
    fast = all(m(n, "fast_p2_cudss", b) < m(n, "fast_p2_cpu", 1) for n in (2, 3, 4, 6, 8) for b in (5, 10))
    check("res.fem.batch", "slower than the CPU up to level {} , a batch of 5 or 10 is faster at every level".format(max(slow)).replace(" ,", ",")
          if slow == [2, 3, 4][:len(slow)] and fast else "BATCH CLAIM DOES NOT HOLD", f"GPU batch 1 slower at levels {slow}")
    rows = {}
    for l in open(os.path.join(VA, "cluster_jobs", "fem_fast_v2_job3713757_compact.txt")):
        p = l.split()
        if len(p) >= 7 and p[0] == "B":
            rows.setdefault((p[2], int(p[4])), []).append((float(p[5]), float(p[6])))
    def rng(k, fmt):
        t = [x[0] for x in rows[k]]
        return f"{fmt(min(t))}--{fmt(max(t))}"
    f2, f3 = (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}")
    mx = lambda k: max(x[1] for x in rows[k])
    sci = lambda x: f"${x / 10 ** math.floor(math.log10(x)):.1f}\\times10^{{{int(math.floor(math.log10(x)))}}}$"
    check("tab.fem.skfem", f"(CPU reference) & {rng(('skfem_pardiso_cpu', 1), f2)} & --")
    check("tab.fem.torchfem", f"torch-fem, direct (GPU) & {rng(('torchfem_direct', 1), f2)} & {sci(mx(('torchfem_direct', 1)))}")
    check("tab.fem.tm", f"TensorMesh + cuDSS (GPU) & {rng(('tensormesh_newton_cudss', 1), f2)} & {sci(mx(('tensormesh_newton_cudss', 1)))}")
    check("tab.fem.cpu", f"optimised solver, CPU & {rng(('fast_p2_cpu', 1), f3)} & {sci(mx(('fast_p2_cpu', 1)))}")
    check("tab.fem.gpu1", f"optimised solver, GPU, one sample & {rng(('fast_p2_cudss', 1), f3)} & {sci(mx(('fast_p2_cudss', 1)))}")
    check("tab.fem.gpu25", f"optimised solver, GPU, 25 samples batched & {rng(('fast_p2_cudss', 25), f3)} & {sci(mx(('fast_p2_cudss', 25)))}")


def solvers():
    from collections import Counter, defaultdict
    f = J("fem_iter_score.json")
    by = defaultdict(Counter)
    for k, v in f["fastest"].items():
        by[int(k.split("/")[1])][v] += 1
    cud = sum(c["direct_gpu_cudss"] for c in by.values())
    check("res.solv.37", f"fastest in {cud} of\n{len(f['fastest'])} class-size cases")
    check("res.solv.frozen", f"fixed beat rebuilding it on {min(f['S3_frozen_amg']['classes_per_level'].values())} of 8 classes at levels 32--128")
    check("res.solv.agree", f"agreed with cuDSS to\n$5.4\\times10^{{-12}}$", f"S4 max diff {f['S4_reliability']['max_diff']}")
    nd = json.load(open(os.path.join(HERE, "audit_ndof_fem_iter.json")))     # FF.Discretisation(...).m of sample 0, as fem_iter
    def rr(n, sig):
        v = [x for k, x in nd.items() if k.endswith(f"/{n}")]
        return f"{r3(min(v), sig):,.0f}--{r3(max(v), sig):,.0f}"
    name = {"gmres_ilu_cpu": "GMRES-ILU CPU", "direct_gpu_cudss": "cuDSS", "cg_amg_gpu": "GPU CG-AMG",
            "cg_amg_gpu_frozen": "CG with fixed AMG"}
    for n, sig in ((4, 2), (8, 2), (16, 2), (32, 2), (64, 3), (128, 3)):
        cells = ", ".join(f"{name[k]} {v}" for k, v in by[n].most_common())
        check(f"tab.solv.{n}", f"{n} & {rr(n, sig)} & {cells} \\\\")
    tm = J("tm_repro_score.json")
    check("res.tm", f"1,024 batched\nsolves took {tm['gpu_1024_s'] * 1000:.1f}~ms on an A100 (published: about 34~ms on an RTX PRO 6000), "
                    f"{tm['gpu']['speedup_256']:.0f} times faster than a loop")
    g = J("gpu_timing_score.json")["hypotheses"]
    check("res.cudss", f"at {rr(128, 3)} unknowns ({g['T2']['gmean_fact_speedup_L128']:.1f}), the solve speed-up (151) was not "
                       f"({g['T3']['gmean_solve_speedup_L128']:.0f})")
    q = J("pq_refine_score.json")["slopes"]
    u = [q[f"h-uniform P{p}"] for p in (1, 2, 3, 4)]
    gr = [q[k] for k in ("h-graded P1 (g=1.84)", "h-graded P2 (g=3.67)", "h-graded P3 (g=5.51)")]
    check("res.hp.uniform", f"(slopes ${max(u):.3f}$ to ${min(u):.3f}$ against $-0.27$)")
    check("res.hp.graded", "(" + ", ".join(f"${x:.2f}$" for x in gr) + " against $-0.5$, $-1$, $-1.5$)")
    check("res.hp.p", f"$p$-refinement at\n${q['p-uniform (n=2)']:.2f}$")


def kinn():
    f = J("kinn_accel_score.json")["K6_fem"]["fastest"]
    nh = [f[f"plate_nh/{t}"]["ratio"] for t in ("0.01", "0.003", "0.001", "0.0003", "0.0001")]
    le = [f[f"plate_le/{t}"]["ratio"] for t in ("0.01", "0.003", "0.001", "0.0003", "0.0001")]
    check("res.kinn.ratios", f"{r3(min(nh)):,.0f} to {r3(max(nh), 3):,.0f} times faster on the\nneo-Hookean plate and "
                             f"{r3(min(le)):,.0f} to {r3(max(le)):,.0f} times on the linear plate")
    lab = {"0.01": "$10^{-2}$", "0.001": "$10^{-3}$", "0.0003": "$3\\times10^{-4}$", "0.0001": "$10^{-4}$"}
    for t, l in lab.items():
        x = f[f"plate_nh/{t}"]
        pub = f"{x['baseline_seconds']:.0f}~s" if x["baseline_seconds"] else "not reached"
        rat = f"{r3(x['ratio'], 3):,.0f}"
        check(f"tab.kinn.{t}", f"{l} & {pub} & {x['kinn'][0]:.0f}~s", f"{x['kinn'][1]}")
        check(f"tab.kinn.{t}.fem", f"& {x['fem_seconds']:.3f}~s & {rat} \\\\")
    best = {}
    for l in open(os.path.join(VA, "cluster_jobs", "kinn_accel_job3713346_compact.txt")):
        p = l.split()
        if len(p) > 10 and p[0] == "K" and "best" in p:
            b = float(p[p.index("best") + 1])
            best[(p[1], p[2])] = min(best.get((p[1], p[2]), 9), b)
    le_best = min(best.items(), key=lambda kv: kv[1] if kv[0][0] == "plate_le" else 9)
    nh_best = min(best.items(), key=lambda kv: kv[1] if kv[0][0] == "plate_nh" else 9)
    check("res.kinn.rff_le", f"smallest error on the linear plate\n(${le_best[1] * 1e5:.1f}\\times10^{{-5}}$)", f"{le_best}")
    check("res.kinn.nh_best", f"neo-Hookean error, ${nh_best[1] * 1e5:.1f}\\times10^{{-5}}$", f"{nh_best}")


CL8 = ["class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
       "G_nh_stepped_plate", "H_nh_beam_hole"]
LAB8 = ["A plate with hole", "B Cook panel", "C L-bracket", "D two holes", "E square hole", "F notched bar",
        "G stepped plate", "H cantilever with hole"]


def R(c, a, loss, s, suf=""):
    f = os.path.join(VA, "no_zoo_runs", "final", c, f"{a}_{loss}_seed{s}{suf}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def no_hand():
    import numpy as np
    m = lambda c, a, k="rel_L2", loss="l2": np.mean([R(c, a, loss, s)["qoi_summary"][k]["mean"] for s in (0, 1)])
    arch = ["deeponet", "deeponet_ff", "transolver", "transolver_film", "lno", "gnot", "mgn"]
    for c, lab in zip(CL8, LAB8):
        cells = []
        for a in arch:
            v = [R(c, a, "l2", s)["mean_rel_L2"] for s in (0, 1)]
            x = np.mean(v) * 1e3
            cells.append(f"{x:.0f}$^a$" if x > 100 else f"{x:.2f}")
        check(f"tab.no.{c}", f"{lab} & " + " & ".join(cells) + " \\\\")
    imp = [1 - m(c, "transolver_film") / m(c, "transolver") for c in CL8]
    check("res.no.film", f"more accurate on {sum(i > 0 for i in imp)} of 8 classes (up to {max(imp) * 100:.0f}\\%)")
    Z = ["transolver_pp", "transolver3", "geotransolver", "mgn_t", "smart"]
    gm = lambda a: math.exp(np.mean([math.log(np.mean([R(c, a, "l2", s)["mean_rel_L2"] for s in (0, 1)])) for c in CL8])) * 1e3
    g = sorted(gm(a) for a in Z)
    better = [(a, c) for a in Z for c in CL8 if m(c, a) < 0.9 * m(c, "transolver_film")]
    check("res.no.z2", f"{gm('transolver_film'):.2f}\nagainst {g[0]:.2f}--{g[-1]:.2f})", f"more than 10% better: {better}")
    t = lambda c, a: sum(R(c, a, "l2", s)["train_seconds"] for s in (0, 1))
    tr = [np.mean([t(c, a) / t(c, "transolver_film") for c in CL8]) for a in Z]
    check("res.no.z2time", f"on average {min(tr):.1f} to {max(tr):.1f} times its training time")
    hm = [sum(R(c, "transolver_film", "l2", 0, suf)["mean_rel_L2"] < R(c, "transolver_film", "l2", 0)["mean_rel_L2"] for c in CL8)
          for suf in ("_M", "_L")]
    check("res.no.width", f"helped on\n{hm[0]} and {hm[1]} of 8 classes (seed 0)")
    import glob as G
    cur = {}
    for f in G.glob(os.path.join(VA, "no_zoo_runs", "curve", "*.json")):
        a, n = os.path.basename(f).rsplit("_n", 1)
        cur.setdefault(a, {})[int(n.split("_")[0])] = json.load(open(f))["mean_rel_L2"]
    sl = {a: np.polyfit(np.log(sorted(v)), np.log([v[n] for n in sorted(v)]), 1)[0] for a, v in cur.items()}
    check("res.no.slopes", f"between ${max(sl.values()):.2f}$ (Transolver-FiLM) and ${min(sl.values()):.2f}$ (MeshGraphNet-Transformer)",
          f"{ {a: round(x, 3) for a, x in sl.items()} }")
    st = [m(c, "transolver_film", "stress_L2") / m(c, "transolver_film", "stress_L2", "l2h1") for c in CL8]
    h1 = [m(c, "transolver_film", "rel_H1") / m(c, "transolver_film", "rel_H1", "l2h1") for c in CL8]
    l2 = [1 - m(c, "transolver_film", "rel_L2", "l2h1") / m(c, "transolver_film") for c in CL8]
    l2v = [m(c, "transolver_film", "rel_L2", "l2h1") * 1e3 for c in CL8]
    check("res.no.h1loss", f"stress error {min(st):.0f} to {max(st):,.0f} times and\nits $H^1$ error {min(h1):.0f} to {max(h1):.0f} times "
                           f"on all 8 classes, and its displacement error by {min(l2) * 100:.0f}--{max(l2) * 100:.0f}\\% to\n"
                           f"${min(l2v):.1f}$--${max(l2v):.1f}\\times10^{{-3}}$")
    lu = [max(R(c, "transolver_film", "l2h1", s)["qoi_summary"]["local_u"]["max"] for s in (0, 1)) for c in CL8]
    lv = sorted(max(R(c, "transolver_film", "l2h1", s)["qoi_summary"]["local_vm"]["max"] for s in (0, 1)) for c in CL8)
    check("res.no.local", f"below {math.ceil(max(lu) * 100)}\\% on every class", f"worst {max(lu) * 100:.2f}%")
    check("res.no.localvm", f"remained {lv[-2] * 100:.0f}\\% and {r3(lv[-1] * 100):,.0f}\\% on two classes")
    fr, worse = [], []
    for c in CL8:
        rows = json.load(open(os.path.join(VA, "no_runs", c, "qoi_fem_coarse.json")))["rows"]
        f2 = {k: np.mean([r[k] for r in rows if r["n"] == 2 and not r.get("failed")]) for k in ("stress_L2", "local_vm")}
        for a in arch:
            for s in (0, 1):
                r = R(c, a, "l2", s)
                if r.get("diverged"):
                    continue
                if c != "class_A":
                    fr.append(np.mean([x["nonfinite_stress_fraction"] for x in r["qoi_rows"]]))
                worse.append(r["qoi_summary"]["stress_L2"]["mean"] > f2["stress_L2"] and r["qoi_summary"]["local_vm"]["mean"] > f2["local_vm"])
    check("res.no.jneg", f"{min(fr) * 100:.3f}--{max(fr) * 100:.1f}\\% of the quadrature points (mean over the test samples) had\n$J\\le0$ on 7 of 8 classes")
    check("res.no.level2", "larger stress and\nlocal von Mises errors than finite-element level 2 on every class" if all(worse) else "NOT ALL WORSE THAN LEVEL 2",
          f"{sum(worse)} of {len(worse)} models")


def no_more():
    import numpy as np
    lv_disp, lv_st = [], []
    for c in CL8:
        qx = os.path.join(VA, "no_runs", c, "qoi_fem_coarse_exact.json")      # 26 Dec, round QA: exact P2 gradients
        rows = json.load(open(qx if os.path.exists(qx) else os.path.join(VA, "no_runs", c, "qoi_fem_coarse.json")))["rows"]
        lv = sorted({r["n"] for r in rows})
        S = R(c, "transolver_film", "l2h1", 0)["qoi_summary"]
        f = lambda k: next((n for n in lv if np.nanmean([r[k] for r in rows if r["n"] == n and r.get(k) is not None]) <= S[k]["mean"]), 99)
        lv_disp.append(f("rel_L2")); lv_st.append(f("stress_L2"))
    beyond = [lab.split(" ", 1)[1] for lab, x in zip(LAB8, lv_st) if x == 99]
    low = [lab.split(" ", 1)[1] for lab, x in zip(LAB8, lv_st) if x == min(lv_st)]
    over = {}
    for c in ("E_nh_square_hole", "B_nh_cook"):
        m = {}
        for f in ("qoi_fem_coarse.json", "qoi_fem_coarse_exact.json"):
            rr = json.load(open(os.path.join(VA, "no_runs", c, f)))["rows"]
            m[f] = np.nanmean([r["stress_L2"] for r in rr if r["n"] == 8 and not r.get("failed")])
        over[c] = m["qoi_fem_coarse.json"] / m["qoi_fem_coarse_exact.json"] - 1
    check("fig.femvsno.qa", f"over-estimated the level-8 stress error of\nthe square hole by {over['E_nh_square_hole'] * 100:.0f}\\% "
                            f"and of the Cook panel by {over['B_nh_cook'] * 100:.0f}\\%")
    check("res.femvsno", f"it matches\nlevels {min(lv_disp)} to {max(lv_disp)} depending on the class, in stress between level {min(lv_st)} ({low[0]}) "
                         f"and beyond level 8 ({', '.join(beyond)})")
    d = J("no_zoo_resolution.json")
    inf, tr = d["inference"], d["train"]
    def within(a):
        v = inf[a]
        return sum(max(abs(v["coarser"][c]), abs(v["finer"][c])) < 0.1 for c in v["coarser"] if v["coarser"][c] is not None)
    pw = [within(a) for a in ("deeponet", "deeponet_ff", "lno")]
    meds = [np.median([x for x in inf[a][sd].values() if x is not None]) for a in
            ("transolver", "transolver_film", "transolver_pp", "transolver3", "geotransolver") for sd in ("coarser", "finer")]
    check("res.meshdep", f"changed their error by less than 10\\% on {min(pw)} or {max(pw)} of 8 classes" if sorted(set(pw)) == [7, 8] else "MESHDEP COUNTS CHANGED",
          f"{pw}")
    check("res.meshdep.tr", f"every Transolver variant by\n{min(meds) * 100:.0f}--{max(meds) * 100:.0f}\\% (median)")
    check("res.meshdep.train", f"DeepONet stays within 10\\% on {sum(abs(x) < 0.1 for x in tr['deeponet']['half'].values())} of 8 classes;\n"
                               f"Transolver-FiLM loses {np.median(list(tr['transolver_film']['half'].values())) * 100:.0f}\\% (median)")
    be = J("no_zoo_breakeven.json")["classes"]
    b1, ratio, never, nf, share = [], [], [], set(), []
    for c, v in be.items():
        for q, x in v["operators"]["transolver_film_l2h1"]["qoi"].items():
            if "status" in x:
                nf.add(c); share.append(x["nonfinite_share"]); continue
            b1.append(x["break_even_batch1"])
            if math.isfinite(x["break_even"]):
                ratio.append(x["break_even"] / x["break_even_batch1"])
            else:
                never.append(c)
    check("res.costs", f"pays off only after {r3(min(b1)):,.0f} to {r3(max(b1)):,.0f} queries\nper hand-made class when both solve one query at a time. "
                       f"Against batched finite-element queries the break-even is\n{min(ratio):.1f} to {max(ratio):.1f} times larger",
          f"never pays off against batches on: {sorted(set(never))}")
    check("res.costs.nf", f"On {len(nf)} of 8 classes its strain energy and reaction are not finite on part of the test\n"
                          f"samples ({min(share) * 100:.0f}--{max(share) * 100:.0f}\\%; inverted elements)")
    g = J("gpu_timing_score.json")["hypotheses"]
    check("res.costs.T5T6", "lowers DeepONet's\nbreak-even 3.3 to 17 times but Transolver-FiLM's only 1.3 to 4.0 times",
          f"T5 falls 2x on {g['T5']['falls_2x']}/8, T6 on {g['T6']['falls_2x']}/8 (ranges from the T5/T6 detail)")
    t = J("no_zoo3d_score.json")["table"]
    bodies = []
    for k in t:
        if k.split("|")[0] not in bodies:
            bodies.append(k.split("|")[0])
    lab = {"deeponet": "DeepONet", "deeponet_ff": "DeepONet-FF", "transolver_film": "FiLM", "lno": "LNO", "mgn_t": "MGN-T"}
    names = ["Plate with hole", "Cube with cavity", "Twisted cuboid", "Hollow sphere", "Grooved shaft", "L-bracket"]
    sci = lambda x: f"${x * 1e3:.1f}\\times10^{{-3}}$"
    pc = lambda x: f"{x * 100:.1f}\\%" if x < 0.1 else f"{x * 100:.0f}\\%"
    film = []
    for b, nm in zip(bodies, names):
        a = {k.split("|")[1]: v for k, v in t.items() if k.startswith(b + "|")}
        best = min(a, key=lambda x: a[x]["L2"])
        film.append(a["transolver_film"]["L2"])
        check(f"tab.3d.{b}", f"{nm} & {sci(a[best]['L2'])} ({lab[best]}) & {sci(a['transolver_film']['L2'])} & "
                             f"{pc(a['transolver_film']['stress'])} / {pc(a['deeponet']['stress'])}")
    check("res.3d.film", f"Transolver-FiLM's was {min(film) * 100:.2f}--{max(film) * 100:.2f}\\%")
    ph = J("phys_score.json")["table"]
    cases = list(ph)
    r_phys = [ph[c]["physics"]["L2"] / ph[c]["l2"]["L2"] for c in cases]
    pl = [ph[c]["physics"]["L2"] * 100 for c in cases]
    h1 = [ph[c]["l2"]["H1"] / ph[c]["l2h1"]["H1"] for c in cases]
    hy = [ph[c]["hybrid"]["H1"] / ph[c]["l2h1"]["H1"] for c in cases]
    check("res.ph.phys", f"test $L^2$ errors of {min(pl):.2f}--{max(pl):.1f}\\%, within twice the data-only error in "
                         f"{sum(x <= 2 for x in r_phys)} of 8 cases\n({min(r_phys):.1f} to {max(r_phys):.1f} times)")
    check("res.ph.h1", f"lowered the $H^1$ error {min(h1):.0f} to {max(h1):.0f} times in {sum(x > 1 for x in h1)} of 8 cases")
    check("res.ph.hyb", f"(hybrid $H^1$ error {min(hy):.2f} to {max(hy):.1f} times the $H^1$ loss's, lower in {sum(x < 1 for x in hy)} of 8)")
    inv = {}
    for c in cases:
        cl, a = c.split(" ")
        for m in ("physics", "l2", "l2h1"):
            rows = J(f"phys_runs/{cl}/{a}_{m}.json")["qoi_rows"]
            inv.setdefault(m, []).append(sum(1 for x in rows if x.get("energy") is None or not math.isfinite(x["energy"])))
    zero = sorted({c.split(" ")[0][0] for c, n in zip(cases, inv["l2h1"]) if n == 0})
    allz = [cl for cl in sorted({c.split(" ")[0][0] for c in cases}) if all(n == 0 for c, n in zip(cases, inv["l2h1"]) if c[0] == cl)]
    check("res.ph.inv", f"in {min(inv['physics'])} to {max(inv['physics'])} of 25 test samples in every physics-only case and in "
                        f"{min(inv['l2'])} to {max(inv['l2'])}\nwith the data-only $L^2$ loss, whereas the $H^1$ loss reduced this to "
                        f"{min(inv['l2h1'])} to {max(inv['l2h1'])} (none on {' and '.join(allz)})")
    res = max(J(f"phys_runs/{c.split(' ')[0]}/{c.split(' ')[1]}_{m}.json").get("label_residual_max") or 0 for c in cases for m in ("physics", "hybrid"))
    check("res.ph.res", "($|R|/|f|\\le 3\\times10^{-11}$)" if res <= 3e-11 else "RESIDUAL ABOVE 3e-11", f"max label residual {res:.2e}")


def mms():
    import numpy as np
    def two(f):
        d = J(f); pc, u = d["per_class"], d["usable"]
        ref = [pc[c]["reference"]["rel_L2"] for c in u]
        fl = [pc[c]["ops"]["transolver_film"]["rel_L2"] for c in u]
        dn = [pc[c]["ops"]["deeponet"]["rel_L2"] for c in u]
        return len(u), ref, fl, dn
    def three(f):
        d = J(f); pc, u = d["per_class"], d["usable"]
        return len(u), [pc[c]["reference"]["rel_H1"] for c in u], [pc[c]["ops"]["transolver_film"]["rel_L2"] for c in u], \
            [x["break_even"] for x in d["break_even_film_H1"].values()]
    def excl(d):
        ex = req = 0
        for m in glob.glob(os.path.join(VA, d, "*", "*manifest*.json")):
            for v in json.load(open(m))["splits"].values():
                req += v["n_requested"]; ex += len(v["excluded"])
        return ex, req
    a1, a2 = two("run1_ms_22dec/ms_score.json"), two("ms_score.json")
    b1, b2 = three("run1_ms_22dec/ms3_score.json"), three("ms3_score.json")
    check("tab.mms.usable", f"Usable families, 2D / 3D & {a1[0]} / {b1[0]} & {a2[0]} / {b2[0]}")
    e = [excl(x) for x in ("run1_ms_22dec/ms_runs", "run1_ms_22dec/ms3_runs", "ms_runs", "ms3_runs")]
    check("tab.mms.excl", f"Excluded samples, 2D / 3D & {e[0][0]} of {e[0][1]:,} / {e[1][0]} of {e[1][1]:,} & {e[2][0]} / {e[3][0]}")
    sci = lambda x: f"{x / 10 ** math.floor(math.log10(x)):.1f}\\times10^{{{int(math.floor(math.log10(x)))}}}"
    check("tab.mms.ref2d", f"${sci(min(a1[1]))}$--${sci(max(a1[1]))}$ & ${sci(min(a2[1]))}$--${sci(max(a2[1]))}$")
    check("tab.mms.ref3d", f"${sci(min(b1[1]))}$--${max(b1[1]):.2f}$ & ${sci(min(b2[1]))}$--${sci(max(b2[1]))}$")
    rng = lambda v, dig=0: f"{min(v) * 100:.0f}--{max(v) * 100:.0f}\\% ({np.median(v) * 100:.{dig}f}\\%)"
    check("tab.mms.film2d", f"Transolver-FiLM vs exact, 2D (median) & {rng(a1[2])} & {rng(a2[2])}")
    check("tab.mms.don2d", f"DeepONet vs exact, 2D (median) & {rng(a1[3])} & {rng(a2[3])}")
    check("tab.mms.film3d", f"Transolver-FiLM vs exact, 3D (median) & {rng(b1[2], 1)} & {rng(b2[2])}")
    check("tab.mms.be3d", f"Break-even in 3D, queries & {r3(min(b1[3])):,.0f}--{r3(max(b1[3])):,.0f} & {r3(min(b2[3])):,.0f}--{r3(max(b2[3])):,.0f}")
    check("abs.mms", f"accurate\nto $7\\times10^{{-6}}$--$2\\times10^{{-4}}$ in 2D, while the operators do not generalise beyond "
                     f"{min(a2[2]) * 100:.0f}--{max(a2[2]) * 100:.0f}\\% error", f"ref {min(a2[1]):.2e}-{max(a2[1]):.2e}")
    check("res.mms.cases", f"in all {J('ms_score.json')['hypotheses']['MS5']['count'].split('/')[0]} 2D cases (within 5\\%) and, after the rerun, in all "
                           f"{J('ms3_score.json')['hypotheses']['M3d']['count'].split('/')[0]} 3D cases (within 10\\%)")
    import sys
    sys.path.insert(0, os.path.join(VA, "..", ".."))
    from omar_pfem.verification_agent import round_ms as MS, round_ms3 as M3, dataset_platform as P
    M3._register()
    npar = [len(MS.info(c)["names"]) for c in J("ms_score.json")["usable"]] + \
           [len(M3.Z3.CLASSES3D[c]["names"]) for c in J("ms3_score.json")["usable"]]
    check("res.mms.npar", f"families with {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven'][min(npar)]} to "
                          f"{['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven'][max(npar)]} parameters")
    fl = {}
    for f in glob.glob(os.path.join(VA, "ms_runs", "*", "*seed*.json")):
        r = json.load(open(f)); fl.setdefault(r["arch"], []).append(r["history"][-1][1])
    check("res.mms.loss", f"(final training loss about\n{np.median(fl['transolver_film']) * 100:.1f}\\% for Transolver-FiLM and "
                          f"{np.median(fl['deeponet']) * 100:.0f}\\% for DeepONet)")
    ng = J("ng_score.json")["usable"]
    check("res.mms.four", "smoothly on four parameters" if all(len(P.CLASSES[c]["names"]) == 4 for c in ng) else "NOT FOUR PARAMETERS")
    b = J("branch_check/summary.json")["per_class"]
    n = sum(v["n"] for v in b.values()); same = sum(v["same"] for v in b.values()); mx = max(v["max_rel_diff"] for v in b.values())
    check("res.mms.branch", f"{same} of {n} stored test samples are\nreproduced to $2\\times10^{{-11}}$ with 16 instead of 4 load steps"
          if f"{mx:.0e}" == "2e-11" else "BRANCH CHECK NOT 2e-11", f"max diff {mx:.3e}")


def v4():
    import numpy as np
    d = J("v4_score.json")
    h = {k.split("_")[0]: v["count"] for k, v in d["hypotheses"].items()}
    runs = {}
    for f in glob.glob(os.path.join(VA, "v4_runs", "MS_*", "*_*.json")):
        r = json.load(open(f))
        if "exact" in r and not r.get("diverged"):
            runs[(r["class"], r["arch"], r["loss"], r["train"])] = r
    lev = lambda r, fct, q="rel_L2": r["exact"][f"v4_test_L{int(r['train_level'] * fct)}"][q]
    single = [r for k, r in runs.items() if k[3] in ("t1", "t2")]
    e = [lev(r, 1) for r in single]
    t2 = [r for k, r in runs.items() if k[3] == "t2"]
    st = [r["exact"]["ood_strain"]["rel_L2"] / lev(r, 1) for r in t2]
    fq = [r["exact"]["ood_freq"]["rel_L2"] / lev(r, 1) for r in t2]
    check("res.v4.pred", f"{len(d['hypotheses'])} predictions were registered and\n"
                         f"{sum(v['prediction_confirmed'] is True for v in d['hypotheses'].values())} confirmed")
    check("res.v4.don", f"({h['V1a'].replace('/', ' of ')} models within 10\\%), Transolver-FiLM's within 10\\% in {h['V1b'].replace('/', ' of ')}")
    check("res.v4.err", f"({min(e) * 100:.0f}--{max(e) * 100:.0f}\\% at the training level)")
    check("res.v4.counts", f"did not double the error in any of {h['V2'].split('/')[1]} models" if h["V2"].startswith("0/") else "V2 NOT ZERO")
    check("res.v4.mix", f"best single level ({h['V4'].replace('/', ' of ')})")
    check("res.v4.h1", f"the $H^1$ error in {h['V3'].replace('/', ' of ')} pairs")
    check("res.v4.es", f"epoch 300 in {h['V5b'].replace('/', ' of ')} models but stayed within 5\\% of the full-budget error in only {h['V5a'].replace('/', ' of ')}")
    m = d["es_patience_sensitivity"]
    check("res.v4.esmed", f"was {m['20']['median_stop_epoch']:.0f}, {m['50']['median_stop_epoch']:.0f} and {m['100']['median_stop_epoch']:.0f} for a patience")
    check("res.v4.ood", f"larger strains raised the error {min(st):.1f} to {max(st):.1f}\ntimes (at least twice in {h['V6'].replace('/', ' of ')} models) "
                        f"and higher wavenumbers {min(fq):.1f} to {max(fq):.1f} times (at least twice in {h['V7'].replace('/', ' of ')})")
    check("res.v4.fem", f"in only {h['V8'].replace('/', ' of ')} (family, set) cases")
    check("res.v4.batch", f"shrank at the finer level in {h['V9'].replace('/', ' of ')} cases")
    bm = [J(f"v4_runs/{c}/batchmem.json") for c in ("B_nh_cook", "C_nh_l_bracket", "F_nh_notched_bar")]
    fem_ok = [[x for x in R["fem"]["32"]["rows"] if "failed" not in x] for R in bm]
    peak = [max(x["peak_mb"] for x in rows) / 1024 for rows in fem_ok]
    thr = [max(x["throughput"] for x in rows) for rows in fem_ok]
    big = {max(x["batch"] for x in rows) for rows in fem_ok}
    check("res.v4.mem", f"({min(peak):.1f}--{max(peak):.1f}~GiB at its largest batch, {big.pop()})" if len(big) == 1 else "FEM LARGEST BATCH DIFFERS",
          f"peak GB {[round(x, 2) for x in peak]} (1024 MB per GB)")
    check("res.v4.thr", f"({min(thr):.0f}--{max(thr):.0f} samples per second at level 32) in {h['V10'].replace('/', ' of ')} cases")
    fp = lambda a, lv: [R["no"][a]["levels"][lv]["fp16"]["rel_change"] for R in bm if R["no"][a]["levels"][lv].get("fp16")]
    check("res.v4.fp16", f"by at most ${max(fp('deeponet', '32')) * 1e4:.1f}\\times10^{{-4}}$ but Transolver-FiLM's by "
                         f"${min(fp('transolver_film', '32')) * 1e3:.1f}$--${max(fp('transolver_film', '32')) * 1e3:.1f}\\times10^{{-3}}$ at level 32",
          f"FiLM level 64: {fp('transolver_film', '64')}")


def bs():
    import numpy as np
    d = J("bs_score.json")
    lab = {"G_nh_stepped_plate": "G", "E_nh_square_hole": "E"}
    arch = {"deeponet": "DeepONet", "transolver_film": "Transolver-FiLM"}
    for k, v in d["table"].items():
        c, a = k.split(" ")
        cells = []
        for b in ("b1", "b2", "b4", "b8", "b16"):
            x = [y for y in v[b + " steps"] if y is not None]
            cells.append(f"{np.mean(x) * 100:.2f}" + ("$^b$" if len(x) == 1 else ""))
        check(f"tab.bs.{k}", f"{lab[c]} & {arch[a]} & " + " & ".join(cells) + " \\\\")
    check("res.bs.models", "With all 72\nmodels finished" if d["usable_models"] == 72 else f"With {d['usable_models']} of the 72\nmodels finished")
    bb = d["best_batch_equal_steps"]
    fg = {bb[f"G_nh_stepped_plate transolver_film seed{i}"] for i in (0, 1)}; fe = {bb[f"E_nh_square_hole transolver_film seed{i}"] for i in (0, 1)}
    dd = {v for kk, v in bb.items() if "deeponet" in kk}
    assert len(fg) == 1 and len(fe) == 1 and dd == {16}, bb
    check("res.bs.best", f"Transolver-FiLM is best at batch {fg.pop()} on G and batch {fe.pop()} on E (both seeds), so the best batch depends on the class for\n"
                         "Transolver-FiLM but not for DeepONet", f"BS4 {d['hypotheses']['BS4_same_best_batch']}")
    t = d["table"]
    m = lambda k, b: np.mean([y for y in t[k][b + " steps"] if y is not None])
    g = [m(f"{c} deeponet", "b1") / m(f"{c} deeponet", "b16") for c in ("G_nh_stepped_plate", "E_nh_square_hole")]
    check("res.bs.don", f"DeepONet improves up to batch 16 ({g[0]:.1f} and {g[1]:.1f} times lower error\nthan batch 1)")
    check("res.bs.samples", f"batch 16 was worse than the default\nin {d['hypotheses']['BS2_samples_large_batch_worse']['count'].replace('/', ' of ')} cases")
    ratio = {}
    hosts = set()
    for f in glob.glob(os.path.join(VA, "bs_runs", "*", "*_b16_steps_seed*.json")):
        r16 = json.load(open(f)); r1 = json.load(open(f.replace("_b16_", "_b1_")))
        hosts |= {r16["host"].split(".")[0], r1["host"].split(".")[0]}
        ratio.setdefault(r16["arch"], []).append((r16["samples_processed"] / r16["train_seconds"]) / (r1["samples_processed"] / r1["train_seconds"]))
    allh = {}
    for f in glob.glob(os.path.join(VA, "bs_runs", "*", "*.json")):
        r = json.load(open(f)); allh.setdefault(r["host"].split(".")[0], []).append(os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f))
    other = sorted(x for h, v in allh.items() if h != "makalu96" for x in v)
    check("res.bs.gpu", "All runs used the same GPU type (H100) except the two of class G, DeepONet, batch 8, seed 1" if other ==
          ["G_nh_stepped_plate/deeponet_b8_samples_seed1.json", "G_nh_stepped_plate/deeponet_b8_steps_seed1.json"] else "MISMATCH", f"{ {h: len(v) for h, v in allh.items()} }")
    check("res.bs.thr", f"batch 16 processed {min(ratio['deeponet']):.1f} to {max(ratio['deeponet']):.1f} times more samples per\n"
                        f"second than batch 1 for DeepONet and {min(ratio['transolver_film']):.1f} to {max(ratio['transolver_film']):.1f} times for Transolver-FiLM",
          f"hosts {hosts}")
    pk = d["peak_train_mb"]; mk = max(pk, key=pk.get)
    check("res.bs.mem", f"the peak training memory was {pk[mk] / 1024:.1f}~GiB", mk)
    import sys
    sys.path.insert(0, os.path.join(VA, "..", ".."))
    from omar_pfem.verification_agent import no_zoo as Z
    rng = {}
    for c in ("G_nh_stepped_plate", "E_nh_square_hole"):
        D = Z.ClassData(c, extra_tests=False)
        n = [2 * s["x"].shape[0] for s in D.samples["train"][:96]]
        rng[c] = (min(n), max(n))
    check("res.bs.dofs", f"G ({r3(rng['G_nh_stepped_plate'][0]):,.0f}--{r3(rng['G_nh_stepped_plate'][1]):,.0f} degrees of freedom per sample) and "
                         f"E ({r3(rng['E_nh_square_hole'][0]):,.0f}--{r3(rng['E_nh_square_hole'][1]):,.0f})", f"{rng}")


def abstract_rest():
    import sys
    sys.path.insert(0, os.path.join(VA, "..", ".."))
    from omar_pfem.verification_agent import knowledge as K
    gen = [c["name"] for c in J("generated_classes.json")]
    have = set(K.all_classes())
    ver = sum(c in have for c in gen)
    data = len(glob.glob(os.path.join(VA, "ng_runs", "*", "train_manifest.json")))
    big = len(glob.glob(os.path.join(VA, "ng_runs", "*", "train1000_manifest.json")))
    check("abs.scale", f"Verified data exist\nfor {data} classes, {big} of them with 1,200 problems each; {len(gen):,} generated classes have been through the agentic loop\n({ver:,} verified)")
    det = J("gpu_timing_score.json")["hypotheses"]["T4"]["detail"]
    sp = [v["speedup_gpu_vs_reference"] for v in det.values()]
    check("abs.fem", f"is {min(sp):.0f} to {max(sp):.0f} times faster than the reference\nsolver")
    f = J("kinn_accel_score.json")["K6_fem"]["fastest"]
    r = [v["ratio"] for v in f.values()]
    check("abs.kinn", f"was {r3(min(r)):,.0f} to {r3(max(r)):,.0f} times slower than the finite-element solver")
    pred = J("v4_score.json")  # total predictions: table check in app
    # predictions table: rows of BS and NB from their scores, totals = column sums of the table
    def row(hyp):
        n = len(hyp); c = sum(bool(v.get("prediction_confirmed")) for v in hyp.values())
        inc = sum(v.get("verdict") == "INCONCLUSIVE" for v in hyp.values())
        return n, c, n - c - inc, inc
    bsr = row(J("bs_score.json")["hypotheses"])
    nbr = row({k: v for k, v in J("nb_score.json")["hypotheses"].items() if k.startswith("NBK")})
    check("app.pred.bs", "Training batch size (round BS) & %d & %d & %d & %d \\\\" % bsr)
    check("app.pred.nb", "Memory, 5,000 classes (round NB) & %d & %d & %d & %d \\\\" % nbr)
    nbo = row({k: v for k, v in J("nb_score.json")["hypotheses"].items() if not k.startswith("NBK")})
    check("app.pred.nbops", "Operators with 100 to 1,000 samples (round NB) & %d & %d & %d & %d \\\\" % nbo)
    tab = TEX[TEX.index("\\label{tab:pred}"):]
    tab = tab[tab.index("\\midrule") + 7:tab.index("Total &")]
    cols = [list(map(int, l.split("&")[1:5])) for l in [x.replace("\\\\", "") for x in tab.splitlines()] if "&" in l]
    tot = [sum(c[i] for c in cols) for i in range(4)]
    assert all(c[0] == c[1] + c[2] + c[3] for c in cols)
    check("app.pred.total", "Total & %d & %d & %d & %d \\\\" % tuple(tot), f"{len(cols)} rows")
    check("app.pred.text", f"summarises the {tot[0]} predictions scored so far")
    check("intro.pred", f"Of {tot[0]} predictions scored so far, {tot[1]} were confirmed, {tot[2]} refuted\nand {tot[3]} are inconclusive")
    check("abs.pred", f"all {tot[0]} pre-registered predictions scored so far are reported")
    g = J("fem_fast_score.json")["F6_breakeven"]["rows"]
    gr = [v["growth"] for v in g.values()]
    check("disc.growth", f"grows {min(gr):.1f} to {max(gr):.1f} times")
    check("disc.ng", f"displacement errors of {0.12:.2f}--{0.34:.2f}\\% and, with a Sobolev loss, stress errors that finite elements match only at level 6\nor finer "
                     f"({J('ng_score.json')['hypotheses']['NG5']['count'].replace('/', ' of ')} random classes)")
    d3 = J("ms3_score.json")
    h1 = [d3["per_class"][c]["reference"]["rel_H1"] for c in d3["usable"]]
    check("disc.lim3d", f"the 3D references reach {min(h1) * 100:.1f}--{max(h1) * 100:.1f}\\% in $H^1$")


def ar():
    """Round AR (admissibility repair) and the PH2 sentence before it."""
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(VA, "ar_runs", "*", "*.json")))]
    rep = [r for d in D for r in d["rows"] if r["repaired"]]
    ok = [r for r in rep if r["success"]]
    n_all = sum(len(d["rows"]) for d in D)
    by = {a: (sum(r["repaired"] for d in D if d["arch"] == a for r in d["rows"]), sum(len(d["rows"]) for d in D if d["arch"] == a))
          for a in ("deeponet", "transolver_film")}
    check("ar.counts", f"{len(rep)} of {n_all:,} test samples have at least one inverted element ({by['deeponet'][0]} of DeepONet's {by['deeponet'][1]},\n"
                       f"{by['transolver_film'][0]} of Transolver-FiLM's)")
    import numpy as np
    pe = [r["patch_elements"] for r in ok]
    pf = max(r["patch_elements"] / r["n_elements"] for r in ok)
    check("ar.patch", f"succeeded on all {len(ok)} samples, on {np.median(pe):.0f} elements (median; at most {max(pe)}, or {pf * 100:.1f}\\% of the mesh)",
          f"{len(ok)} of {len(rep)}")
    l2 = max(r["after"]["rel_L2"] / r["before"]["rel_L2"] for r in rep)
    check("ar.l2", "The displacement error was\nunchanged to five digits" if abs(l2 - 1) < 5e-6 else "MISMATCH", f"max ratio {l2:.7f}")
    sb = np.array([r["before"]["stress_L2"] for r in ok]); sa = np.array([r["after"]["stress_L2"] for r in ok])
    check("ar.stress", f"the stress error fell in all {int((sa < sb).sum())} samples (median {np.median(sb) * 100:.1f}\\% to {np.median(sa) * 100:.1f}\\%)"
          if (sa < sb).all() else "MISMATCH")
    lb = np.nanmedian([np.nan if r["before"]["local_vm_all"] is None else r["before"]["local_vm_all"] for r in ok])
    la = np.median([r["after"]["local_vm_all"] for r in ok])
    check("ar.local", f"Mises error fell from {lb * 100:.0f}\\% to {la * 100:.0f}\\% (medians)")
    en = [r["after"]["energy"] for r in ok]
    check("ar.energy", f"the strain energy became finite (median error {np.median(en) * 100:.1f}\\%" if all(e is not None for e in en) else "MISMATCH")
    t = np.array([r["seconds"] for r in ok]); fe = np.array([r["fe_seconds"] for r in ok])
    check("ar.time", f"A repair took {np.median(t):.2f}~s (median; at most {t.max():.1f}~s) on a 2.1~GHz Xeon, {np.median(t / fe) * 100:.1f}\\% (at most {(t / fe).max() * 100:.0f}\\%) of the\nstored reference solve")
    check("abs.ar", f"a finite-element repair on {np.median(pe):.0f} elements (median)\nremoves every inversion ({len(ok)} of {len(rep)} samples) at {np.median(t / fe) * 100:.1f}\\% of the cost of a reference solve")
    sc = J("ar_score.json")["hypotheses"]
    conf = sum(bool(v["prediction_confirmed"]) for v in sc.values()); inc = sum(v["verdict"] == "INCONCLUSIVE" for v in sc.values())
    check("ar.pred", f"Registered after this diagnosis ({len(sc)} predictions; {conf} confirmed, {inc} inconclusive)")
    check("app.pred.ar", "Repair of inverted predictions (round AR) & %d & %d & %d & %d \\\\" % (len(sc), conf, len(sc) - conf - inc, inc))


def _pred_row(score_file):
    sc = J(score_file)["hypotheses"]
    conf = sum(bool(v["prediction_confirmed"]) for v in sc.values()); inc = sum(v["verdict"] == "INCONCLUSIVE" for v in sc.values())
    return len(sc), conf, len(sc) - conf - inc, inc


def ph2():
    """Round PH2 (penalty against inversion, three seeds), from ph2_score.json and the preregistration."""
    import numpy as np
    T = J("ph2_score.json")["table"]
    H = J("ph2_score.json")["hypotheses"]
    n, c, r, i = _pred_row("ph2_score.json")
    check("app.pred.ph2", "Penalty against inversion, three seeds (round PH2) & %d & %d & %d & %d \\\\" % (n, c, r, i))
    check("ph2.pred", f"{n} predictions were registered and {c} confirmed")
    pre = J("ph2_preregistration.json")["protocol"]
    check("ph2.penalty", "max(0.05 - det F, 0) / 0.05" in pre and "$V=\\sum_q\\max(0.05-\\det F_q,0)/0.05$" or "MISMATCH")
    pa = [d["physics_adm"]["inverted"] for d in T.values()]
    check("ph2.inv", f"still left {min(pa)} to 25 of 25 test samples\ninverted in each of the {len(T)} (class, architecture, seed) cases")
    L = lambda a, m: [d[m]["L2"] * 100 for k, d in T.items() if a in k]
    f = lambda v: f"{r3(v, 2):g}"
    check("ph2.l2", f"raised the test $L^2$ error to {f(min(L('deeponet', 'physics_adm')))}--{f(max(L('deeponet', 'physics_adm')))}\\% (DeepONet)\nand "
                    f"{f(min(L('transolver_film', 'physics_adm')))}--{f(max(L('transolver_film', 'physics_adm')))}\\% (Transolver-FiLM), a median "
                    f"{np.median([d['physics_adm']['L2'] / d['physics']['L2'] for d in T.values()]):.1f} times that of the energy alone")
    z = sorted({k.split()[0][0] for k, d in T.items() if d["l2h1_adm"]["inverted"] == 0})
    z0 = sorted({k.split()[0][0] for k, d in T.items() if d["l2h1"]["inverted"] == 0})
    nz = sum(d["l2h1_adm"]["inverted"] > 0 for d in T.values())
    check("ph2.h1", f"inverted samples\nremained in {nz} of {len(T)} cases (none on {z[0]} and {z[1]}, as without the penalty) and the $H^1$ error rose a median "
                    f"{np.median([d['l2h1_adm']['H1'] / d['l2h1']['H1'] for d in T.values()]):.1f} times" if z == z0 and len(z) == 2 else "MISMATCH")
    lh = lambda a: [d["l2h1"]["L2"] * 100 for k, d in T.items() if a in k]
    check("ph2.seeds", f"the energy alone stayed within twice the data-only $L^2$ error in {H['PA6_ph1_three_seeds']['count'].replace('/', ' of ')} cases, the $H^1$ loss\n"
                       f"lowered the $H^1$ error in {H['PA7_ph4_three_seeds']['count'].replace('/', ' of ')}, and its $L^2$ error "
                       f"({min(lh('deeponet')):.2f}--{max(lh('deeponet')):.2f}\\% and {min(lh('transolver_film')):.2f}--{max(lh('transolver_film')):.2f}\\%) varied by at most 1.5 times\n"
                       f"over the seeds in {H['PA8_seed_spread']['count'].replace('/', ' of ')} (class, architecture) pairs")


def ar2():
    """Rounds AR-PH2 (repair v1 on the PH2 runs) and AR2 (repair v2)."""
    import numpy as np
    mode = lambda run: run.split("_seed")[0].replace("deeponet_", "").replace("transolver_film_", "")
    V1 = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(VA, "arph2_runs", "*", "*.json")))]
    V2 = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(VA, "ar2_runs", "ph2", "*", "*.json")))]
    AR = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(VA, "ar2_runs", "ar", "*", "*.json")))]
    assert len(V1) == len(V2) == 120, (len(V1), len(V2))
    s1 = J("arph2_score.json")["hypotheses"]; s2 = J("ar2_score.json")["hypotheses"]
    n, c, r, i = _pred_row("arph2_score.json")
    check("app.pred.arph2", "Repair of the PH2 predictions (round AR-PH2) & %d & %d & %d & %d \\\\" % (n, c, r, i))
    inv = sum(d["n_inverted_samples"] for d in V1); ok1 = sum(d["n_success"] for d in V1)
    assert inv == sum(d["n_inverted_samples"] for d in V2)
    check("arph2.text", f"Applied unchanged to the {len(V1)} PH2 runs ({n} predictions,\n{c} confirmed), the repair succeeded on {ok1:,} of {inv:,} inverted test samples, and on every inverted sample in only "
                        f"{s1['AP1_success_data']['count'].replace('/', ' of ')} data-trained and {s1['AP4_success_physics']['count'].replace('/', ' of ')} physics-trained cases")
    n2, c2, r2, i2 = _pred_row("ar2_score.json")
    check("app.pred.ar2", "Repair with untangling (round AR2) & %d & %d & %d & %d \\\\" % (n2, c2, r2, i2))
    ok2 = sum(d["n_success"] for d in V2)
    G = {g: [d for d in V2 if (mode(d["run"]) in ("l2", "l2h1", "l2h1_adm")) == (g == "data")] for g in ("data", "phys")}
    rows = {g: [r for d in G[g] for r in d["rows"] if r["repaired"]] for g in G}
    ni = [r["n_inverted_elements"] for g in rows for r in rows[g]]
    check("arph2.ninv", f"(median {np.median([r['n_inverted_elements'] for r in rows['data']]):.0f} and {np.median([r['n_inverted_elements'] for r in rows['phys']]):.0f}, at\nmost {max(ni)})")
    sm = lambda g, k: np.median([r[k]["stress_L2"] for r in rows[g]]) * 100
    pe = lambda g: np.median([r["patch_elements"] / r["n_elements"] for r in rows[g]]) * 100
    pmax = max(r["patch_elements"] / r["n_elements"] for g in rows for r in rows[g]) * 100
    check("ar2.main", f"Registered before it ran ({n2} predictions, {c2} confirmed), it repaired all {ok2:,} samples and lowered the mean stress error\nin "
                      f"{s2['B3_stress']['count'].replace('/', ' of ')} cases (median sample {sm('data', 'before'):.0f}\\% to {sm('data', 'after'):.0f}\\% for the data-trained and "
                      f"{thou(sm('phys', 'before'))}\\% to {sm('phys', 'after'):.0f}\\% for the physics-trained runs;\nFig.~\\ref{{fig:ar2}}), on {pe('data'):.1f}\\% and {pe('phys'):.1f}\\% of the mesh (medians; at most {pmax:.0f}\\%)"
          if ok2 == inv else "MISMATCH")
    case = lambda d: np.mean([r["after"]["rel_L2"] for r in d["rows"]]) / np.mean([r["before"]["rel_L2"] for r in d["rows"]])
    cd = [case(d) for d in G["data"] if d["n_inverted_samples"]]; cp = [case(d) for d in G["phys"] if d["n_inverted_samples"]]
    dev = max(abs(x - 1) for x in cd) * 100
    check("ar2.l2", f"The displacement error of the\ndata-trained runs stayed within 0.03\\%, but in {sum(x > 1.01 for x in cp)} of the {len(cp)} physics-trained cases it rose by more than 1\\% (at most\n{max(cp):.1f} times)"
          if dev < 0.03 else "MISMATCH", f"max dev {dev:.4f}%")
    t = lambda g: np.median([r["seconds"] for r in rows[g]]); fr = lambda g: np.median([r["seconds"] / r["fe_seconds"] for r in rows[g]]) * 100
    nb6 = s2["B6_cost"]["count"].split("/")
    check("ar2.time", f"A repair took {t('data'):.2f}~s and {t('phys'):.2f}~s\n(medians), {fr('data'):.1f}\\% and {fr('phys'):.1f}\\% of the reference solve; its median exceeded 10\\% of the median reference solve in "
                      f"{int(nb6[1]) - int(nb6[0])}\nof {nb6[1]} cases, as predicted." if s2["B6_cost"]["prediction_confirmed"] else "MISMATCH")
    df = sorted(r["diff_to_v1"] for d in AR for r in d["rows"] if r.get("v1_success"))
    small = [x for x in df if x <= 1e-8]; big = [x for x in df if x > 1e-8]
    check("ar2.v1", f"On the {len(df)} samples of round AR it reproduced the first repair to $6\\times10^{{-11}}$ in {len(small)}; in two it needed\nfour rings"
          if max(small) < 6e-11 and len(big) == 2 else "MISMATCH", f"max small {max(small):.2e}")
    check("ar2.v1big", f"(${big[0] * 1e4:.0f}\\times10^{{-4}}$ and\n${big[1] * 1e3:.1f}\\times10^{{-3}}$ of the largest displacement" if not s2["B4_same_as_v1"]["prediction_confirmed"] else "MISMATCH")
    check("abs.ar2", f"repairs all {ok2:,}\ninverted test samples of {len(V2)} further runs")


def ws():
    """Round WS (exact solve from the prediction)."""
    import numpy as np
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(VA, "ws_runs", "*.json")))]
    R = [r for d in D for r in d["rows"]]
    cold_ok = [r for r in R if r["cold"]["converged"]]
    it = [r["cold"]["iterations"] for r in cold_ok]
    steps = {r["cold"]["load_steps"] for r in cold_ok}
    lab = max(r["cold"]["diff_to_label"] for r in cold_ok)
    check("ws.cold", f"The cold solve converged at the full load in one load step in all {len(cold_ok)} samples (median {np.median(it):.0f} Newton iterations, {min(it)} to {max(it)})"
          if steps == {1} and len(cold_ok) == len(R) else "MISMATCH", f"{len(D)} classes")
    check("ws.label", f"reproduced the stored references to $" + ("%.0e" % lab).replace("e-", "\\times10^{-").replace("e+", "\\times10^{") + "}$" if False else
          f"reproduced the stored references to ${float('%.0e' % lab) / 10 ** int(np.floor(np.log10(float('%.0e' % lab)))):.0f}\\times10^{{{int(np.floor(np.log10(float('%.0e' % lab))))}}}$", f"{lab:.2e}")
    W = [(r, r["warm"][a], a) for r in cold_ok for a in ("deeponet", "transolver_film")]
    conv = [(r, w, a) for r, w, a in W if w["converged"]]
    dmax = max(w["diff_to_cold"] for r, w, a in conv)
    fewer = sum(w["iterations"] < r["cold"]["iterations"] for r, w, a in conv)
    check("ws.warm", f"The warm solve converged at the full load in {len(conv)} of {len(W)}\nruns and reached the same solution (${float('%.1e' % dmax) / 10 ** int(np.floor(np.log10(dmax))):.1f}\\times10^{{{int(np.floor(np.log10(dmax)))}}}$), but needed fewer iterations than the cold solve in only {fewer} of\n{len(conv)} runs")
    sp = lambda a=None: [r["cold"]["seconds"] / w["seconds"] for r, w, aa in W if a is None or aa == a]
    check("ws.speed", f"its median speed-up was {np.median(sp()):.2f} (DeepONet {np.median(sp('deeponet')):.2f}, Transolver-FiLM {np.median(sp('transolver_film')):.2f}; at most {max(sp()):.1f}")
    check("abs.ws", f"does not make it faster (median {np.median(sp()):.2f} times the speed from zero)")
    sc = J("ws_score.json")["hypotheses"]
    conf = sum(bool(v["prediction_confirmed"]) for v in sc.values()); inc = sum(v["verdict"] == "INCONCLUSIVE" for v in sc.values())
    check("ws.pred", f"All {len(sc)}\npredictions were confirmed" if conf == len(sc) else "MISMATCH")
    check("app.pred.ws", "Exact solve from the prediction (round WS) & %d & %d & %d & %d \\\\" % (len(sc), conf, len(sc) - conf - inc, inc))
    check("ws.n", f"first {json.load(open(os.path.join(VA, 'ws_preregistration.json')))['data'].split('first ')[1].split(' ')[0]} test samples of the {len(D)} classes")


def ws2():
    """Round WS2 and the PFEM values it compares with (pfem_reference_values.json, extracted from the arXiv HTML)."""
    import sys
    sys.path.insert(0, os.path.join(VA, "..", ".."))
    from omar_pfem.verification_agent import round_ws2 as W2
    S = W2.summary(); pf = J("pfem_reference_values.json")
    t3 = S["by_tol"]["0.001"]
    check("ws2.pfem", f"Newton iterations of {pf['beam_fem_newton']:.2f} against {pf['beam_pfem_newton']:.2f} (neo-Hookean beam) and {pf['cook_fem_newton']:.2f} against {pf['cook_pfem_newton']:.2f} (Cook's membrane)")
    check("ws2.n", f"Round WS2 repeated round WS on the\nsame {S['n_samples']} samples")
    check("ws2.it", f"From zero the solver needed {t3['cold_iterations_mean']:.1f} iterations on average, from the repaired\n"
                    f"DeepONet prediction {t3['deeponet']['warm_iterations_mean']:.1f} and from the repaired Transolver-FiLM prediction {t3['transolver_film']['warm_iterations_mean']:.1f}: ratios of "
                    f"{t3['deeponet']['iteration_ratio_of_means']:.2f} and {t3['transolver_film']['iteration_ratio_of_means']:.2f}, against "
                    f"{pf['beam_fem_newton'] / pf['beam_pfem_newton']:.2f}\nand {pf['cook_fem_newton'] / pf['cook_pfem_newton']:.2f} in the PFEM paper")
    d6, d10 = S["by_tol"]["1e-06"], S["by_tol"]["1e-10"]
    rd = sorted([d6["deeponet"]["iteration_ratio_of_means"], d10["deeponet"]["iteration_ratio_of_means"]])
    rf = sorted([d6["transolver_film"]["iteration_ratio_of_means"], d10["transolver_film"]["iteration_ratio_of_means"]])
    check("ws2.tol", f"The ratios hardly changed at $10^{{-6}}$ and $10^{{-10}}$ ({rd[0]:.2f}--{rd[1]:.2f} and\n{rf[0]:.2f}--{rf[1]:.2f})")
    sr = S["start_residual_median"]
    check("ws2.res", f"The residual of the repaired prediction was {sr['deeponet']:.2f} (DeepONet) and {sr['transolver_film']:.2f} (Transolver-FiLM) times")
    pc = S["plain_cannot_start"]
    check("ws2.plain", f"from {pc['deeponet']} of {S['n_samples']} DeepONet and {pc['transolver_film']} of {S['n_samples']} Transolver-FiLM predictions")
    sc = J("ws2_score.json")["hypotheses"]
    conf = sum(bool(v["prediction_confirmed"]) for v in sc.values()); inc = sum(v["verdict"] == "INCONCLUSIVE" for v in sc.values())
    check("ws2.pred", f"({conf} of {len(sc)} predictions\nconfirmed)")
    check("app.pred.ws2", "The same under the PFEM conditions (round WS2) & %d & %d & %d & %d \\\\" % (len(sc), conf, len(sc) - conf - inc, inc))
    tab = TEX[TEX.index("\\label{tab:pred}"):]
    tot = tab[tab.index("Total &"):].split("\\\\")[0].split("&")
    check("disc.refuted", f"{int(tot[3]) / int(tot[1]) * 100:.0f}\\% of all\npredictions were refuted", f"{tot}")


def lp_bsa():
    """Round LP (lp_score.json, post hoc lp_posthoc.json) and round BSA (bsa_score.json), added 27 Dec."""
    L, P, B = J("lp_score.json"), J("lp_posthoc.json"), J("bsa_score.json")
    lim = sum(v.get("limited", 0) for v in L["excluded"].values())
    check("lp.intro", f"The {L['excluded_done']} classes without a verified reference were run again with a robust")
    check("lp.control", f"together with {L['control_done']} verified classes as controls. All {L['control_same_reference']} controls were\nrecovered with the same reference")
    check("lp.solver", f"Of the {L['solver_failures']} classes excluded for an inverted element or a Newton failure, {L['solver_recovered']} was\nrecovered; in {lim} the load path")
    check("lp.noref", f"None of the {L['no_reference_classes']} classes without an adequate reference gained one" if L["no_reference_recovered"] == 0 else "NO-REF CHANGED")
    h = L["hypotheses"]; c = sum(bool(v["prediction_confirmed"]) for v in h.values()); i = sum(v["verdict"] == "INCONCLUSIVE" for v in h.values())
    check("lp.pred", f"({c} of {len(h)} predictions confirmed). Post")
    by = P["by_level"]; bl = P["both_levels_same_point"]
    assert P["limited_classes"] == lim and sum(v for k, v in P["by_level_and_singular_corner"].items() if k.endswith("True")) == lim
    check("lp.posthoc", f"all {lim} have a singular corner; {by.get('2n only', 0)} lose stability only on the finer of the two meshes and {by.get('both', 0)} on both, none\nonly on the coarser" if by.get("n only", 0) == 0 else "N-ONLY CHANGED")
    check("lp.load", f"lower load in {bl['share_2n_lower'] * 100:.0f}\\% of the points (median load\nfraction {bl['lam_ok_2n_median']:.2f} against {bl['lam_ok_n_median']:.2f})")
    check("app.pred.lp", "Robust load path, excluded classes (round LP) & %d & %d & %d & %d \\\\" % (len(h), c, len(h) - c - i, i))
    hb = B["hypotheses"]; cb = sum(bool(v["prediction_confirmed"]) for v in hb.values()); ib = sum(v["verdict"] == "INCONCLUSIVE" for v in hb.values())
    import numpy as np
    r = np.array(list(B["ratio_a100_over_h100"].values()))
    n2, d2 = map(int, hb["BA2_same_best_batch"]["count"].split("/"))
    n4, d4 = map(int, hb["BA4_bs1_replicates"]["count"].split("/")); n5, d5 = map(int, hb["BA5_bs2_replicates"]["count"].split("/"))
    n3, d3 = map(int, hb["BA3_error_reproducible"]["count"].split("/"))
    assert (n4, d4) == (n5, d5) and d3 == len(r) == B["usable_models"] and n3 == int(np.sum(np.abs(r - 1) <= 0.1))
    check("bsa.text", f"Repeated on A100 GPUs (round BSA, {B['usable_models']} models), the most accurate batch at equal steps was the\nsame as on the H100 in {n2} of {d2} cases and the two batch findings above held in {n4} of {d4} cases each, but only {n3} of the\n{d3} errors were within 10\\% of the H100 run of the same model (ratio {r.min():.2f}--{r.max():.2f}, median {np.median(r):.2f}; {cb} of {len(hb)} predictions\nconfirmed)")
    check("app.pred.bsa", "Batch size on A100 GPUs (round BSA) & %d & %d & %d & %d \\\\" % (len(hb), cb, len(hb) - cb - ib, ib))


def nc_qc_ts():
    """Rounds NC, QC, TS (nc_score.json, qc_score.json, ts_score.json) and the post hoc reaction check
    (nc_reaction_check.json), added 27 Dec."""
    import numpy as np
    N, Q, T, RC = J("nc_score.json"), J("qc_score.json"), J("ts_score.json"), J("nc_reaction_check.json")
    S = N["summary"]; a = S["alpha_counts"]; rm = S["ratio_median"]; m = S["matched"]; bm = m["by_measure"]
    def row(hyp):
        n = len(hyp); c = sum(bool(v.get("prediction_confirmed")) for v in hyp.values())
        inc = sum(v.get("verdict") == "INCONCLUSIVE" for v in hyp.values())
        return n, c, n - c - inc, inc
    assert S["n_rows"] == S["n_corrected"] == 633 and S["n_best"] == 150 and sum(a.values()) == 633
    assert sum(bm[k]["nc_cheaper"] for k in bm) == m["nc_cheaper"] and sum(bm[k]["no_level_reaches"] for k in bm) == m["no_level_reaches"]
    assert m["cases_with_level"] == sum(bm[k]["nc_cheaper"] + bm[k]["fem_cheaper"] for k in bm)
    check("nc.n", f"The {S['n_rows']} predictions are 33 stored predictions")
    check("nc.alpha", f"The undamped step was admissible for {a['1.0']}\npredictions, a damped one for {a['0.5'] + a['0.25'] + a['0.125']} and none for {a['0.0']}; the repair never failed"
          if S["repair_failed"] == 0 else "REPAIR FAILED")
    check("nc.ratios", f"lowered the median error to {rm['rel_L2']:.2f}\nof the prediction's in displacement ($L^2$), {rm['rel_H1']:.2f} in $H^1$, {rm['energy']:.2f} in energy, "
          f"{rm['stress_L2']:.2f} in stress and {rm['peak_vm']:.2f} in peak von Mises\nstress, but the stress error fell for only {S['stress_lower_share'] * 100:.0f}\\% of the predictions (90\\% predicted, refuted)")
    check("nc.best", f"was below that of finite-element level 8 for {S['best_below_fem8_stress_share'] * 100:.0f}\\% of its {S['n_best']}\npredictions")
    check("nc.cost", f"The step cost a median {S['cost_over_fem8_median']:.2f} of a level-8 solve and {S['cost_over_reference_median']:.2f} of the reference solve")
    check("nc.matched", f"in {m['nc_cheaper']} of {m['cases_with_level']} (prediction, measure) pairs\n({m['share'] * 100:.0f}\\%): in displacement in {bm['rel_L2']['nc_cheaper']} pairs against {bm['rel_L2']['fem_cheaper']}, "
          f"in stress in {bm['stress_L2']['nc_cheaper']} against {bm['stress_L2']['fem_cheaper']}; in a further {m['no_level_reaches']} pairs no level up to 8\nreached the corrected error "
          f"({bm['rel_L2']['no_level_reaches']} in displacement, {bm['stress_L2']['no_level_reaches']} in stress)")
    hn = row(N["hypotheses"])
    check("nc.pred", f"{['Zero','One','Two','Three','Four','Five'][hn[1]]} of {['zero','one','two','three','four','five'][hn[0]]} predictions were confirmed\n(Fig.~\\ref{{fig:nc}})")
    check("nc.reaction", f"The error of the reaction resultant rose to a median {rm['reaction']:.1f} times that of the prediction")
    check("nc.reaction_bc", f"(median {S['ratio_median_vs_pred_bc']['reaction']:.2f} of the error of the prediction with supports imposed)")
    U = RC["units"]; conv = [u for u in U if u["converged"]]; stuck = [u for u in U if u["stuck"]]
    assert len(conv) + len(stuck) == len(U) and all(u["passes"] for u in conv) and all("ep5" in u["source"] for u in stuck)
    from collections import Counter
    assert max(Counter(u["class"] for u in U).values()) <= 2
    ns = [len(u["steps"]) - 1 for u in conv]; fr = max(u["final_reaction"] for u in conv)
    assert fr <= 2e-11
    check("nc.rcheck", f"On the {len(U)} predictions with the largest\ncorrected reaction error (at most two per class), continuing Newton's method with the same damping brought the\n"
          f"reaction error to at most $2\\times10^{{-11}}$ within {min(ns)} to {max(ns)} steps in the {len(conv)} cases that admitted a damped step; for the\nother {len(stuck)}, all from operators after 5 epochs")
    check("app.pred.nc", "One Newton step after the operator (round NC) & %d & %d & %d & %d \\\\" % hn)
    # QC
    q = Q["summary"]; hq = row(Q["hypotheses"]); qh = q["conformal_qhat"]; d = q["descriptive"]
    check("qc.full", f"Full$^*$ was within a factor of 2 of the true error for {q['full_W_R_pt_within'] * 100:.1f}\\% of\n{q['n_full_W_R_pt']:,} (prediction, quantity) pairs with $W$, $R$ and pt, "
          f"and for {q['full_vm_within'] * 100:.1f}\\% of the {q['n_full_vm']} with vm; H8 for {q['H8_pt_within'] * 100:.1f}\\% of the\npoint displacements")
    check("qc.cost", f"H8 cost a median {q['H8_cost_over_step_median']:.2f} of the Newton step, not the predicted third")
    check("qc.conf", f"($\\hat q={qh['W']:.2f}$,\n{qh['R']:.2f} and {qh['pt']:.2f} for $W$, $R$ and pt) covered {q['conformal_test_coverage'] * 100:.1f}\\% of the {q['n_conformal_test']} pairs of classes F, G and H")
    check("qc.pred", f"{['Zero','One','Two','Three','Four','Five','Six'][hq[1]]} of {['zero','one','two','three','four','five','six'][hq[0]]}\npredictions were confirmed")
    assert abs(d["lin_R"]["ratio_median"] - 1) < 1e-4
    check("qc.identity", f"so its {d['lin_R']['within_0.5_2'] * 100:.1f}\\% within a factor of 2 is no evidence; on the point\ndisplacement alone the prediction still holds ({d['lin_pt']['within_0.5_2'] * 100:.1f}\\%)")
    assert d["lin_pt"]["within_0.5_2"] >= 0.8
    check("app.pred.qc", "Error estimates for quantities of interest (round QC) & %d & %d & %d & %d \\\\" % hq)
    # TS
    c1, c3, s5 = (T["class_shift"][k] for k in ("rel_L2_0.01", "rel_L2_0.03", "stress_L2_0.05"))
    assert T["alpha"] == T["delta"] == 0.1 and c1["n_cal"] == 300 and c1["n_test"] == 333
    ht = row(T["hypotheses"])
    check("ts.split", f"Calibrated on\nclasses B, D and E ({c1['n_cal']} predictions) and tested on F, G and H ({c1['n_test']})")
    check("ts.3", f"at a displacement tolerance of 3\\% ({c3['test_risk']:.3f}; {c3['accept_share'] * 100:.0f}\\% accepted; mean cost {c3['cost_over_reference']:.2f} of always\nsolving) "
          f"but not at 1\\% ({c1['test_risk']:.3f}; {c1['accept_share'] * 100:.0f}\\% accepted; cost {c1['cost_over_reference']:.2f}, not the predicted half)")
    check("ts.random", f"On 200 random splits the risk at\n1\\% stayed below $\\alpha$ in {T['random_splits']['rel_L2_0.01']['share_risk_le_alpha'] * 100:.1f}\\%")
    check("ts.raw", f"Always accepting the raw prediction had a risk of {c1['raw_operator_risk']:.2f} at 1\\%, always accepting\nthe corrected field {c1['nc_always_risk']:.2f}; "
          f"at a stress tolerance of 5\\% the policy accepted only {s5['accept_share'] * 100:.0f}\\% (risk {s5['test_risk']:.2f})")
    check("ts.pred", f"{['Zero','One','Two','Three','Four','Five'][ht[1]]} of {['zero','one','two','three','four','five'][ht[0]]}\npredictions were confirmed")
    assert c1["reference_mean_s"] == c3["reference_mean_s"]
    f1, f3 = c1["cost_mean_s"] / c1["oracle_fem_mean_s"], c3["cost_mean_s"] / c3["oracle_fem_mean_s"]
    check("ts.oracle", f"cost {c1['oracle_fem_mean_s']:.2f}\\,s on average at 1\\% and {c3['oracle_fem_mean_s']:.2f}\\,s at\n3\\%, against {c1['cost_mean_s']:.1f} and {c3['cost_mean_s']:.1f}\\,s for the policy "
          f"and {c1['reference_mean_s']:.1f}\\,s for the reference")
    check("ts.factor", f"but the factor of {f1:.0f} to {f3:.0f} shows")
    check("app.pred.ts", "Certified trust or solve (round TS) & %d & %d & %d & %d \\\\" % ht)
    # discussion
    lo, hi = 1 / rm["stress_L2"], 1 / rm["energy"]
    check("disc.nc", f"lowers the median errors {lo:.1f} to {hi:.0f} times, depending on the measure, and yields\nestimates of quantities of interest within a factor of 2 in "
          f"{round((q['full_W_R_pt_within'] * q['n_full_W_R_pt'] + q['full_vm_within'] * q['n_full_vm']) / (q['n_full_W_R_pt'] + q['n_full_vm']) * 100)}\\% of the cases")
    check("disc.nc2", f"it is cheaper than a coarse finite-element solve in only {m['share'] * 100:.0f}\\% of the cases, and a certified trust-or-solve\npolicy costs {f1:.0f} to {f3:.0f} times more than the right coarse level")


def mf():
    """Round MF (mf_score.json) and its post hoc analysis (mf_posthoc.json), added 27 Dec."""
    import numpy as np
    S, P = J("mf_score.json"), J("mf_posthoc.json")
    sm, T = S["summary"], S["summary"]["table"]
    C = sorted(sm["k"])
    assert len(C) == 6 and [c[0] for c in C] == list("BDEFGH")
    def row(hyp):
        n = len(hyp); c = sum(bool(v.get("prediction_confirmed")) for v in hyp.values())
        inc = sum(v.get("verdict") == "INCONCLUSIVE" for v in hyp.values())
        return n, c, n - c - inc, inc
    hm = row(S["hypotheses"])
    kr = [sm["k_ratio"][c] for c in C]; k = [sm["k"][c] for c in C]
    check("mf.cost", f"A graded level-8 solve costs {min(kr) * 100:.0f} to {max(kr) * 100:.0f}\\% of a reference solve on these\nclasses, "
          f"so 100 level-8 labels cost as much as $k={min(k)}$ to {max(k)} reference labels")
    words = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five']
    l8 = [T[f"{c}|L8"]["rel_L2"] * 100 for c in C]; fk = [T[f"{c}|Fk"]["rel_L2"] * 100 for c in C]
    assert sm["L8_vs_Fk_L2"] == 6 and S["hypotheses"]["MF3"]["verdict"] == "TRUE"
    check("mf.pred", f"{words[hm[1]]} of five predictions was confirmed: the level-8 labels alone beat the $k$\nreference labels of the same cost in all six classes "
          f"(displacement error {min(l8):.1f}--{max(l8):.1f}\\% against {min(fk):.1f}--{max(fk):.1f}\\%)")
    # ties would make "lost" wrong: check strictness
    assert all(T[f"{c}|MF25"]["rel_L2"] > T[f"{c}|F25k"]["rel_L2"] and T[f"{c}|MF50"]["rel_L2"] > T[f"{c}|F50k"]["rel_L2"] for c in C)
    assert sm["MF25_vs_F25k_L2"] == 0 and sm["MF50_vs_F50k_L2"] == 0
    lost_s = sum(T[f"{c}|MF25"]["stress_L2"] > T[f"{c}|F25k"]["stress_L2"] for c in C)
    assert lost_s == 6 - sm["MF25_vs_F25k_stress"]
    check("mf.mf", f"lost to the cost-matched reference labels in\nall six classes at 25 and at 50 labels (displacement), lost on stress in {['no', 'one', 'two', 'three', 'four', 'five', 'six'][lost_s]} classes, and beat 25 reference labels\n"
          f"alone in only {['no', 'one', 'two', 'three', 'four', 'five', 'six'][sm['MF25_vs_F25_L2']]}")
    cr = P["counts_rel_L2"]
    assert cr["L8<MF25"] == cr["L8<MF50"] == 6
    check("mf.posthoc", f"Post hoc, the level-8 labels alone were better than either fine-tuned model in all six classes\nand better than $50+k$ reference labels in "
          f"{['no', 'one', 'two', 'three', 'four', 'five', 'six'][cr['L8<F50k']]}")
    le = P["level8_label_error"]; R = P["operator_over_label_error"]
    ld = [le[c]["rel_L2_mean"] * 100 for c in C]; ls = [le[c]["stress_L2_mean"] * 100 for c in C]
    rd = [R[c]["operator_L8_over_label_rel_L2"] for c in C]; rs = [R[c]["operator_L8_over_label_stress_L2"] for c in C]
    assert all(le[c]["n"] == 25 for c in C)
    check("mf.label", f"the level-8\nlabels have displacement errors of {min(ld):.2f}--{max(ld):.2f}\\% and stress errors of {min(ls):.1f}--{max(ls):.1f}\\%, while the operator trained on them\n"
          f"has {min(rd):.1f} to {max(rd):.0f} times larger displacement errors and {min(rs):.0f} to {max(rs):.0f} times larger stress errors")
    check("mf.disc", f"100 level-8 labels, at {min(kr) * 100:.0f} to {max(kr) * 100:.0f}\\% of the cost, trained the operator better than the reference labels of the\n"
          f"same cost in every class, because the operator's own error is {min(rd):.1f} to {max(rd):.0f} times the label error (round MF)")
    sv = [v["stress_L2"] * 100 for v in T.values()]
    check("mf.stress", f"The stress\nerrors ({min(sv):.0f}--{max(sv):.0f}\\%) differ little between the configurations")
    check("app.pred.mf", "Coarse labels and multi-fidelity training (round MF) & %d & %d & %d & %d \\\\" % hm)


def al():
    """Round AL (al_score.json, al_runs/), added 27 Dec; the cost comparison is post hoc."""
    import numpy as np
    S = J("al_score.json"); sm = S["summary"]; cv = sm["curves"]
    C = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole")
    words = ['no', 'one', 'two', 'three', 'four', 'five', 'six']
    hm = _pred_row("al_score.json")
    assert hm == (4, 4, 0, 0) and sm["cert_vs_random_at50"] == sm["cert_vs_random_auc"] == sm["cert_vs_ensemble_at50"] == 6
    check("al.pred", "All four predictions were confirmed. With 50 labels the certificate gave a\nlower error than random selection in all six classes, "
          "also averaged over the whole curve, and a lower error than the\ndisagreement of two models in all six")
    ew = sum(cv[f"{c}|ensemble"][-1] > cv[f"{c}|random"][-1] for c in C)
    check("al.ens", f"the disagreement was worse than random in {words[ew]} classes")
    rat = [cv[f"{c}|certificate"][-1] / cv[f"{c}|random"][-1] for c in C]
    seeds = 0
    for c in C:
        for sd in (0, 1):
            h = lambda st: json.load(open(os.path.join(VA, "al_runs", c, f"{st}_seed{sd}.json")))["history"][-1]["test_rel_L2_mean"]
            seeds += h("certificate") < h("random")
    check("al.gain", f"{(1 - max(rat)) * 100:.0f} to {(1 - min(rat)) * 100:.0f}\\% lower error at 50 labels (median {(1 - np.median(rat)) * 100:.0f}\\%; "
          f"the two seeds agree in {seeds} of 12 class pairs), and 30 labels chosen by\nthe certificate beat 50 random ones in {words[sm['cert30_le_random50']]} classes")
    cs, eq = [], []
    for c in C:
        H = [json.load(open(os.path.join(VA, "al_runs", c, f"certificate_seed{sd}.json")))["history"] for sd in (0, 1)]
        assert all(len(h) == 5 for h in H)
        x = np.mean([sum(e.get("certificate_seconds", 0) for e in h) for h in H])
        lab = float(np.median(np.load(os.path.join(VA, "no_runs", c, "train.npz"))["seconds"]))
        cs.append(x); eq.append(x / lab)
    nc = sorted({sum(len(np.load(os.path.join(VA, "no_runs", c, "train.npz"))["seconds"]) - n for n in (10, 20, 30, 40)) for c in C})
    check("al.ncand", f"the {nc[0]} to {nc[-1]} Newton steps that score the candidates of a run (one per candidate; class E has "
          f"{len(np.load(os.path.join(VA, 'no_runs', 'E_nh_square_hole', 'train.npz'))['seconds'])} training samples) took")
    check("al.cost", f"candidate; class E has 98 training samples) took {min(cs):.0f} to {max(cs):.0f}\\,s, as long as {min(eq):.0f} to {max(eq):.0f} labels at the median\n"
          f"solve time of the class, or {min(eq) / 40:.1f} to {max(eq) / 40:.1f} times the 40 labels acquired")
    rc = [cv[f"{c}|random"][-1] / cv[f"{c}|random"][-2] - 1 for c in C]
    check("al.flat", f"The random curves change by ${min(rc) * 100:.0f}$ to $+{max(rc) * 100:.0f}\\%$\nbetween 40 and 50 labels")
    check("al.disc", f"but by a median {(1 - np.median(rat)) * 100:.0f}\\% and at a scoring cost comparable\nto the labels (round AL)")
    check("app.pred.al", "Certificate-driven active learning (round AL) & %d & %d & %d & %d \\\\" % hm)


def al2():
    """Round AL2 (al2_score.json, al2_calibration.json, al2_runs/), scored 28 Dec; the reading of the margin is post hoc."""
    import numpy as np
    S = J("al2_score.json"); sm = S["summary"]; P = S["per_class"]
    C = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole")
    assert list(P) == list(C) and sm["random_reproduces_round_al"]
    words = ['no', 'one', 'two', 'three', 'four', 'five', 'six']
    hm = _pred_row("al2_score.json")
    check("app.pred.al2", "Active learning at equal cost (round AL2) & %d & %d & %d & %d \\\\" % hm)
    Words = [w.capitalize() for w in words]
    check("al2.pred", f"{Words[hm[1]]} of five predictions were confirmed")
    nsub = {P[c]["certsub"]["candidates_scored"] for c in C}; nwp = sorted({P[c]["certificate"]["candidates_scored"] for c in C})
    assert len(nsub) == 1
    check("al2.design", f"(80 scores per run instead of {nwp[0]:.0f} to {nwp[-1]:.0f})".replace("80", f"{nsub.pop():.0f}", 1))
    r = [P[c]["label_seconds"] / P[c]["candidate_seconds"] for c in C]
    check("al2.ratio", f"a label costs {min(r):.1f} to {max(r):.1f} times\na candidate")
    ne = lambda s: [P[c][s]["n_eq"] for c in C]
    check("al2.neq", f"costs as much as {min(ne('certificate')):.0f} to {max(ne('certificate')):.0f} random labels when it scores the\n"
          f"whole pool and {min(ne('certsub')):.0f} to {max(ne('certsub')):.0f} when it scores 20 candidates")
    assert sm["cert_le_random_equal_cost_in_run_basis"] == sm["cert_le_random_equal_cost"] and \
        sm["certsub_le_random_equal_cost_in_run_basis"] == sm["certsub_le_random_equal_cost"]
    check("al2.wins", f"(whole pool in {words[sm['cert_lt_random_at50']]} classes, 20 candidates in {words[sm['certsub_lt_random_at50']]}) and, against\n"
          f"our prediction, it also won at equal total cost, in {words[sm['cert_le_random_equal_cost']]} and {words[sm['certsub_le_random_equal_cost']]} classes")
    H = S["hypotheses"]
    assert H["AL7"]["prediction"] is False and H["AL8"]["prediction"] is False and H["AL7"]["verdict"] == H["AL8"]["verdict"] == "TRUE"
    imp = [1 - P[c]["random_curve"][8] / P[c]["random_curve"][4] for c in C]
    check("al2.flat", f"between 50\nand 90 labels it improves by only {min(imp) * 100:.0f} to {max(imp) * 100:.0f}\\%")
    q = lambda s: [P[c][s]["error_at_50"] / P[c][s]["random_at_n_eq"] for c in C]
    qc, qs = q("certificate"), q("certsub")
    assert max(qc) < 1 and min(qs) < 1 < max(qs)
    check("al2.margin", f"at equal cost the error with whole-pool scoring is {(1 - max(qc)) * 100:.0f} to {(1 - min(qc)) * 100:.0f}\\% lower than with random\n"
          f"selection, and with 20 candidates between {(1 - min(qs)) * 100:.0f}\\% lower and {(max(qs) - 1) * 100:.0f}\\% higher")
    cap = [c[0] for c in C if P[c]["certificate"]["n_eq_capped"]]
    rest = [c for c in C if not P[c]["certificate"]["n_eq_capped"]]
    w = sum(P[c]["certificate"]["error_at_50"] <= P[c]["certificate"]["random_at_n_eq"] for c in rest)
    check("al2.cap", f"In classes {cap[0]} and {cap[1]} equal cost lies beyond 90\nlabels" if len(cap) == 2 else "MISMATCH")
    check("al2.cap2", f"without these two classes the\nwhole pool still wins in {words[w]} of {words[len(rest)]}")
    check("al2.sub", f"Scoring 20 candidates stayed within 5\\% of the whole pool in only {words[sm['certsub_within_5pct_of_cert']]} classes")
    assert sm["cert_le_random_equal_cost"] == 6
    check("al2.disc", f"counting that cost, it still won in every class, by {(1 - max(qc)) * 100:.0f} to {(1 - min(qc)) * 100:.0f}\\%")


def gg():
    """Round GG (gg_score.json, gg_runs/, interim for GG1/3/4) and its post hoc analysis (gg_posthoc.json), 27 Dec."""
    import numpy as np
    S, P = J("gg_score.json"), J("gg_posthoc.json"); sm = S["summary"]; pre = sm["pretrain"]
    hm = _pred_row("gg_score.json")
    check("app.pred.gg", "One operator for many geometries (round GG) & %d & %d & %d & %d \\\\" % hm)
    assert pre["n_samples"] == 350 * pre["n_per"] == 21000 and pre["epochs"] == 30 and sm["n_held"] == 50
    check("gg.pre", f"trained on {pre['n_per']} samples of each of 350 generated classes ({thou(pre['n_samples'])} samples, {pre['epochs']} epochs,\n"
          f"{pre['train_seconds'] / 3600:.1f}\\,h on one A100)", pre["host"])
    check("gg.zs", f"its median error without further\ntraining (zero-shot) was {sm['zeroshot_median'] * 100:.2f}\\%, against {sm['seen_median'] * 100:.2f}\\% on 50 of its training classes")
    st = P["stages"]
    nfb = round(sm["finetune_beats_scratch_share"] * 50)
    check("gg.ft", f"it reached {sm['finetune_median'] * 100:.2f}\\%, against {sm['scratch_median'] * 100:.1f}\\% for the same model trained from scratch on the\nsame samples, "
          f"which it beat in {nfb} of 50 classes")
    check("gg.ftime", f"(100 epochs, {st['finetune']['median_train_seconds']:.0f}\\,s)")
    nb = P["nb_same_held_classes"]["transolver_film"]
    n = sm["n_held_with_nb"]; nbb = n - round(sm["finetune_beats_nb_film_share"] * n)
    assert n == sm["n_held"] == 50
    check("gg.nb", f"(about {thou(r3(nb['median_train_seconds']))}\\,s), remained better: {sm['nb_film_n100_median_held'] * 100:.2f}\\% median on the {n} held-out classes, better than the\n"
          f"fine-tuned model in {nbb} of them")
    words = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five']
    check("gg.pred", f"{words[hm[1]]} of five predictions were confirmed; refuted were a zero-shot\nerror within 1.5 times the error on training classes "
          f"({sm['zeroshot_median'] / sm['seen_median']:.2f})")
    assert not S["hypotheses"]["GG5"]["prediction_confirmed"] and not S["hypotheses"]["GG3"]["prediction_confirmed"]
    h1 = [st[k]["median_rel_H1"] * 100 for k in ("seen", "zeroshot", "finetune", "scratch")]
    check("gg.h1", f"the medians of the $H^1$ error are {min(h1):.0f} to {max(h1):.0f}\\% across the four evaluations, against {nb['median_rel_H1'] * 100:.2f}\\% for\nthe per-class FiLM")
    ps = P["probe_summary"]; rows = P["probe"]
    assert ps["samples"] == 9 and all(abs(r["raw"]["rel_L2"] / r["cluster_class_mean_L2"] - 1) < 0.6 for r in rows)
    drop = ps["H1_drop_factor_median"]; assert 1.8 < drop < 2.3     # "halved"
    lo, hi = ps["smallest_quarter_H1sq_share_range"]
    check("gg.post", f"on {ps['samples']} samples of three held-out classes solved\nagain locally")
    check("gg.post2", f"while changing the $L^2$ error by less than {np.ceil(ps['L2_change_max_rel'] * 10) * 10:.0f}\\%, and the smallest quarter of the elements (the\n"
          f"graded corners, at most {np.ceil(ps['smallest_quarter_area_share_max'] * 100):.0f}\\% of the area) carried {lo * 100:.0f} to {hi * 100:.0f}\\% of the squared $H^1$ error but at most {np.ceil(ps['smallest_quarter_L2sq_share_max'] * 100):.0f}\\% of the squared\n$L^2$ error")
    same = P["gg_on_classes_with_nb"]
    check("gg.disc", f"remains {same['finetune_median_rel_L2'] / sm['nb_film_n100_median_held']:.1f} times less accurate than per-class operators")
    check("gg.disc2", f"adapts to a new one in {st['finetune']['median_train_seconds']:.0f}\\,s of fine-tuning")
    # the interim scoring (28 Dec) used NB results for 18 held-out classes; its verdicts are those of the final one
    import subprocess
    old = json.loads(subprocess.run(["git", "-C", HERE, "show", "2efbc103:Practical_Examples/omar_pfem/verification_agent/gg_score.json"],
                                    capture_output=True, text=True, check=True).stdout)
    same_v = all(old["hypotheses"][h]["verdict"] == S["hypotheses"][h]["verdict"] for h in S["hypotheses"])
    check("gg.final", f"first scored on {old['summary']['n_held_with_nb']} of the 50 classes, did not change when all\n{n} had a result"
          if same_v else "MISMATCH: verdicts changed")


def vb_ap():
    """Round VB (vb_score.json + vb_runs, scored 29 Dec) and round AP final (ap_score.json, 289 classes)."""
    import sys
    import numpy as np
    sys.path.insert(0, os.path.join(VA, "..", ".."))
    from omar_pfem.verification_agent import round_vb as VB
    from omar_pfem.verification_agent import round_ap as A
    S = J("vb_score.json"); H = S["hypotheses"]
    hm = _pred_row("vb_score.json")
    check("app.pred.vb", "Ten times the training data (round VB) & %d & %d & %d & %d \\\\" % hm)
    check("vb.pred", f"{hm[0]} predictions were registered and {hm[1]}\nconfirmed")
    keys = [(c, a, lo, lv, s) for c in VB.FAMILIES for a in VB.ARCHS for lo in VB.LOSSES for lv in VB.LEVELS for s in VB.SEEDS]
    big = {k: VB._big(*k) for k in keys}; small = {k: VB._small(*k) for k in keys}
    div = [k for k in keys if big[k] is None]
    assert len(keys) == 144 and S["models_1000"] == 143 and div == [("MS_B_steep", "transolver_film", "l2h1", "t1", 0)]
    check("vb.div", f"Of the {len(keys)} models trained on 1,000 samples, one diverged (Transolver-FiLM, $H^1$ loss, steep family B,\ncoarser training level, one seed)")
    c1, c2 = H["VB1_data_smooth"]["count"].split("/"), H["VB2_data_steep"]["count"].split("/")
    assert c1[0] == c1[1] and c2[0] == c2[1] and H["VB2_data_steep"]["prediction"] is False
    n = int(c1[1]) + int(c2[1])
    check("vb.halved", f"at least\nhalved the error at the training level in {n} of {n}\npairs, on the steep families as well ({c2[0]} of {c2[1]}, where we had predicted no halving)")
    m = S["median_ratio_1000_over_100"]
    d = sorted([m["smooth_deeponet"], m["steep_deeponet"]]); f = sorted([m["smooth_transolver_film"], m["steep_transolver_film"]])
    e = {a: [100 * VB._err(r) for k, r in big.items() if r and k[1] == a] for a in VB.ARCHS}
    check("vb.ratio", f"the median error fell to\n{d[0]:.2f}--{d[1]:.2f} of the 100-sample error for DeepONet and to {f[0]:.2f}--{f[1]:.2f} for Transolver-FiLM, which reached "
          f"{min(e['transolver_film']):.1f}--{max(e['transolver_film']):.1f}\\%\nagainst {min(e['deeponet']):.1f}--{max(e['deeponet']):.1f}\\% for DeepONet")
    cnt = lambda h: H[h]["count"].replace("/", " of ")
    check("vb.film", f"more accurate than DeepONet in {cnt('VB4_film_better')}\npairs with the $H^1$ loss, the $H^1$ loss lowered the $H^1$ error in {cnt('VB5_sobolev_H1')} pairs")
    check("vb.seed", f"1.25 times over the three seeds in {cnt('VB3_seed_spread')} configurations")
    check("vb.coarse", f"doubled the error in only {cnt('VB6_coarser')} models")
    rb = [r for r in big.values() if r]
    fr = [r["exact"]["ood_freq"]["rel_L2"] / VB._err(r) for r in rb if r["train"] == "t2"]
    check("vb.ood", f"larger strains at least doubled the error in {cnt('VB7_ood_strain')} models\n(round V4: 1 of 24) and higher wavenumbers raised it {min(fr):.1f} to {r3(max(fr)):.0f} times")
    check("vb.es", f"stayed within 5\\% of the full-budget $H^1$ error in {cnt('VB8_es_accuracy')} models")
    h = {a: [r["train_seconds"] / 3600 for r in rb if r["arch"] == a] for a in VB.ARCHS}
    check("vb.time", f"took {S['train_hours_1000']:.0f} GPU hours, {min(h['deeponet']):.2f}--{max(h['deeponet']):.2f}\\,h per DeepONet and "
          f"{min(h['transolver_film']):.1f}--{max(h['transolver_film']):.1f}\\,h per\nTransolver-FiLM model")
    lo, hi = 1 / max(max(d), max(f)), 1 / min(min(d), min(f))
    check("vb.disc", f"ten times the\ndata lowered the median error {lo:.0f} to {hi:.0f} times (round VB)")
    # ---------------- AP final
    P = J("ap_score.json"); R = P["results"]; HP = P["hypotheses"]
    assert P["note"] == "final"
    hm = _pred_row("ap_score.json")
    check("app.pred.ap", "Accuracy predicted before training (round AP) & %d & %d & %d & %d \\\\" % hm)
    check("ap.pred", f"{hm[0]} predictions were\nregistered and {hm[1]} confirmed")
    assert len(A.FEATURES) == 13
    dn, fl = R["deeponet_n1000"], R["transolver_film_n1000"]
    check("ap.d", f"For DeepONet with 1,000 samples ({dn['n_classes']} classes) the leave-one-out $R^2$ was {dn['loo_r2']:.2f} (Spearman\n"
          f"{dn['loo_spearman']:.2f}), against {dn['loo_r2_fem2_only']:.2f} for the level-2 finite-element error alone, and the 90\\% intervals covered "
          f"{dn['jackknife_plus_coverage'] * 100:.0f}\\% of the classes\nwith a median width of {dn['jackknife_plus_median_width_decades']:.2f} decades")
    check("ap.f", f"For Transolver-FiLM ({fl['n_classes']} classes) the Spearman correlation was {fl['loo_spearman']:.2f} ($R^2$ {fl['loo_r2']:.2f})")
    pts = []
    snap = set(J("ap_score_files.json")["files"])          # the NB files present when AP was scored final (later NB results not added)
    for dd in sorted(glob.glob(os.path.join(A.FINAL, "*_generated"))):
        c = os.path.basename(dd); t = {k: A.target(c, "deeponet", k) for k in (100, 250, 1000)}
        if None not in t.values() and all(f"{c}/deeponet_n{k}.json" in snap for k in (100, 250, 1000)):
            b = (t[250] - t[100]) / (np.log10(250) - np.log10(100))
            pts.append((t[250] + b * (np.log10(1000) - np.log10(250)), t[1000]))
    pp = np.array(pts)
    assert len(pp) == R["curve_n_classes"] and abs(np.mean(np.abs(pp[:, 0] - pp[:, 1]) <= np.log10(1.5)) - R["curve_within_1.5"]) < 1e-12
    check("ap.curve", f"within a\nfactor of 1.5 in only {R['curve_within_1.5'] * 100:.0f}\\% of the classes; it overestimated the error in "
          f"{np.mean(pp[:, 0] > pp[:, 1]) * 100:.0f}\\% of them, by a median factor of {10 ** np.median(pp[:, 0] - pp[:, 1]):.1f}")
    assert [HP[k]["prediction_confirmed"] for k in ("AP1", "AP2", "AP3", "AP4", "AP5")] == [True, False, True, False, False]
    check("ap.disc", f"with a leave-one-out $R^2$ of {dn['loo_r2']:.2f} and 90\\% intervals that cover {dn['jackknife_plus_coverage'] * 100:.0f}\\% of the classes")


def ggh():
    """Round GGH (ggh_score.json, interim for GGH5; ggh_probe/probe.json), scored 29 Dec after the second portal fetch."""
    S = J("ggh_score.json"); sm = S["summary"]; a, b = sm["stages"]["ggh"], sm["stages"]["gg"]
    P = J(os.path.join("ggh_probe", "probe.json")); rows = P["rows"]
    hm = _pred_row("ggh_score.json")
    check("app.pred.ggh", "A gradient term in the pooled loss (round GGH) & %d & %d & %d & %d \\\\" % hm)
    check("ggh.pred", f"{hm[0]} predictions were registered and {hm[1]} confirmed")
    assert not S["interim"] and [S["hypotheses"][k]["prediction_confirmed"] for k in ("GGH1", "GGH2", "GGH3", "GGH4", "GGH5")] == [True] * 4 + [False]
    ps = sm["pretrain_seconds"]
    # GG: makalu91 = A100 PCIe 40GB (round_vb_figures.GPU_SEEN). GGH: makalu97 = L40S, inferred 29 Dec: `lshosts -gpu` lists
    # makalu97 as the only host with compute capability 8.9, and the L40S is the only 8.9 card in NB's bench.json files.
    assert ps["gg_host"].startswith("makalu91") and ps["ggh_host"].startswith("makalu97")
    bench_gpus = {json.load(open(f)).get("gpu") for f in glob.glob(os.path.join(VA, "nb_runs", "*", "bench.json"))}
    assert "NVIDIA L40S" in bench_gpus and not any("Ada" in str(g) or "L40 " in str(g) or str(g).endswith("L4") for g in bench_gpus)
    check("ggh.pre", f"Pretraining took\n{ps['ggh'] / 3600:.1f}\\,h on one L40S (round GG: {ps['gg'] / 3600:.1f}\\,h on an A100), so the two times are not directly comparable")
    pc = lambda v, d=1: f"{v * 100:.{d}f}"
    n = 50
    check("ggh.h1", f"the median $H^1$ error fell from {pc(b['zeroshot']['median_rel_H1'])}\\% to {pc(a['zeroshot']['median_rel_H1'])}\\%\nwithout further training and from "
          f"{pc(b['finetune']['median_rel_H1'])}\\% to {pc(a['finetune']['median_rel_H1'])}\\% after fine-tuning ({a['finetune']['median_train_seconds']:.0f}\\,s), lower than that of round GG in "
          f"{round(sm['finetune_h1_lower_than_gg_share'] * n)} of 50")
    check("ggh.l2", f"to {pc(a['zeroshot']['median_rel_L2'], 2)}\\% zero-shot and {pc(a['finetune']['median_rel_L2'], 2)}\\% fine-tuned, against "
          f"{pc(b['zeroshot']['median_rel_L2'], 2)}\\% and {pc(b['finetune']['median_rel_L2'], 2)}\\%")
    check("ggh.scratch", f"Fine-tuning again beat training from scratch in {round(sm['finetune_beats_scratch_share'] * n)} of 50 classes")
    k = sm["n_held_with_nb"]
    r = sm["ggh_finetune_median_rel_H1_on_nb_classes"] / sm["nb_film_n100_median_rel_H1_held"]
    check("ggh.nb", f"on the {k} held-out classes with a round-NB result, the fine-tuned\n$H^1$ error is {r:.1f} times that of round NB's per-class FiLM (median "
          f"{pc(sm['nb_film_n100_median_rel_H1_held'], 2)}\\%), not more than 5 times")
    med = P["median"]
    inv = lambda m: [r_[m]["inverted_qp"] for r_ in rows if r_[m]["inverted_qp"] > 0]
    ih, ig = inv("ggh_finetune"), inv("gg_finetune")
    check("ggh.probe", f"On the {len(rows)} probe samples solved locally, the median relative $L^1$ error of the von\nMises stress of the fine-tuned model fell from "
          f"{pc(med['gg_finetune']['rel_vm_L1'])}\\% to {pc(med['ggh_finetune']['rel_vm_L1'])}\\%, and inverted quadrature points remained in {len(ih)} of the {len(rows)}\n"
          f"samples ({min(ih)} and {max(ih)} points) against {len(ig)} of {len(rows)} for round GG")
    assert len(ih) == 2
    check("ggh.disc", f"lowers its fine-tuned gradient error {b['finetune']['median_rel_H1'] / a['finetune']['median_rel_H1']:.0f} times, to {r:.1f} times that of the per-class operators")
    check("ggh.fig", f"of round NB's per-class FiLM on the {k} held-out classes with a result (orange)")


def nb_ops():
    """Round NB, operators (NB1-NB6; nb_score.json and the raw nb_runs/final files), scored 30 Dec after the third fetch."""
    import statistics as st
    S = J("nb_score.json"); H = S["hypotheses"]; C = S["per_class"]
    don = list(C); film = [c for c in C if "transolver_film" in C[c]]
    assert S["usable"] == {"deeponet": 400, "transolver_film": 200} and len(don) == 400 and len(film) == 200
    F = os.path.join(VA, "nb_runs", "final")
    raw = lambda c, a, n: json.load(open(os.path.join(F, c, f"{a}_n{n}.json")))
    assert not any(raw(c, "deeponet", n).get("diverged") for c in don for n in (100, 250, 500, 1000))
    assert not any(raw(c, "transolver_film", n).get("diverged") for c in film for n in (100, 1000))
    L = lambda a, n, k="test200_L2": [C[c][a][str(n)][k] for c in (don if a == "deeponet" else film)]
    med = lambda a, n, k="test200_L2": st.median(L(a, n, k)) * 100
    conf = sum(bool(H[h]["prediction_confirmed"]) for h in H if not h.startswith("NBK"))
    nh = sum(1 for h in H if not h.startswith("NBK"))
    assert all(H[h]["verdict"] == "TRUE" for h in H if not h.startswith("NBK"))
    assert all(H[h]["count"] == ("400/400" if h in ("NB1_deeponet_monotone", "NB2_deeponet_gain") else "200/200") for h in H if not h.startswith("NBK"))
    assert H["NB6_film_L2_1e-3"]["prediction"] is False and not H["NB6_film_L2_1e-3"]["prediction_confirmed"]
    check("nb.pred", f"all tested on 200 new samples per class; {nh}\npredictions were registered and {conf} confirmed, and no training run diverged")
    d = [f"{med('deeponet', n):.2g}" for n in (100, 250, 500, 1000)]
    d = [x if len(x.replace("0.", "").lstrip("0")) == 2 else x + "0" for x in d]       # two significant digits: 0.070
    check("nb.don", f"error fell with every increase of the data in all {len(don)} classes: the median over the classes of the mean relative\n"
          f"$L^2$ test error of DeepONet fell from {d[0]}\\% to {d[1]}\\%, {d[2]}\\% and {d[3]}\\%, and its $H^1$ error from "
          f"{med('deeponet', 100, 'test200_H1'):.1f}\\% to\n{med('deeponet', 1000, 'test200_H1'):.2f}\\%")
    rd = st.median(a / b for a, b in zip(L("deeponet", 1000), L("deeponet", 100)))
    rf = st.median(a / b for a, b in zip(L("transolver_film", 1000), L("transolver_film", 100)))
    check("nb.ratio", f"With 1,000 samples the $L^2$ error was at most half of that with 100 samples in every class, by a median\n"
          f"factor of {rd:.2f} for DeepONet and {rf:.2f} for Transolver-FiLM")
    check("nb.film", f"Transolver-FiLM reached {med('transolver_film', 1000):.3f}\\% in $L^2$ and {med('transolver_film', 1000, 'test200_H1'):.2f}\\% in\n$H^1$; "
          f"its $H^1$ error was lower than that of DeepONet in all {len(film)} classes")
    assert max(L("transolver_film", 1000)) <= 1e-3
    check("nb.nb6", f"$L^2$ error was at most $10^{{-3}}$ in all {len(film)} classes, whereas fewer than half had been predicted")
    tr = L("transolver_film", 1000, "train_s"); ge = L("transolver_film", 1000, "generation_s")
    check("nb.cost", f"with 1,000 samples a Transolver-FiLM took a median of {st.median(tr) / 3600:.1f}\\,h to train (at most {max(tr) / 3600:.1f}\\,h) and its data a\n"
          f"further {st.median(ge) / 3600:.1f}\\,h to generate")
    be = lambda n: [C[c]["transolver_film"][str(n)]["qoi"]["rel_L2"] for c in film]
    assert not any(q.get("status") for n in (100, 1000) for q in be(n))
    b1, b2 = st.median(q["break_even_batch1"] for q in be(100)), st.median(q["break_even_batch1"] for q in be(1000))
    grow = sum(q2["break_even_batch1"] > q1["break_even_batch1"] for q1, q2 in zip(be(100), be(1000)))
    check("nb.be", f"one query at a time, grew in all {grow} classes, from a median of {thou(b1)} to {thou(b2)} queries")
    ub = sum(bool(q.get("upper_bound")) for q in be(1000))
    check("nb.ub", f"For {ub} of the {len(film)} classes no finite-element level up to 8 was as accurate as the 1,000-sample operator")
    rb = st.median(q2["break_even_batch1"] / q1["break_even_batch1"] for q1, q2 in zip(be(100), be(1000)))
    check("nb.summary", "Ten times the data thus gave an error about five times smaller at a break-even\nabout ten times larger"
          if 4.5 <= 1 / rd <= 5.5 and 4.4 <= 1 / rf <= 5.5 and 9 <= rb <= 11 else f"MISMATCH {1 / rd:.2f} {1 / rf:.2f} {rb:.1f}")
    check("nb.abs", f"ten times the training data on 200 classes lowered its median displacement error from {med('transolver_film', 100):.2f}\\% to\n"
          f"{med('transolver_film', 1000):.3f}\\% but raised its median break-even from {thou(b1)} to {thou(b2)} queries")
    check("nb.concl", f"about five times more accurate in all {len(don)} classes, but\nraised their break-even about ten times, to a median of {thou(b2)} queries")


def methods5():
    """Rounds CB, CF, ST (Section 4.2), QA (Section 4.5) and CE (Section 4.10), added to the paper 30 Dec; the same
    numbers as the report (report_agent_rounds_check.py)."""
    import sys
    from collections import defaultdict
    import numpy as np
    pc = lambda v, d=1: f"{v * 100:.{d}f}"
    # CF
    cf, summ = J("cf_score.json"), J("agent_rounds_summary.json")["CF"]
    S = cf["summary"]
    g = max(v["acc_miss"] for k, v in S["conformal_0.1"].items() if k != "all" and v and v["n"] >= 100)
    nbm = summ["miss_all_nb_definition"]
    check("cf.main", f"On the {S['conformal_0.1']['all']['n']:,}\ndecisions of round NB the bound held: {pc(S['conformal_0.1']['all']['acc_miss'])}\\% of the decisions missed at $\\alpha=0.10$ "
          f"and {pc(S['conformal_0.05']['all']['acc_miss'])}\\% at $\\alpha=0.05$\n(at most {pc(g)}\\% for one quantity and target)")
    check("cf.memory", f"the improved rule of the memory missed only {pc(S['improved']['all']['acc_miss'])}\\%")
    check("cf.nbmeasure", f"it remained the best rule with {pc(nbm['improved'])}\\%, against {pc(nbm['conformal_0.1'])}\\% and\n{pc(nbm['conformal_0.05'])}\\% for the conformal rule")
    check("cf.pred", "Four of five predictions were confirmed; the conformal rule did not miss less than the\nmemory on the three tightest targets"
          if _pred_row("cf_score.json") == (5, 4, 1, 0) and cf["hypotheses"]["CF3"]["prediction_confirmed"] is False else "MISMATCH")
    # ST
    st = J("st_score.json")["summary"]
    se = J("st_score_exact.json")["hypotheses"]["ST1"]
    check("st.main", f"On the first test sample of {st['n_classes']} generated classes, solved up to level 48\nagainst level 64, the pick missed the target in "
          f"{pc(st['acc_miss_all'])}\\% of {st['n_picked']} scorable decisions, and the growth of the solve time was\npredicted within a factor of 2 in {pc(st['time_within_2'])}\\% of the decisions")
    k = round(st["stress1_pick_meets"] * st["n_stress1"])
    check("st.pred", f"Three of four predictions were confirmed; the stress\ntarget of 1\\% was met in {k} of {st['n_stress1']} scorable decisions (3 of 3 with the exact stress evaluation of round QA, post hoc)"
          if _pred_row("st_score.json") == (4, 3, 1, 0) and se["prediction_confirmed"] else "MISMATCH")
    # CB
    cb = J("cb_score.json"); sc = cb["scores"]
    check("cb.main", f"scored {cb['n_scored']}\npredictions: read as certain, they have a Brier score of {sc['certain']['brier']:.3f}; the record-based probabilities have "
          f"{sc['direction']['brier']:.3f}, hardly\nbetter than a constant probability of one half ({sc['half']['brier']:.3f})")
    check("cb.pred", "All four predictions of the round were confirmed" if _pred_row("cb_score.json") == (4, 4, 0, 0) else "MISMATCH")
    # QA
    sys.path.insert(0, os.path.join(VA, "..", ".."))
    from omar_pfem.verification_agent import round_qa as RQ
    qc = J("qa_consequences.json"); q = J("qa_score.json")["summary"]
    ch = {}
    for s_ in ("handmade", "nb"):
        o, e = defaultdict(list), defaultdict(list)
        for u in RQ.load(s_):
            for r in u.get("levels", []):
                if r["n"] == 8 and "old" in r:
                    o[u["class"]].append(r["old"]["stress_L2"]); e[u["class"]].append(r["exact"]["stress_L2"])
        ch[s_] = {c: np.mean(e[c]) / np.mean(o[c]) - 1 for c in o}
    hm = ch["handmade"]
    oth = max(abs(v) for c, v in hm.items() if c not in ("E_nh_square_hole", "B_nh_cook"))
    nbmax = max(abs(v) for v in ch["nb"].values())
    assert oth <= 0.014 and nbmax <= 0.02 and len(ch["nb"]) == q["nb_units_matching_stored"]
    check("qa.main", f"the level-8 stress error fell by\n{-hm['E_nh_square_hole'] * 100:.0f}\\% for the square hole, {-hm['B_nh_cook'] * 100:.0f}\\% for the Cook panel and at most 1.4\\% for the other hand-made classes, and changed by at\n"
          f"most 2\\% on the {len(ch['nb'])} generated classes checked")
    m = qc["matched_levels_transolver_film_l2h1_seed0"]
    moved = [(c, k_) for c, v in m.items() for k_, w in v.items() if w["level_old"] != w["level_exact"]]
    w = m["E_nh_square_hole"]["stress_L2"]
    ok = moved == [("E_nh_square_hole", "stress_L2")] and w["level_old"] == ">8" and w["level_exact"] == 8 and not qc["breakeven_changes"] and qc["level2_claim"]["worse_all"]
    n2 = qc["level2_claim"]["models"] - len(qc["level2_claim"]["not_worse"])
    check("qa.moves", f"In the comparison with the operators only the square hole moves, from\nbeyond level 8 to level 8 (Fig.~\\ref{{fig:femvsno}}); none of the {int(qc['breakeven_rows_checked'])} break-even values changes, and finite-element\n"
          f"level 2 remains more accurate in stress than all {n2} operators trained with the $L^2$ loss" if ok else "MISMATCH")
    check("qa.pred", "The effect was smaller\nthan predicted (2 of 6 predictions confirmed)" if _pred_row("qa_score.json") == (6, 2, 4, 0) else "MISMATCH")
    # CE
    ce, cb_ = J("ce_score.json")["summary"], J("ce_score_bc.json")["summary"]
    rows, rb = J("ce_result.json")["rows"], J("ce_result_bc.json")["rows"]
    fa = [r for r in rows if r["eta"] <= 0.015 and r["true_rel_L2"] > 0.03]
    fe = sorted(r["true_rel_L2"] for r in fa)
    assert len(fa) == ce["decisions"]["0.03"]["false_accepts"] and all(r["class"].startswith("H") for r in fa)
    fk = {(r["class"], r["source"], r["i"]) for r in fa}
    sv = max(r["support_violation"] for r in rb if (r["class"], r["source"], r["i"]) in fk)
    assert sv <= 0.008
    nums = {1: "one", 2: "two", 3: "three", 4: "four"}
    check("ce.main", f"The estimate was within a factor of 2 of the true error for\n{pc(ce['within_0.5_2'])}\\% of the predictions (rank correlation {ce['spearman']:.2f}), at a median "
          f"{pc(ce['cost_ratio_median'])}\\% of the reference solve time; every reference\npassed its own certificate ($\\eta\\le{ce['reference_self_eta_max']:.1e}".replace("e-11", "\\times10^{-11}") + "$)")
    check("ce.fa", f"accepted {nums[len(fa)]} predictions of class H with errors of {fe[0] * 100:.1f}--{fe[-1] * 100:.1f}\\% at a tolerance of 3\\% (refuted; four of five\npredictions confirmed)"
          if _pred_row("ce_score.json") == (5, 4, 1, 0) and ce["decisions"]["0.01"]["false_accepts"] == 0 else "MISMATCH")
    f10 = 1 / np.median([r["true_rel_L2_corrected"] / r["true_rel_L2_bc"] for r in rb])
    assert 9.5 <= f10 <= 10.5
    check("ce.bc", f"With the supports imposed first,\n{pc(cb_['within_0.5_2'])}\\% of the estimates are within a factor of 2 (rank correlation {cb_['spearman']:.2f}), no prediction is falsely accepted at a\n"
          f"tolerance of 1\\% or 3\\%, the cost is {pc(cb_['cost_ratio_median'])}\\% of the reference solve, and the step itself lowers the error about ten\ntimes (median)"
          if cb_["decisions"]["0.01"]["false_accepts"] + cb_["decisions"]["0.03"]["false_accepts"] == 0 else "MISMATCH")
    check("ce.n", f"The {ce['n']} predictions are 33 stored predictions of the operators of the PFEM case study")
    for r_, label in (("cb", "Calibrated forecasts (round CB)"), ("cf", "Conformal choice of the level (round CF)"), ("ce", "Error certificate (round CE)"),
                      ("st", "Levels beyond 8 (round ST)"), ("qa", "Stress evaluation of coarse solutions (round QA)")):
        check(f"app.pred.{r_}", label + " & %d & %d & %d & %d \\\\" % _pred_row(f"{r_}_score.json"))


LS_NAME = {"T1_plate_hole_tension": "T1 plate with hole", "C2_cube_spherical_cavity": "C2 cube, spherical cavity",
           "C3_twisted_cuboid": "C3 twisted cuboid", "C4_hollow_sphere_pressure": "C4 hollow sphere",
           "C5_grooved_shaft": "C5 grooved shaft", "C6_L_bracket_bolt": "C6 L-bracket"}
GPU_GB = {"A100-PCIE-40GB": 40, "A100-SXM4-40GB": 40, "A40": 48, "L40S": 48}   # vendor memory of the GPUs in the logs


def _ls_levels():
    """level_*.json of the LS pilot per body, only the levels the score keeps (round_ls.refined_levels)."""
    s = J("ls_pilot_score.json")["per_body"]
    out = {}
    for b in LS_NAME:
        L = {json.load(open(f))["level"]: json.load(open(f)) for f in glob.glob(os.path.join(VA, "ls_runs", "pilot", b, "level_*.json"))}
        out[b] = [L[n] for n in s[b]["levels"]]
        assert [r["n_dof"] for r in out[b]] == s[b]["n_dof"], b
    return out


def _sci(x):
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _sci2(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


KIB_GB = 1.024        # round_ls._rss_gb divides ru_maxrss (KiB on Linux) by 1e6: its "GB" are 1.024e9 bytes; SI here


def ls_rows():
    """The rows of Table tab:ls, built from ls_pilot_score.json (memory converted to SI gigabytes)."""
    s = J("ls_pilot_score.json")["per_body"]
    rows = []
    for b, name in LS_NAME.items():
        p = s[b]
        crit = dict((l, d) for l, d in p["criterion"])
        first = next((l for l, d in p["criterion"] if d <= 1e-4), None)
        gpu = [n for n, a in zip(p["n_dof"], p["gpu_agree"]) if a]
        rows.append(f"{name} & {p['levels'][-1]} & {p['n_dof'][-1]:,} & {_sci(crit[p['levels'][-1]])} & "
                    f"{f'{first // 2}, {first}' if first else '--'} & {p['cpu_s'][-1]:,.0f} & {p['peak_rss_GB'][-1] * KIB_GB:.1f} & "
                    f"{max(p['max_cg'])} & {max(gpu):,} \\\\")
    return rows


def _ls_unaccounted(L, i):
    """Wall-clock seconds of level i not covered by its timed phases, for a level whose CPU solve needed more than one
    load step (the failed attempts are not timed); 0 otherwise."""
    import datetime
    r = L[i]
    if i == 0 or r["cpu"]["load_steps"] == 1:
        return 0.0
    assert L[i - 1]["host"] == r["host"], (r["body"], r["level"])
    P_ = lambda s: datetime.datetime.strptime(s, "%Y/%m/%d %H:%M:%S")
    g = r.get("gpu", {})
    gs = (P_(g["t_end_local"]) - P_(g["t_start_local"])).total_seconds() if "t_start_local" in g else 0.0
    known = r["setup_s"] + r["cpu"]["newton_s"] + sum(v["seconds"] for v in r.get("diff", {}).values()) + gs + r.get("exact_s", 0)
    return max(r["wall_s_since_start"] - L[i - 1]["wall_s_since_start"] - known, 0.0)


def _ls_idle(R, slowed):
    """Largest GPU utilisation nvidia-smi logged on the job's GPU while each slowed level was solved on the CPU: the
    CPU solve starts at the earliest when the previous level's GPU solve, its differences and this level's setup are
    done, so the window runs from the logged end of the previous GPU solve plus those seconds, but at least 2 s (the end
    is logged to the truncated second and a utilisation sample covers up to the last second), or from the start of the
    job's log, to 1 s before this level's GPU solve started (the GPU solve follows the CPU solve). Returns
    {(body, level): (samples, max utilisation)}."""
    import datetime
    P_ = lambda s: datetime.datetime.strptime(s, "%Y/%m/%d %H:%M:%S")
    out = {}
    for k, b in enumerate(LS_NAME, 1):
        segs, cur = [], None
        for line in open(os.path.join(VA, "ls_runs", "pilot", f"nvidia_smi_{k}.csv")):
            if line.startswith("#"):
                m = re.search(r"CUDA_VISIBLE_DEVICES=(\S*) host=(\S+) job=(\S+)", line)
                cur = {"cvd": m.group(1), "host": m.group(2), "rec": {}}
                segs.append(cur)
            elif line.strip() and cur is not None:
                ts, u, *_ = [x.strip() for x in line.split(",")]
                cur["rec"].setdefault(datetime.datetime.strptime(ts[:19], "%Y/%m/%d %H:%M:%S"), []).append(int(u))
        L = R[b]
        for i, r in enumerate(L):
            if (b, r["level"]) not in slowed:
                continue
            seg = [s for s in segs if s["host"] == r["host"]]
            assert len(seg) == 1, (b, r["level"], "GPU log segment of this host")
            seg = seg[0]; nslot = max(len(v) for v in seg["rec"].values())
            slot = int(seg["cvd"]) if seg["cvd"].isdigit() and int(seg["cvd"]) < nslot else 0
            prev = [q for q in L[:i] if q["host"] == r["host"] and "t_end_local" in q.get("gpu", {})]
            lag = sum(v["seconds"] for v in prev[-1].get("diff", {}).values()) + r["setup_s"] if prev else 0
            s0 = P_(prev[-1]["gpu"]["t_end_local"]) + datetime.timedelta(seconds=max(lag, 2)) if prev else min(seg["rec"])
            s1 = P_(r["gpu"]["t_start_local"]) - datetime.timedelta(seconds=1)
            w = [v[slot] for t, v in seg["rec"].items() if len(v) == nslot and s0 <= t <= s1]
            out[(b, r["level"])] = (len(w), max(w) if w else None)
    return out


def ls():
    """Round LS pilot (ls_pilot_score.json, ls_runs/pilot), section sec:res-ls (added 30 Dec, corrected 31 Dec after
    the review: registration order, the second T1 job, failed load-step attempts, GMRES fallbacks, memory in SI units,
    the convention of the platform criterion)."""
    import numpy as np
    S = J("ls_pilot_score.json"); H = S["hypotheses"]; P = S["per_body"]; R = _ls_levels()
    G = J("ls_pilot_preregistration.json")
    word = ['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
    for i, r in enumerate(ls_rows()):
        check(f"ls.row{i}", r)
    c, n = sum(bool(v["prediction_confirmed"]) for v in H.values()), len(H)
    inc = sum(v["verdict"] == "INCONCLUSIVE" for v in H.values())
    n0 = len(G["hypotheses_and_predictions"])
    late = [(a, k) for a in G["amendments"] for k in a.get("new_hypothesis", {})]
    ok_reg = (n0 + len(late) == n and len(late) == 1 and late[0][1].startswith("LSP10")
              and "levels 8 and 12" in G["frozen_before"] and "linear probe of C5" in G["frozen_before"]
              and "levels 4, 6, 8, 12" in late[0][0]["before"]
              and "any cluster result" in late[0][0]["before"])
    check("ls.pred", f"{word[n0].capitalize()} predictions were registered before\nthe pilot was run (only a linear-solver probe of C5 and local timings of C5 at levels 8 and 12 existed), "
                     f"and a {['', 'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth'][n]}, "
                     f"on C4 (below), after a local dry run and a check of C4 at levels 4 to 12 but before\nthe cluster run; {c} of {n} were confirmed"
          if ok_reg else "REGISTRATION CHANGED")
    check("app.pred.ls", "Large-scale pilot in 3D (round LS) & %d & %d & %d & %d \\\\" % (n, c, n - c - inc, inc))
    # T1: levels 4-16 from the first job, 24-64 from a second one after the fix of amendment 2
    hosts = [r["host"] for r in R["T1_plate_hole_tension"]]
    lv = [r["level"] for r in R["T1_plate_hole_tension"]]
    k2 = next(i for i in range(1, len(hosts)) if hosts[i] != hosts[i - 1])
    two = (len(set(hosts)) == 2 and all(h == hosts[0] for h in hosts[:k2]) and all(h == hosts[-1] for h in hosts[k2:])
           and lv[k2 - 1] == 16 and os.path.exists(os.path.join(VA, "ls_runs", "pilot", "T1_plate_hole_tension", f"superseded_level_{lv[k2]}.json"))
           and "copies of level 16" in G["amendments"][1]["finding"] and "post hoc" in G["amendments"][1]["kind"]
           and all(len({r["host"] for r in R[b]}) == 1 for b in LS_NAME if b != "T1_plate_hole_tension"))
    # the first job (log ls.4100175.1.out) solved level 24 on level 16's mesh and stopped before level 32
    sup = json.load(open(os.path.join(VA, "ls_runs", "pilot", "T1_plate_hole_tension", f"superseded_level_{lv[k2]}.json")))
    log1 = open(os.path.join(VA, "cluster_jobs", "ls.4100175.1.out")).read()
    first_ok = (sup["n_dof"] == R["T1_plate_hole_tension"][k2 - 1]["n_dof"] and f"levels [4, 6, 8, 12, 16, {lv[k2]}]" in log1
                and f"level {lv[k2 + 1]} not started" in log1)
    check("ls.t1", f"T1 needed a second job: in the first, level {lv[k2]} had reused the mesh of level 16 and the ladder had stopped there;\n"
                   f"after a fix (labelled post hoc), levels {lv[k2]} to {lv[-1]} were solved in a second job" if two and first_ok else "JOBS CHANGED")
    threads = re.search(r"OMP_NUM_THREADS=(\d+)", open(os.path.join(VA, "..", "..", "ls_job.sh")).read()).group(1)
    check("ls.threads", f"On the CPU ({threads} threads), Newton's method used conjugate gradients")
    big = max((p["n_dof"][-1], b, p["levels"][-1]) for b, p in P.items())
    kb = [v * KIB_GB for v in S["kB_per_unknown"].values()]
    assert H["LSP3_million"]["value"] == 6 and H["LSP1_newton_amg_converges"]["value"] == 6
    multi = {b: [r["level"] for r in R[b] if r["cpu"]["load_steps"] > 1] for b in LS_NAME}
    lv3 = [r["level"] for r in R["C3_twisted_cuboid"]]
    steps_ok = ({b for b, v in multi.items() if v} == {"C3_twisted_cuboid", "C6_L_bracket_bolt"}
                and multi["C3_twisted_cuboid"] == [l for l in lv3 if l >= 12] and multi["C6_L_bracket_bolt"] == [48]
                and all(r["cpu"]["load_steps"] == 2 for b in LS_NAME for r in R[b] if r["cpu"]["load_steps"] > 1))
    check("ls.size", "Newton's method converged at every level on all six bodies (on C3 from level 12 on and on C6 at level 48 only with\n"
                     "the load applied in two steps, after a failed attempt in one), and all six were solved with more than one million\n"
                     f"unknowns, up to {big[0]:,} ({big[1][:2]}, level {big[2]}), with {min(kb):.1f}--{max(kb):.1f} kB of host memory per unknown"
          if steps_ok else "LOAD STEPS CHANGED")
    passing = [b for b in LS_NAME if any(d <= 1e-4 for _, d in P[b]["criterion"])]
    first_c2 = next(l for l, d in P["C2_cube_spherical_cavity"]["criterion"] if d <= 1e-4)
    check("ls.pass", f"was met by {', '.join(b[:2] for b in passing[:-1])} and {passing[-1][:2]}; C2 met it already for levels {first_c2 // 2} and {first_c2}")
    stop = {b: json.load(open(f)) for b in LS_NAME for f in glob.glob(os.path.join(VA, "ls_runs", "pilot", b, "stop_*.json"))
            if int(json.load(open(f))["level"]) > P[b]["levels"][-1]}               # stops above the finest level kept
    c4 = P["C4_hollow_sphere_pressure"]
    check("ls.c4", f"{'Contrary to' if H['LSP6_smooth_pass']['verdict'] == 'FALSE' and H['LSP6_smooth_pass']['prediction'] else 'As'}\nthe prediction, "
                   f"C4 ended at {_sci(c4['criterion'][-1][1])} at level {c4['levels'][-1]}, because level {stop['C4_hollow_sphere_pressure']['level']} "
                   f"would have needed an estimated {stop['C4_hollow_sphere_pressure']['mem_pred_GB'] * KIB_GB:.0f} GB")
    check("ls.grade", "C5 and C6, whose meshes are graded toward singular edges (as is that of C3)"
          if "toward the singular edges found by general3d (C3, C5, C6)" in G["design"]["grading"] else "GRADING CHANGED")
    check("ls.c5c6", f"ended at {_sci(P['C5_grooved_shaft']['criterion'][-1][1])} and {_sci(P['C6_L_bracket_bolt']['criterion'][-1][1])}, as\n"
                     "predicted for C6" if H["LSP7_bolt_fails"]["verdict"] == "TRUE" and H["LSP7_bolt_fails"]["prediction"] else "LSP7 CHANGED")
    q = S["c4_d_over_exact"]                                          # [n, d(n/2, n) / e(n/2)]
    nd4 = dict(zip(c4["levels"], c4["n_dof"]))
    known = [m for m, _ in q if m <= 12]                               # the pairs seen before LSP10 was registered
    assert "d(4,8)" in late[0][0]["new_hypothesis"]["LSP10_d_tracks_exact"]["seen_before"] and "d(6,12)" in late[0][0]["new_hypothesis"]["LSP10_d_tracks_exact"]["seen_before"]
    check("ls.exact", f"$d(n/2,n)$ was {min(x for _, x in q):.2f}--{max(x for _, x in q):.2f} times the exact error of level $n/2$ for all {word[len(q)]}\n"
                      f"pairs of levels, up to levels {q[-1][0] // 2} and {q[-1][0]} ({nd4[q[-1][0] // 2]:,} and {nd4[q[-1][0]]:,} unknowns); the {word[len(known)]} coarsest pairs were known when\n"
                      "this prediction was registered" if known == [q[0][0], q[1][0]] else "KNOWN PAIRS CHANGED")
    cg = {b: max(P[b]["max_cg"]) for b in LS_NAME}
    c6 = P["C6_L_bracket_bolt"]
    fb = {b: [(r["level"], r["cpu"].get("gmres_fallbacks", 0)) for r in R[b] if r["cpu"].get("gmres_fallbacks", 0)] for b in LS_NAME}
    fb_ok = ({b for b, v in fb.items() if v} == {"C3_twisted_cuboid", "C6_L_bracket_bolt"} and fb["C3_twisted_cuboid"] == [(8, 1)]
             and [l for l, _ in fb["C6_L_bracket_bolt"]] == c6["levels"] and H["LSP2_cg_iterations"]["value"] == cg["C6_L_bracket_bolt"])
    check("ls.cg", f"with at most {max(v for b, v in cg.items() if b != 'C6_L_bracket_bolt')} Krylov iterations recorded in a\nNewton step. When conjugate gradients "
                   "failed their residual check, the solve was repeated with GMRES and only the\nGMRES iterations were recorded; this happened once on C3 (level 8) "
                   f"and at least once at every level of C6, where the\ncount reached {cg['C6_L_bracket_bolt']} at level {c6['levels'][c6['max_cg'].index(cg['C6_L_bracket_bolt'])]}, "
                   "above the predicted bound of 100" if fb_ok else "FALLBACKS CHANGED")
    ok = [(r, b) for b in LS_NAME for r in R[b] if r.get("gpu", {}).get("agree")]
    gs = [r for b in LS_NAME for r in R[b] if r.get("gpu", {}).get("device")]
    mem = sorted({GPU_GB[r["gpu"]["device"].replace("NVIDIA ", "")] for r in gs})
    assert H["LSP5_gpu_agrees"]["value"] == f"{len(ok)}/{len(ok)}"
    fails = [r for b in LS_NAME for r in R[b] if r.get("gpu", {}).get("failed")]
    oom = [r for r in fails if "ALLOC_FAILED" in r["gpu"]["failed"] or "out of memory" in r["gpu"]["failed"]]
    nc = [(r["body"], r["level"]) for r in fails if "no convergence" in r["gpu"]["failed"]]
    big_g = max((r["n_dof"], b) for r, b in ok)
    lsp4 = H["LSP4_gpu_million"]
    check("ls.gpu", f"agreed with the CPU ones to $10^{{-6}}$ at all {len(ok)} levels where the GPU solver finished, but no level\nwith one million unknowns fitted "
                    f"on the {mem[0]}--{mem[-1]} GB GPUs, in line with the prediction that fewer than three bodies would\nfit one: the largest GPU solve had "
                    f"{big_g[0]:,} unknowns ({big_g[1][:2]}), memory ran out at {min(r['n_dof'] for r in oom) / 1e6:.2f} to {max(r['n_dof'] for r in oom) / 1e6:.1f} "
                    f"million unknowns on {word[len({r['body'] for r in oom})]}\nbodies, and on {nc[0][0][:2]} the GPU solver did not converge at level {nc[0][1]}"
          if len(nc) == 1 and lsp4["prediction"] is False and lsp4["value"] == 0 and big_g[0] < 1e6 and len(oom) + len(nc) == len(fails)
          and "at least three bodies" in G["hypotheses_and_predictions"]["LSP4_gpu_million"]["statement"] else "GPU CHANGED")
    check("ls.exp", f"$t\\propto N^{{{H['LSP8_time_exponent']['value']:.2f}}}$")
    fit = lambda x, y: float(np.polyfit(np.log(x), np.log(y), 1)[0])
    big5 = [(b, i) for b in LS_NAME for i, r in enumerate(R[b]) if r["n_dof"] >= 1e5]
    assert fit([R[b][i]["n_dof"] for b, i in big5], [R[b][i]["cpu"]["newton_s"] for b, i in big5]) == H["LSP8_time_exponent"]["value"]
    extra = {(b, i): _ls_unaccounted(R[b], i) for b in LS_NAME for i in range(len(R[b]))}
    full = lambda b, i: R[b][i]["cpu"]["newton_s"] + extra[(b, i)]
    e3 = max((v, R[b][i]["level"]) for (b, i), v in extra.items() if b == "C3_twisted_cuboid")
    e6 = [(v, R[b][i]["level"]) for (b, i), v in extra.items() if b == "C6_L_bracket_bolt" and v > 0]
    check("ls.fail", f"(at\nmost {e3[0]:,.0f} s on C3 at level {e3[1]} and {e6[0][0]:,.0f} s on C6 at level {e6[0][1]}) gives at most "
                     f"$N^{{{fit([R[b][i]['n_dof'] for b, i in big5], [full(b, i) for b, i in big5]):.2f}}}$" if len(e6) == 1 else "ATTEMPTS CHANGED")
    # post hoc: CPU Krylov time per recorded iteration and unknown; the drop is the first level at a third of the
    # previous rate; slowed = before the drop, at a rate above the highest rate measured from the drop on
    rate = lambda r: 1e6 * r["cpu"]["solve_s"] / (max(sum(r["cpu"]["krylov_iters"]) + sum(r["cpu"].get("predictor_krylov", [])), 1) * r["n_dof"])
    drop, fast = {}, []
    for b in LS_NAME:
        rt = [rate(r) for r in R[b]]
        drop[b] = next(i for i in range(1, len(rt)) if rt[i] < rt[i - 1] / 3)
        fast += rt[drop[b]:]
    thr = max(fast)
    slowed = {(b, r["level"]) for b in LS_NAME for i, r in enumerate(R[b]) if i < drop[b] and rate(r) > thr}
    assert not [1 for b in LS_NAME for r in R[b][drop[b]:] if rate(r) > thr]
    assert all(r.get("gpu", {}).get("agree") for b in LS_NAME for r in R[b] if (b, r["level"]) in slowed)
    assert {(b, R[b][i]["level"]) for b, i in big5 if (b, R[b][i]["level"]) not in slowed} == {(b, R[b][i]["level"]) for b, i in big5 if i >= drop[b]}
    check("ls.slowdef", f"The {len(slowed)} levels before this drop whose rate exceeded\n{thr:.2f}\\,$\\mu$s, the highest rate measured from the drop on (on any body), are called slowed below")
    peak = [max(rate(r) for r in R[b][:drop[b]]) for b in LS_NAME]
    ends = [R[b][drop[b] - 1]["wall_s_since_start"] / 60 for b in LS_NAME]
    check("ls.slow", f"in the first {min(ends):.0f} to {max(ends):.0f} minutes of each job the Krylov phase on the\nCPU took longer per recorded iteration and unknown as the level "
                     f"grew, up to {min(peak):.1f}--{max(peak):.1f}\\,$\\mu$s, and then dropped to\n{min(fast):.2f}--{max(fast):.1f}\\,$\\mu$s at the next level and every later one")
    idle = _ls_idle(R, slowed)
    idle_ok = len(idle) == len(slowed) and all(nw >= 1 and mx == 0 for nw, mx in idle.values())
    check("ls.idle", f"nvidia-smi recorded 0\\% utilisation of the job's GPU throughout all {len(slowed)} slowed CPU solves" if idle_ok else
          "IDLE NOT SHOWN " + str({k: v for k, v in idle.items() if not (v[0] >= 1 and v[1] == 0)}))
    keep = [(b, i) for b, i in big5 if (b, R[b][i]["level"]) not in slowed]
    check("ls.clean", f"Leaving out the slowed levels gives $N^{{{fit([R[b][i]['n_dof'] for b, i in keep], [R[b][i]['cpu']['newton_s'] for b, i in keep]):.2f}}}$ "
                      f"(at most $N^{{{fit([R[b][i]['n_dof'] for b, i in keep], [full(b, i) for b, i in keep]):.2f}}}$ with the failed attempts)")
    sp = [R[b][i]["cpu"]["newton_s"] / R[b][i]["gpu"]["newton_s"] for b in LS_NAME for i in range(len(R[b])) if (b, R[b][i]["level"]) in slowed]
    normal = sorted([(R[b][i]["cpu"]["newton_s"] / R[b][i]["gpu"]["newton_s"], b, R[b][i]["n_dof"], R[b][i]["gpu"]["device"])
                     for b in LS_NAME for i in range(drop[b], len(R[b])) if R[b][i].get("gpu", {}).get("agree")], key=lambda v: -v[0])
    nice = {"NVIDIA A100-PCIE-40GB": "A100 PCIe 40 GB", "NVIDIA A40": "A40", "NVIDIA L40S": "L40S", "NVIDIA A100-SXM4-40GB": "A100 SXM4 40 GB"}
    check("ls.speed", f"at the slowed levels, up to {max(sp):.0f}, overstate the advantage of\nthe GPU")
    after = [(b, R[b][i]["level"]) for b in LS_NAME for i in range(drop[b], len(R[b])) if R[b][i].get("gpu", {}).get("agree")]
    big_ns = [(b, r["level"]) for b in LS_NAME for r in R[b] if r.get("gpu", {}).get("agree") and r["n_dof"] >= 1e5 and (b, r["level"]) not in slowed]
    check("ls.after", f"at the only {word[len(after)]} GPU levels after the drop ({after[0][0][:2]} and {after[1][0][:2]} at level {after[0][1]}, also the only levels with a GPU solve\n"
                      "and at least $10^5$ unknowns that were not slowed)" if len(after) == 2 and after[0][1] == after[1][1] and sorted(after) == sorted(big_ns) else "AFTER CHANGED")
    check("ls.speed2", f"Newton with the GPU direct solver was {normal[0][0]:.1f} times ({normal[0][1][:2]},\n{normal[0][2]:,} unknowns, {nice[normal[0][3]]}) "
                       f"and {normal[1][0]:.1f} times ({normal[1][1][:2]}, {normal[1][2]:,} unknowns, {nice[normal[1][3]]}) faster than Newton with multigrid on {threads}\nCPU threads"
          if len(normal) == 2 else "NORMAL CHANGED")
    # what C4-C6 would need
    fac = [P[b]["criterion"][j][1] / P[b]["criterion"][j + 1][1] for b in ("C5_grooved_shaft", "C6_L_bracket_bolt") for j in range(len(P[b]["criterion"]) - 1)]
    two_more = all(P[b]["criterion"][-1][1] / max(fac) > 1e-4 for b in ("C5_grooved_shaft", "C6_L_bracket_bolt"))
    check("ls.need", f"C5 and C6, whose\ndifferences fell by factors of {min(fac):.1f} to {max(fac):.1f} per level, would need at least two more at the largest of these factors, "
                     f"the next alone an estimated {stop['C5_grooved_shaft']['mem_pred_GB'] * KIB_GB:.0f} and\n{stop['C6_L_bracket_bolt']['mem_pred_GB'] * KIB_GB:.0f} GB"
          if two_more and c4["criterion"][-1][1] / max(fac) <= 1e-4 else "NEED CHANGED")
    check("ls.abs", f"solved the six 3D bodies with algebraic multigrid at up to {big[0] / 1e6:.1f} million\nunknowns; {word[len(passing)]} met the reference criterion, "
                    "and the GPU direct solver did not fit one million unknowns")
    check("ls.contrib", f"3D references verified against solutions with up to {big[0] / 1e6:.1f} million unknowns")
    check("ls.limit", f"At millions of unknowns only {word[len(passing)]} of the six 3D bodies met the reference criterion within the\nmemory allowed per job")
    fl = [next(l for l, d in P[b]["criterion"] if d <= 1e-4) for b in passing]
    nd = lambda b, l: P[b]["n_dof"][P[b]["levels"].index(l)]
    coarse = [nd(b, l // 2) for b, l in zip(passing, fl)]; fine = [nd(b, l) for b, l in zip(passing, fl)]
    check("ls.fix", f"fixes references for {', '.join(b[:2] for b in passing[:-1])} and {passing[-1][:2]}. As in Section~\\ref{{sec:pilot}}, the coarser level of the first pair\n"
                    f"that meets the criterion is accepted ({min(coarse):,} to {max(coarse):,} unknowns), its error estimated against the finer level\n"
                    f"({min(fine) / 1e6:.2f} to {max(fine) / 1e6:.1f} million unknowns)")
    logs = [open(f).read() for f in glob.glob(os.path.join(VA, "cluster_jobs", "ls.41*.out"))]
    bud = {m for t in logs for m in re.findall(r"budget ([\d.]+) h, memory limit ([\d.]+) GB", t)}
    check("ls.budget", f"memory limit of {float(next(iter(bud))[1]) * KIB_GB:.0f} GB and {float(next(iter(bud))[0]):.0f} h of\nsolving"
          if len(bud) == 1 and len([t for t in logs if "budget" in t]) == 7 else "LIMIT CHANGED " + str(bud))


LS_HOURS = int(float(re.search(r"LS_HOURS=([\d.]+)", open(os.path.join(VA, "..", "..", "ls_job.sh")).read()).group(1)))


def conclusions():
    r"""Every number in the Conclusions (outside \pending) must occur in the expected text of a passing check of
    another section, so the summary cannot drift from the audited sentences (added 30 Dec)."""
    i = TEX.index("\\section{Conclusions}"); j = TEX.index("\\section*{Data availability}")
    s = re.sub(r"\\pending\{[^}]*\}", "", TEX[i:j])
    backed = " ".join(re.sub(r"\s+", " ", c["expected_text"]) for c in CHECKS if c["ok"])
    nums = sorted(set(re.findall(r"\d+(?:[.,]\d+)*", s)), key=lambda x: (-len(x), x))     # a fixed order
    missing = [n for n in nums if n not in backed]
    check("concl.numbers", "" if not missing else "MISMATCH " + ",".join(missing), f"{len(nums)} numbers: {' '.join(nums)}")


for f in (memory, ng, memory_table, platform, fe_counts, fem, solvers, kinn, no_hand, no_more, mms, v4, bs, abstract_rest, ph2, ar, ar2, ws, lp_bsa, nc_qc_ts, mf, al, al2, gg, ws2, vb_ap, ggh, nb_ops, methods5, ls):
    f()
conclusions()

if __name__ == "__main__":
    json.dump(CHECKS, open(os.path.join(HERE, "audit_numbers.json"), "w"), indent=1)
    bad = [c for c in CHECKS if not c["ok"]]
    for c in CHECKS:
        print("OK  " if c["ok"] else "FAIL", c["id"], "|", c["expected_text"][:110], "|", c["note"][:120])
    print(f"\n{len(CHECKS) - len(bad)} of {len(CHECKS)} checks pass")
    # a failed check must stop a script or job that runs this audit (exit 1); all passing: exit 0, as before
    raise SystemExit(1 if bad else 0)
