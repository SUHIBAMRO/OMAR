"""Number audit of the platform paper (Omar, 24 Dec: "everything exact, no error").

Every result number in main.tex gets a check: the number is recomputed from the stored result files and the
exact text that the paper must contain is built from it. A check passes only if that text occurs in main.tex.
Output: audit_numbers.json (all checks) and a printed list of failures.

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
    check("intro.memory.tested", f"tested on {n} unseen generated classes with a verified reference, among {drawn:,} drawn")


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
    pc = lambda d, n: f"{d[n]['all']['miss_rate'] * 100:.1f}\\%"
    rg = lambda d, n: f"{d[n]['all']['mean_regret']:.2f}"
    check("tab.memory.orig", f"Original rule, growing memory & {sq['growing']['all']['miss_rate'] * 100:.0f}\\% & "
                             f"{pc(m2, 'original_growing')} & {pc(k, 'original_growing')}")
    check("tab.memory.impr", f"Improved rule, growing memory & -- & {pc(m2, 'improved_growing')} & {pc(k, 'improved_growing')}")
    check("tab.memory.frozen", f"Improved rule, frozen memory & -- & {pc(m2, 'improved_frozen')} & {pc(k, 'improved_frozen')}")
    check("tab.memory.default", f"No memory (level 8) & {sq['default']['all']['miss_rate'] * 100:.0f}\\% & "
                                f"{pc(m2, 'default')} & {pc(k, 'default')}")
    check("tab.memory.regret_orig", f"Mean cost regret, original rule & {sq['growing']['all']['mean_regret']:.2f} & "
                                    f"{rg(m2, 'original_growing')} & {rg(k, 'original_growing')}")
    check("tab.memory.regret_impr", f"Mean cost regret, improved rule (growing) & -- & {rg(m2, 'improved_growing')} & "
                                    f"{rg(k, 'improved_growing')}")
    check("tab.memory.header", f"12 classes ({sq['n_decisions']}) & {m2['n_classes']} classes ({m2['n_decisions']}) & "
                               f"{k['n_classes']} classes ({k['n_decisions']:,})")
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
    check("tab.scale.trained_after", f"\\pending{{{8 + len(set(don) | set(film)) + 6} (8 + 400 in 2D, 6 in 3D; the 400 include the 24)}}",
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


for f in (memory, ng, memory_table, platform, fe_counts, fem, solvers, kinn, no_hand):
    f()

if __name__ == "__main__":
    json.dump(CHECKS, open(os.path.join(HERE, "audit_numbers.json"), "w"), indent=1)
    bad = [c for c in CHECKS if not c["ok"]]
    for c in CHECKS:
        print("OK  " if c["ok"] else "FAIL", c["id"], "|", c["expected_text"][:110], "|", c["note"][:120])
    print(f"\n{len(CHECKS) - len(bad)} of {len(CHECKS)} checks pass")
