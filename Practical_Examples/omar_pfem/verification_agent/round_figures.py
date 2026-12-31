"""Figures of every round, made from the stored results only (figures rule, CLAUDE.md, 25 Dec 2026).

    python -m omar_pfem.verification_agent.round_figures bs      # batch size: error, throughput, memory, curves
    python -m omar_pfem.verification_agent.round_figures ph2     # physics-informed training with admissibility
    python -m omar_pfem.verification_agent.round_figures nbk     # memory decisions on the 4,082 classes of NB
    python -m omar_pfem.verification_agent.round_figures ar      # admissibility repair: before/after
    python -m omar_pfem.verification_agent.round_figures gpu <csv> ...   # GPU utilisation logs (nvidia-smi)
    python -m omar_pfem.verification_agent.round_figures nc|qc|ts|ap|mf|al|gg   # 26 Dec (round_agent2_figures)
    python -m omar_pfem.verification_agent.round_figures al2                    # 27 Dec (round_agent3_figures)
    python -m omar_pfem.verification_agent.round_figures ggh                    # 27 Dec (round_agent3_figures)
    python -m omar_pfem.verification_agent.round_figures vb                     # 29 Dec (round_vb_figures)
    python -m omar_pfem.verification_agent.round_figures nb                     # 30 Dec (round_nb_figures, operators)
    python -m omar_pfem.verification_agent.round_figures all

Output: figures/<round>/<name>.png (150 dpi) and .pdf. Nothing is recomputed except where a docstring says so.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
C = {"deeponet": "#1f6fb4", "transolver_film": "#d1495b", "G_nh_stepped_plate": "#1f6fb4", "E_nh_square_hole": "#d1495b"}
NAME = {"deeponet": "DeepONet", "transolver_film": "Transolver-FiLM", "G_nh_stepped_plate": "G (stepped plate)",
        "E_nh_square_hole": "E (square hole)", "B_nh_cook": "B (Cook panel)", "D_nh_two_holes": "D (two holes)",
        "F_nh_notched_bar": "F (notched bar)"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
    return plt


GPU_OF_HOST = {"makalu96": "H100 NVL", "makalu95": "H100 NVL", "makalu94": "A100 80 GB", "makalu85": "A100 40 GB",
               "makalu87": "A100 40 GB", "makalu91": "A100 40 GB"}       # PROJECT_STATUS 23 Dec (bhosts -gpu -l)


def _plain(ax):
    """Plain numbers on a log axis (0.2, 0.5, 1, 2) instead of powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _save(fig, rnd, name):
    d = os.path.join(FIG, rnd)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + ".png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight")
    print("wrote", os.path.join("figures", rnd, name + ".png"))


def _runs(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, pattern)))]


# ------------------------------------------------------------------ BS / BSA: training batch size ----------
def bs(src="bs_runs", rnd="bs"):
    plt = _plt()
    R = _runs(f"{src}/*/*.json")
    if not R:
        print(f"no {src} results"); return
    B = (1, 2, 4, 8, 16)
    classes = [c for c in ("G_nh_stepped_plate", "E_nh_square_hole") if any(r["class"] == c for r in R)]
    get = lambda c, a, b, bud, s: next((r for r in R if (r["class"], r["arch"], r["batch"], r["seed"]) == (c, a, b, s)
                                        and r["budget"] in (bud, "both")), None)          # default batch: one model, both budgets
    # 1. test error against batch at equal steps and at equal samples
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, bud, title in zip(axs, ("steps", "samples"), ("equal optimiser steps", "equal processed samples (400 epochs)")):
        for c in classes:
            for a, ls in (("deeponet", "-"), ("transolver_film", "--")):
                m, lo, hi = [], [], []
                for b in B:
                    v = [r["mean_rel_L2"] * 100 for s in (0, 1) for r in [get(c, a, b, bud, s)] if r]
                    m.append(np.mean(v) if v else np.nan); lo.append(min(v) if v else np.nan); hi.append(max(v) if v else np.nan)
                ax.plot(B, m, ls, marker="o", color=C[c], label=f"{NAME[c]}, {NAME[a]}")
                ax.fill_between(B, lo, hi, color=C[c], alpha=0.12, lw=0)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(B); ax.set_xticklabels(B)
        _plain(ax); ax.set_xlabel("training batch size"); ax.set_title(title)
    axs[0].set_ylabel("mean test L2 error (%)")
    axs[1].legend(fontsize=7, loc="upper left")
    fig.suptitle("Training batch size: test error (line = mean of seeds 0 and 1, band = the two seeds)", y=1.02)
    _save(fig, rnd, "error_vs_batch")
    plt.close(fig)
    # 2. GPU throughput and memory against batch (equal steps), on the GPU type most runs used (others left out)
    gname = lambda r: r.get("gpu_name") or GPU_OF_HOST.get(r["host"].split(".")[0], r["host"].split(".")[0])
    from collections import Counter
    main_gpu, _ = Counter(gname(r) for r in R).most_common(1)[0]
    left_out = sum(gname(r) != main_gpu for r in R)
    R_all, R = R, [r for r in R if gname(r) == main_gpu]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for c in classes:
        for a, ls in (("deeponet", "-"), ("transolver_film", "--")):
            thr = [np.mean([r["samples_processed"] / r["train_seconds"] for s in (0, 1) for r in [get(c, a, b, "steps", s)] if r] or [np.nan]) for b in B]
            mem = [np.max([r["peak_train_mb"] / 1024 for s in (0, 1) for r in [get(c, a, b, "steps", s)] if r] or [np.nan]) for b in B]
            axs[0].plot(B, thr, ls, marker="o", color=C[c], label=f"{NAME[c]}, {NAME[a]}")
            axs[1].plot(B, mem, ls, marker="o", color=C[c])
    gpus = [main_gpu + (f"; {left_out} runs on other GPUs left out" if left_out else "")]
    for ax, yl in zip(axs, ("training throughput (samples / s)", "peak GPU memory in training (GiB)")):
        ax.set_xscale("log", base=2); ax.set_xticks(B); ax.set_xticklabels(B); ax.set_xlabel("training batch size"); ax.set_ylabel(yl)
    axs[0].set_yscale("log"); _plain(axs[0]); axs[0].legend(fontsize=7)
    fig.suptitle(f"GPU throughput and memory against batch size (equal steps; {', '.join(gpus)})", y=1.02)
    _save(fig, rnd, "gpu_throughput_memory")
    plt.close(fig)
    R = R_all
    # 3. training curves (loss against wall time), seed 0, equal steps
    fig, axs = plt.subplots(len(classes), 2, figsize=(9, 3.0 * len(classes)), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for i, c in enumerate(classes):
        for j, a in enumerate(("deeponet", "transolver_film")):
            ax = axs[i, j]
            for k, b in enumerate(B):
                r = get(c, a, b, "steps", 0)
                if r and r.get("history"):
                    h = np.array(r["history"], float)
                    ax.plot(h[:, 2], h[:, 1], color=cmap(k / 4), label=f"batch {b}")
            ax.set_yscale("log"); ax.set_title(f"{NAME[c]}, {NAME[a]}"); ax.set_xlabel("training time (s)")
            ax.set_ylabel("training loss")
    axs[0, 1].legend(fontsize=7)
    fig.suptitle("Training curves at equal optimiser steps (seed 0)", y=1.01)
    fig.tight_layout()
    _save(fig, rnd, "training_curves")
    plt.close(fig)


# ------------------------------------------------------------------ PH2 ------------------------------------
def ph2():
    plt = _plt()
    import importlib
    P = importlib.import_module("omar_pfem.verification_agent.round_ph2")
    R = _runs("ph2_runs/*/*.json")
    if not R:
        print("no ph2 results"); return
    modes = ("l2", "l2h1", "physics", "physics_adm", "l2h1_adm")
    for c in sorted({r["class"] for r in R}):
        seeds = sorted({r["seed"] for r in R if r["class"] == c})
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
        x = np.arange(len(modes))
        for k, a in enumerate(("deeponet", "transolver_film")):
            for ax, key, yl in ((axs[0], "rel_L2", "test L2 error (%)"), (axs[1], "rel_H1", "test H1 error (%)")):
                v = []
                for m in modes:
                    q = [r["qoi_summary"][key]["mean"] * 100 for r in R if (r["class"], r["arch"], r["mode"]) == (c, a, m) and "qoi_summary" in r]
                    v.append(np.mean(q) if q else np.nan)
                ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=C[a], label=NAME[a])
                ax.set_yscale("log"); _plain(ax); ax.set_ylabel(yl)
            inv = []
            for m in modes:
                q = [P.inverted(r) for r in R if (r["class"], r["arch"], r["mode"]) == (c, a, m)]
                q = [z for z in q if z is not None]
                inv.append(np.mean(q) if q else np.nan)
            axs[2].bar(x + (k - 0.5) * 0.38, inv, 0.38, color=C[a])
        axs[2].set_ylabel("test samples with inverted elements (of 25)"); axs[2].set_ylim(0, 25.5)
        for ax in axs:
            ax.set_xticks(x); ax.set_xticklabels(modes, rotation=30, ha="right")
        axs[0].legend(fontsize=7)
        fig.suptitle(f"Round PH2, class {NAME.get(c, c)} ({'seed' if len(seeds) == 1 else 'seeds'} {', '.join(map(str, seeds))}): "
                     "losses with and without the admissibility penalty", y=1.03)
        _save(fig, "ph2", f"modes_{c.split('_')[0]}")
        plt.close(fig)


# ------------------------------------------------------------------ NB memory --------------------------------
def nbk():
    plt = _plt()
    f = os.path.join(HERE, "knowledge_experiment_nb.json")
    if not os.path.exists(f):
        print("no knowledge_experiment_nb.json"); return
    e = json.load(open(f))
    rows = e["rows"]
    pos = np.array([r["position"] for r in rows])
    order = np.argsort(pos, kind="stable")
    agents = (("improved_growing", "improved rule, growing memory", "#1f6fb4", "-"),
              ("improved_frozen", "improved rule, frozen memory", "#1f6fb4", "--"),
              ("original_growing", "original rule, growing memory", "#d1495b", "-"),
              ("default", "no memory (level 8)", "#777777", ":"))
    nb = 10
    edges = np.linspace(0, len(rows), nb + 1).astype(int)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for key, lab, col, ls in agents:
        miss = np.array([bool(r[f"{key}_miss"]) if f"{key}_miss" in r else _miss(r, key) for r in rows])[order]
        y = [miss[edges[i]:edges[i + 1]].mean() * 100 for i in range(nb)]
        ax.plot(np.arange(1, nb + 1), y, ls, marker="o", color=col, label=f"{lab} ({miss.mean() * 100:.1f}% overall)")
    ax.set_xlabel("decile of the drawn sequence (X1157 to X6156, 4,082 verified classes)")
    ax.set_ylabel("missed decisions (%)")
    ax.set_yscale("log"); _plain(ax); ax.set_xticks(range(1, nb + 1))
    ax.legend(fontsize=7, loc="center right")
    ax.set_title(f"Memory decisions on the {e['n_classes']:,} classes of round NB ({e['n_decisions']:,} decisions)")
    _save(fig, "nbk", "miss_rate_sequence")
    plt.close(fig)


def _miss(r, key):
    """Miss as scored in knowledge.experiment_m2 (rows store the choice; the miss is recomputed the same way)."""
    if f"{key}_miss" in r:
        return bool(r[f"{key}_miss"])
    if "misses" in r:
        return bool(r["misses"][key])
    raise KeyError(f"row has no miss flag for {key}: keys {sorted(r)[:20]}")


# ------------------------------------------------------------------ WS: warm-started exact solve -------------
def ws():
    plt = _plt()
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "ws_runs", "*.json")))]
    if not D:
        print("no ws results"); return
    R = [r for d in D for r in d["rows"] if r["cold"]["converged"]]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.arange(0.5, 31.5, 1)
    axs[0].hist([r["cold"]["iterations"] for r in R], bins=bins, color="#555555", alpha=0.85, label="from zero (cold)")
    for a in ("deeponet", "transolver_film"):
        axs[0].hist([r["warm"][a]["iterations"] for r in R if r["warm"][a]["converged"]], bins=bins, histtype="step",
                    lw=1.6, color=C[a], label=f"from {NAME[a]} (warm)")
    axs[0].set_xlabel("Newton iterations to ||R|| <= 1e-10"); axs[0].set_ylabel("test samples")
    axs[0].set_title("Iterations of the exact solve"); axs[0].legend(fontsize=7)
    for a, mk in (("deeponet", "o"), ("transolver_film", "s")):
        axs[1].scatter([r["cold"]["seconds"] for r in R], [r["warm"][a]["seconds"] for r in R], s=12, marker=mk,
                       color=C[a], alpha=0.6, lw=0, label=NAME[a])
    lim = np.array([min(axs[1].get_xlim()[0], axs[1].get_ylim()[0]), max(axs[1].get_xlim()[1], axs[1].get_ylim()[1])])
    axs[1].plot(lim, lim, color="#777", lw=0.8, label="equal time")
    axs[1].plot(lim, lim / 2, "--", color="#777", lw=0.8, label="warm 2x faster")
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel("from zero (s)"); axs[1].set_ylabel("from the prediction, incl. repair (s)")
    axs[1].set_title("Time of the exact solve (same machine, same solver)"); axs[1].legend(fontsize=7)
    fig.suptitle(f"Exact finite-element solve started from the operator prediction: {len(R)} test samples, {len(D)} classes", y=1.02)
    fig.tight_layout()
    _save(fig, "ws", "iterations_time"); plt.close(fig)


# ------------------------------------------------------------------ WS2: under the PFEM paper's conditions ----
def ws2():
    plt = _plt()
    from omar_pfem.verification_agent import round_ws2 as W2
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "ws2_runs", "*.json")))]
    if not D:
        print("no ws2 results"); return
    rows = [r for d in D for r in d["rows"]]
    S = W2.summary()
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
    K = 16
    def band(hs, col, lab, ls="-"):
        M = np.full((len(hs), K), np.nan)
        for j, h in enumerate(hs):
            v = [x[0] for x in h if x[0] is not None][:K]
            M[j, :len(v)] = v
            if len(v) < K and v:
                M[j, len(v):] = v[-1]            # converged: stays below the last value
        med = np.nanmedian(M, 0); lo = np.nanpercentile(M, 25, 0); hi = np.nanpercentile(M, 75, 0)
        axs[0].plot(range(K), med, ls, color=col, label=lab, marker="o", ms=3)
        axs[0].fill_between(range(K), lo, hi, color=col, alpha=0.12, lw=0)
    band([r["cold"]["hist"] for r in rows], "#555555", "from zero (cold)")
    for a in ("deeponet", "transolver_film"):
        band([r[a]["warm"]["hist"] for r in rows], C[a], f"from {NAME[a]} (repaired)")
    for tol, ls in ((1e-3, "--"), (1e-10, ":")):
        axs[0].axhline(tol, color="#999", ls=ls, lw=0.8)
        axs[0].text(K - 0.5, tol * 1.6, f"tolerance {tol:g}", ha="right", fontsize=7, color="#777")
    axs[0].set_yscale("log"); axs[0].set_xlabel("Newton iteration"); axs[0].set_ylabel("||R|| / ||f_ext|| (median, band: quartiles)")
    axs[0].set_title("Residual of the exact solve"); axs[0].legend(fontsize=7, loc="upper right")
    tols = list(S["by_tol"].keys())
    x = np.arange(len(tols))
    for k, a in enumerate(("deeponet", "transolver_film")):
        v = [S["by_tol"][t][a]["iteration_ratio_of_means"] for t in tols]
        axs[1].bar(x + (k - 0.5) * 0.36, v, 0.36, color=C[a], label=f"{NAME[a]} (this study, graded meshes)")
    for val, lab, mk in ((4.90 / 1.34, "PFEM paper: neo-Hookean beam", "D"), (8.38 / 1.55, "PFEM paper: Cook's membrane", "^")):
        axs[1].scatter([0], [val], marker=mk, color="k", zorder=5, label=lab)
    axs[1].axhline(1, color="#777", lw=0.8)
    axs[1].set_xticks(x); axs[1].set_xticklabels([f"tolerance {t}" for t in tols])
    axs[1].set_ylabel("iteration ratio (cold / warm)"); axs[1].set_title("Speed-up as the PFEM paper reports it")
    axs[1].legend(fontsize=7)
    fig.suptitle(f"Exact solve from zero and from the operator prediction, {len(rows)} test samples of {len(D)} classes (round WS2)", y=1.02)
    fig.tight_layout()
    _save(fig, "ws2", "residual_and_ratio"); plt.close(fig)


# ------------------------------------------------------------------ GPU utilisation logs ----------------------
def gpu(csvs):
    """nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 10

    A node with several GPUs writes one line per GPU at each sampling instant (27 Dec 2026: round GG's log on makalu91
    held two A100s, one busy with another user's job). Lines within 1 s form one instant; with k lines per instant the
    k GPUs are drawn as separate series (slot = position within the instant, the nvidia-smi index order). The job's GPU
    is marked only if the evidence agrees: a '# CUDA_VISIBLE_DEVICES=<i>' line (gpu_log_snippet.sh) and/or the only GPU
    idle (memory < 1 GiB) at the first instant. One line per instant: unchanged single-series figure."""
    plt = _plt()
    import datetime
    for f in csvs:
        t, ut, mem, pw = [], [], [], []
        cvd = None
        for line in open(f):
            if line.startswith("# CUDA_VISIBLE_DEVICES="):
                cvd = line.split("=", 1)[1].split()[0].strip() if line.split("=", 1)[1].strip() else None
                continue
            p = [x.strip() for x in line.split(",")]
            if len(p) < 4 or not p[1].replace(".", "").isdigit():
                continue
            t.append(datetime.datetime.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S"))
            ut.append(float(p[1])); mem.append(float(p[2]) / 1024); pw.append(float(p[3]))
            t[-1] = (t[-1], p[0])
        if not t:
            continue
        stamp = [datetime.datetime.strptime(x[1], "%Y/%m/%d %H:%M:%S.%f") if "." in x[1] else x[0] for x in t]
        t = [x[0] for x in t]
        groups, cur = [], [0]
        for i in range(1, len(t)):
            if (stamp[i] - stamp[cur[-1]]).total_seconds() < 1:
                cur.append(i)
            else:
                groups.append(cur); cur = [i]
        groups.append(cur)
        k = max(set(len(g) for g in groups), key=[len(g) for g in groups].count)
        if k == 1:
            m = np.array([(x - t[0]).total_seconds() / 60 for x in t])
            fig, axs = plt.subplots(3, 1, figsize=(7, 5.5), sharex=True)
            for ax, y, yl in zip(axs, (ut, mem, pw), ("GPU utilisation (%)", "GPU memory used (GiB)", "power (W)")):
                ax.plot(m, y, color="#1f6fb4", lw=1); ax.set_ylabel(yl)
            axs[-1].set_xlabel("minutes since job start")
            fig.suptitle(os.path.basename(f))
            _save(fig, "gpu", os.path.splitext(os.path.basename(f))[0])
            plt.close(fig)
            continue
        G = [g for g in groups if len(g) == k]
        idle = [j for j in range(k) if mem[G[0][j]] < 1.0]
        job = None
        c = int(cvd) if cvd is not None and cvd.isdigit() and int(cvd) < k else None
        if c is not None and (not idle or idle == [c]):
            job = c
        elif c is None and len(idle) == 1:
            job = idle[0]
        m = np.array([(t[g[0]] - t[G[0][0]]).total_seconds() / 60 for g in G])
        fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.0), sharex=True)
        for j in range(k):
            lab = (f"GPU {j}: this job" if j == job else f"GPU {j}: " + ("other work on the node" if job is not None
                                                                       else "not identified"))
            st = dict(color="#1f6fb4", lw=1, zorder=3) if j == job else dict(color="#aaaaaa", lw=0.8, zorder=2)
            for ax, y in zip(axs, (ut, mem, pw)):
                ax.plot(m, [y[g[j]] for g in G], label=lab, **st)
        for ax, yl in zip(axs, ("GPU utilisation (%)", "GPU memory used (GiB)", "power (W)")):
            ax.set_ylabel(yl)
        axs[0].legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=k, frameon=False)
        axs[-1].set_xlabel("minutes since job start")
        how = ("job's GPU: idle at the job start" + (" and CUDA_VISIBLE_DEVICES" if c is not None else "")
               if job is not None else "job's GPU not identified")
        fig.suptitle(f"{os.path.basename(f)}: node with {k} GPUs ({how})", fontsize=10)
        _save(fig, "gpu", os.path.splitext(os.path.basename(f))[0])
        plt.close(fig)


def main(argv):
    what = argv[0] if argv else "all"
    if what in ("bs", "all"):
        bs()
    if what in ("bsa", "all"):
        bs("bsa_runs", "bsa")
    if what in ("ph2", "all"):
        ph2()
    if what in ("nbk", "all"):
        nbk()
    if what in ("ar", "all"):
        from omar_pfem.verification_agent import round_ar_figures as RAF
        RAF.main()
    if what in ("ar2", "arph2", "all"):
        from omar_pfem.verification_agent import round_ar2_figures as RA2
        RA2.main(argv[1:] if what in ("ar2", "arph2") else [])
    if what in ("ws", "all"):
        ws()
    if what in ("ws2", "all"):
        ws2()
    if what == "gpu":
        gpu(argv[1:])
    if what in ("cb", "cf", "ce", "lp", "st", "qa"):              # 26 Dec: agent-improvement rounds
        from omar_pfem.verification_agent import round_agent_figures as RG
        RG.main(what)
    if what in ("nc", "qc", "ts", "ap", "mf", "al", "gg", "lpp", "ncr"):  # 26 Dec: second set (round_agent2_figures)
        from omar_pfem.verification_agent import round_agent2_figures as RG2
        RG2.main(what)
    if what in ("al2", "ggh"):                                            # 27 Dec: third set (round_agent3_figures)
        from omar_pfem.verification_agent import round_agent3_figures as RG3
        RG3.main(what)
    if what == "vb":                                                      # 29 Dec: round VB (round_vb_figures)
        from omar_pfem.verification_agent import round_vb_figures as RVB
        RVB.main()
    if what == "nb":                                                      # 30 Dec: round NB operators (round_nb_figures)
        from omar_pfem.verification_agent import round_nb_figures as RNB
        RNB.main()
    if what == "ls":                                                      # 30 Dec: round LS pilot (round_ls_figures)
        from omar_pfem.verification_agent import round_ls_figures as RLS
        RLS.main()
    if what == "lsd":                                                     # 31 Dec: round LSD data (round_lsd_figures)
        from omar_pfem.verification_agent import round_lsd_figures as RLSD
        RLSD.main()


if __name__ == "__main__":
    main(sys.argv[1:])
