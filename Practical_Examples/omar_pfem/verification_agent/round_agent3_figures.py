"""Figures of the third set of agent rounds (27 Dec 2026), made from the stored results only.

    python -m omar_pfem.verification_agent.round_figures al2      -> figures/al2/*.png|pdf
    python -m omar_pfem.verification_agent.round_figures ggh      -> figures/ggh/*.png|pdf (after round_ggh probe)
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
SHORT = {"B_nh_cook": "B (Cook)", "D_nh_two_holes": "D (two holes)", "E_nh_square_hole": "E (square hole)",
         "F_nh_notched_bar": "F (notched bar)", "G_nh_stepped_plate": "G (stepped plate)",
         "H_nh_beam_hole": "H (beam with hole)"}
COL = {"random90": "#6b6b6b", "certificate": "#c0392b", "certsub": "#e67e22"}
LAB = {"random90": "random", "certificate": "certificate, whole pool", "certsub": "certificate, 20 candidates"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, sub, name):
    d = os.path.join(FIG, sub)
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    print("wrote", os.path.join(d, name + ".png|pdf"))


def al2(score_file=None):
    plt = _plt()
    S = json.load(open(score_file or os.path.join(HERE, "al2_score.json")))
    P = S["per_class"]
    C = list(P)
    x = [10 + 10 * k for k in range(9)]
    # 1. learning curves with the equal-cost label counts
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    for ax, c in zip(axs.flat, C):
        d = P[c]
        ax.plot(x, d["random_curve"], "o-", color=COL["random90"], ms=3.5, lw=1.4, label=LAB["random90"])
        for s, key in (("certificate", "certificate_curve"), ("certsub", "certsub_curve")):
            ax.plot(x[:5], d[key], "s-" if s == "certificate" else "^-", color=COL[s], ms=3.5, lw=1.4, label=LAB[s])
            ne = min(d[s]["n_eq"], 90)
            ax.axvline(ne, color=COL[s], ls=":", lw=1.1)
            ax.plot([ne], [d[s]["random_at_n_eq"]], "o", mfc="white", mec=COL[s], ms=6, zorder=5)
            if d[s]["n_eq_capped"]:
                ax.annotate(f"equal cost {d[s]['n_eq']:.0f} > 90", (ne, d[s]["random_at_n_eq"]), xytext=(-4, 10),
                            textcoords="offset points", ha="right", fontsize=7, color=COL[s])
        ax.set_yscale("log")
        ax.set_title(SHORT.get(c, c))
        ax.grid(alpha=0.25, which="both")
    for ax in axs[1]:
        ax.set_xlabel("labels (reference solves)")
    for ax in axs[:, 0]:
        ax.set_ylabel("mean test rel. L2 error")
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="k", ls=":", lw=1.1))
    l.append("equal total cost (dotted line; circle: random error there)")
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "al2", "learning_curves_equal_cost")
    plt.close(fig)

    # 2. break-even: label time / candidate time needed for the selection to pay, against the actual ratio
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.38
    top = 1.0
    for j, s in enumerate(("certificate", "certsub")):
        for i, c in enumerate(C):
            d = P[c][s]
            xi = i + (j - 0.5) * w
            act = d["actual_label_over_candidate_time"]
            be = d["breakeven_label_over_candidate_time"]
            ax.bar(xi, act, w * 0.9, color=COL[s], alpha=0.85, label=f"{LAB[s]}: actual" if i == 0 else None)
            top = max(top, act)
            if isinstance(be, (int, float)):
                ax.plot([xi - w * 0.45, xi + w * 0.45], [be, be], color="k", lw=2,
                        label="needed to pay at equal cost" if (i == 0 and j == 0) else None)
                top = max(top, be)
            elif str(be).startswith("<"):
                v = float(str(be)[1:])
                ax.annotate("", (xi, v * 0.6), (xi, v), arrowprops=dict(arrowstyle="->", lw=1.5))
                ax.plot([xi - w * 0.45, xi + w * 0.45], [v, v], color="k", lw=2)
            else:   # "never": random is already as good at 50 labels
                ax.text(xi, act * 1.15, "never", ha="center", fontsize=7, rotation=90, va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(top=top * 4)
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels([SHORT.get(c, c) for c in C], fontsize=8)
    ax.set_ylabel("time of one label / time of one candidate score")
    ax.set_title("Selection pays at equal cost where the bar is above the black mark", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    ax.grid(alpha=0.25, axis="y", which="both")
    fig.tight_layout()
    _save(fig, "al2", "breakeven_ratio")
    plt.close(fig)

    # 3. cost of a run with 50 labels: labels, candidate scoring, intermediate trainings (seconds, this machine)
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, s in enumerate(("certificate", "certsub")):
        for i, c in enumerate(C):
            d = P[c]
            xi = i + (j - 0.5) * w
            lab = 50 * d["label_seconds"]
            sel = d[s]["selection_seconds"]
            trn = d[s]["intermediate_training_seconds"]
            trn = 0.0 if trn is None or not np.isfinite(trn) else trn
            ax.bar(xi, lab, w * 0.9, color="#4a6fa5", label="50 labels" if i == 0 and j == 0 else None)
            ax.bar(xi, sel, w * 0.9, bottom=lab, color=COL[s], label=f"scoring: {LAB[s]}" if i == 0 else None)
            ax.bar(xi, trn, w * 0.9, bottom=lab + sel, color="#bbbbbb", hatch="//" if j else None,
                   label="4 intermediate trainings (measured in the runs)" if i == 0 and j == 0 else None)
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels([SHORT.get(c, c) for c in C], fontsize=8)
    ax.set_ylabel("seconds (labels and scoring: one process, calibrated)")
    ax.set_title("Cost of one active-learning run to 50 labels (left bar: whole pool; right bar: 20 candidates)",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    _save(fig, "al2", "cost_per_run")
    plt.close(fig)


# ------------------------------------------------------------------ GGH -----------------------------------------
GGH_COL = {"gg": "#9ecae1", "ggh": "#1f6fb4", "nb": "#fdae6b"}


def ggh(out=None, gg_out=None, probe_dir=None, sub="ggh"):
    """Round GGH against round GG: training curves, errors per stage, paired H1 per class, training cost, GPU log,
    and (after round_ggh probe) von Mises and gradient-error maps on the locally solved probe samples."""
    plt = _plt()
    from omar_pfem.verification_agent import round_gg as G
    from omar_pfem.verification_agent import round_ggh as H
    out, gg_out = out or H.OUT, gg_out or G.OUT
    probe_dir = probe_dir or H.PROBE_OUT
    pj = os.path.join(out, "pretrain.json")
    if not os.path.exists(pj):
        print("GGH: no pretraining result yet")
        return
    pr, pg = json.load(open(pj)), json.load(open(os.path.join(gg_out, "pretrain.json")))
    h, hg = np.array(pr["history"]), np.array(pg["history"])
    # (1) pretraining: loss terms against epoch and hours
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, xk in zip(axs, ("epoch", "hours")):
        xs = h[:, 0] if xk == "epoch" else np.cumsum(h[:, 2]) / 3600
        xg = hg[:, 0] if xk == "epoch" else np.cumsum(hg[:, 2]) / 3600
        ax.plot(xs, h[:, 3], "-", color=GGH_COL["ggh"], label="GGH: $L^2$ term")
        ax.plot(xs, h[:, 4], "--", color=GGH_COL["ggh"], label="GGH: $H^1$ term")
        ax.plot(xg, hg[:, 1], "-", color="#888888", label="GG: $L^2$ loss (no $H^1$ term)")
        ax.set_yscale("log"); ax.set_xlabel(xk); ax.set_ylabel("training loss (relative, mean over samples)")
        ax.grid(alpha=0.25)
    axs[0].legend(fontsize=8, frameon=False)
    axs[0].set_title(f"pretraining on {pr['n_samples']} samples of {len(pr['classes'])} classes", fontsize=9)
    axs[1].set_title("GGH %.1f h on %s (peak %.1f GiB); GG %.1f h on %s" % (
        pr["train_seconds"] / 3600, pr["host"].split(".")[0], (pr["peak_gpu_mb"] or 0) / 1024,
        pg["train_seconds"] / 3600, pg["host"].split(".")[0]), fontsize=9)
    fig.tight_layout(); _save(fig, sub, "pretrain_curve"); plt.close(fig)
    tc, hc, sc = G.class_lists()
    stages = (("seen", sc), ("zeroshot", hc), ("finetune", hc), ("scratch", hc))
    path = lambda d, st, c: os.path.join(d, st, f"{c}.json")
    if not all(os.path.exists(path(d, st, c)) for d in (out, gg_out) for st, cl in stages for c in cl):
        print("GGH: stage results incomplete; only the pretraining figure drawn")
        return
    J = lambda d, st, c, k: json.load(open(path(d, st, c)))[k]
    nbp = lambda c: os.path.join(HERE, "nb_runs", "final", c, "transolver_film_n100.json")
    have = [c for c in hc if os.path.exists(nbp(c))]
    nbv = lambda c, k: json.load(open(nbp(c)))["other_meshes"]["test200"][k]
    # (2) errors per stage, GG against GGH, with NB's per-class FiLM (L2 + H1 loss)
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2))
    names = {"seen": "seen", "zeroshot": "zero-shot", "finetune": "fine-tuned", "scratch": "scratch"}
    for ax, k, nm in zip(axs, ("mean_rel_L2", "mean_rel_H1"), ("$L^2$ error per class (%)", "$H^1$ error per class (%)")):
        D, cols, labs = [], [], []
        for st, cl in stages:
            for run, d in (("gg", gg_out), ("ggh", out)):
                D.append(100 * np.array([J(d, st, c, k) for c in cl])); cols.append(GGH_COL[run])
                labs.append(f"{run.upper()}\n{names[st]}")
        if have:
            D.append(100 * np.array([nbv(c, k) for c in have])); cols.append(GGH_COL["nb"])
            labs.append(f"NB FiLM\n({len(have)})")
        bp = ax.boxplot(D, showfliers=True, patch_artist=True, widths=0.6)
        for patch, cc in zip(bp["boxes"], cols):
            patch.set_facecolor(cc)
        ax.set_xticks(range(1, len(D) + 1), labs, fontsize=7); ax.set_yscale("log"); ax.set_ylabel(nm)
        ax.grid(alpha=0.25, axis="y")
    axs[0].set_title("displacement", fontsize=10); axs[1].set_title("displacement gradient", fontsize=10)
    fig.suptitle("One Transolver-FiLM for 350 geometries: GG ($L^2$ loss, light) against GGH ($L^2$ + $H^1$ loss, "
                 "dark); 50 seen and 50 held-out classes", fontsize=10)
    fig.tight_layout(); _save(fig, sub, "errors_l2_h1"); plt.close(fig)
    # (3) paired per held-out class: H1 and L2 of GG against GGH
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, k, nm in zip(axs, ("mean_rel_H1", "mean_rel_L2"), ("$H^1$", "$L^2$")):
        allv = []
        for st, mk, cc in (("zeroshot", "s", GGH_COL["gg"]), ("finetune", "o", GGH_COL["ggh"])):
            xg = 100 * np.array([J(gg_out, st, c, k) for c in hc]); yh = 100 * np.array([J(out, st, c, k) for c in hc])
            ax.scatter(xg, yh, s=18, marker=mk, color=cc, label=names[st])
            allv += list(xg) + list(yh)
        lo, hi = 0.7 * min(allv), 1.4 * max(allv)
        t = np.geomspace(lo, hi, 10)
        ax.plot(t, t, "k-", lw=0.8, label="equal"); ax.plot(t, 0.5 * t, "k--", lw=0.8, label="half")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"GG: test {nm} error (%)"); ax.set_ylabel(f"GGH: test {nm} error (%)")
        ax.set_title(f"{nm} error, 50 held-out classes", fontsize=9); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); _save(fig, sub, "paired_gg_vs_ggh"); plt.close(fig)
    # (4) fine-tuning: loss terms against epoch; training time per class
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for st, cc in (("finetune", GGH_COL["ggh"]), ("scratch", "#555555")):
        Hs = np.array([J(out, st, c, "history") for c in hc])
        ep = Hs[0, :, 0]
        for col, ls, term in ((3, "-", "$L^2$"), (4, "--", "$H^1$")):
            q = np.percentile(Hs[:, :, col], [25, 50, 75], axis=0)
            axs[0].plot(ep, q[1], ls, color=cc, label=f"{names[st]}: {term} term (median)")
            axs[0].fill_between(ep, q[0], q[2], color=cc, alpha=0.12, lw=0)
    axs[0].set_yscale("log"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("GGH training loss term")
    axs[0].legend(fontsize=7, frameon=False); axs[0].set_title("100 samples per held-out class; band: quartiles",
                                                                fontsize=9)
    T = [[J(d, st, c, "train_seconds") for c in hc] for st in ("finetune", "scratch") for d in (gg_out, out)]
    lab = ["GG fine-tune", "GGH fine-tune", "GG scratch", "GGH scratch"]
    if have:
        T.append([json.load(open(nbp(c)))["train_seconds"] for c in have]); lab.append(f"NB FiLM ({len(have)})")
    axs[1].boxplot(T, widths=0.5); axs[1].set_xticks(range(1, len(T) + 1), lab, fontsize=8)
    axs[1].set_yscale("log"); axs[1].set_ylabel("training time per class (s, GPU)")
    axs[1].set_title("100 epochs, batch 8 (NB: 400 epochs, batch 1)", fontsize=9)
    fig.tight_layout(); _save(fig, sub, "training"); plt.close(fig)
    csv = os.path.join(out, "nvidia_smi.csv")
    if os.path.exists(csv):
        from omar_pfem.verification_agent import round_figures as RF
        RF.gpu([csv])
        for ext in ("png", "pdf"):
            src = os.path.join(FIG, "gpu", f"nvidia_smi.{ext}")
            if os.path.exists(src):
                os.makedirs(os.path.join(FIG, sub), exist_ok=True)
                os.replace(src, os.path.join(FIG, sub, f"gpu_utilisation.{ext}"))
        g = os.path.join(FIG, "gpu")
        if os.path.isdir(g) and not os.listdir(g):
            os.rmdir(g)
    _ggh_maps(plt, probe_dir, sub)


def _ggh_maps(plt, probe_dir, sub):
    """Maps of one probe sample per class (the second, as in the GG post-hoc maps)."""
    from matplotlib.colors import LogNorm  # noqa: F401 (used in both map figures)
    from matplotlib.tri import Triangulation
    from omar_pfem.verification_agent import round_ggh as H
    pj = os.path.join(probe_dir, "probe.json")
    if not os.path.exists(pj):
        print("GGH: no probe results (python -m omar_pfem.verification_agent.round_ggh probe); maps skipped")
        return
    P = json.load(open(pj))
    rows = {r["file"]: r for r in P["rows"]}
    picks = []
    for c in P["classes"]:
        fs = sorted(f for f in rows if rows[f]["class"] == c)
        picks.append(fs[1] if len(fs) > 1 else fs[0])
    models = (("gg_zeroshot", "GG zero-shot"), ("ggh_zeroshot", "GGH zero-shot"), ("gg_finetune", "GG fine-tuned"),
              ("ggh_finetune", "GGH fine-tuned"))
    # (a) von Mises: reference on the deformed shape, then |vm error| of the four models (one scale per row)
    fig, axs = plt.subplots(len(picks), 5, figsize=(19, 3.0 * len(picks)), squeeze=False)
    for i, f in enumerate(picks):
        Z = np.load(os.path.join(probe_dir, f))
        x, e, u, us = Z["x"], Z["e"], Z["u"], float(Z["us"])
        vref, _, o = H.von_mises(x, e, u * us, float(Z["E"]), float(Z["nu"]))
        nq = len(vref) // len(e)
        w = o["w"].reshape(-1, nq)
        emean = lambda v: np.nansum(v.reshape(-1, nq) * w, 1) / w.sum(1)
        vr = emean(vref)
        L = float(np.ptp(x, 0).max())
        mag = max(1.0, 0.05 * L / (np.abs(u).max() * us))
        dt = Triangulation(x[:, 0] + mag * us * u[:, 0], x[:, 1] + mag * us * u[:, 1], e[:, :3])
        tri = Triangulation(x[:, 0], x[:, 1], e[:, :3])
        ax = axs[i, 0]
        m = ax.tripcolor(dt, facecolors=vr, cmap="viridis", vmin=0, vmax=np.percentile(vr, 99.5))
        fig.colorbar(m, ax=ax, shrink=0.75)
        ax.set_title(f"{f[:-4]}: reference von Mises\n(deformed x{mag:.0f}, {len(x)} nodes, P2)", fontsize=8)
        errs = {}
        for k, _ in models:
            vm, inv, _ = H.von_mises(x, e, Z[k] * us, float(Z["E"]), float(Z["nu"]), o)
            bad = np.isnan(vm.reshape(-1, nq)).any(1)
            errs[k] = (100 * np.abs(emean(vm) - vr) / np.percentile(vr, 99.5), bad, inv)
        hi = max(np.nanpercentile(v[0][~v[1]], 99) for v in errs.values())
        lo = max(min(np.nanpercentile(v[0][~v[1]], 1) for v in errs.values()), hi * 1e-4)
        for j, (k, nm) in enumerate(models):
            ax = axs[i, j + 1]
            ev, bad, inv = errs[k]
            m = ax.tripcolor(tri, facecolors=np.clip(np.where(bad, np.nan, ev), lo, hi), cmap="magma",
                             norm=LogNorm(vmin=lo, vmax=hi))
            if bad.any():                     # inverted elements: markers at their centroids (too small to see)
                cxy = x[e[bad][:, :3]].mean(1)
                ax.plot(cxy[:, 0], cxy[:, 1], "o", ms=3, mfc="none", mec="#00c853", mew=0.8)
            fig.colorbar(m, ax=ax, shrink=0.75, extend="both")
            r = rows[f][k]
            ax.set_title(f"{nm}: |von Mises error| / ref. (%, log)\nrel. L1 {100 * r['rel_vm_L1']:.1f} %; "
                         f"inverted elements {int(bad.sum())} (green circles)", fontsize=8)
        for ax in axs[i]:
            ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Von Mises stress from the predicted displacement (neo-Hookean, plane strain): GG ($L^2$ loss) against "
                 "GGH ($L^2$ + $H^1$ loss) on locally solved samples of three held-out classes\n(error relative to the "
                 "99.5th percentile of the reference; log colour scale from the 1st to the 99th percentile of the "
                 "elements)", fontsize=10)
    fig.tight_layout(); _save(fig, sub, "maps_von_mises"); plt.close(fig)
    # (b) gradient error per element, log scale shared per row
    fig, axs = plt.subplots(len(picks), 4, figsize=(16, 3.0 * len(picks)), squeeze=False)
    for i, f in enumerate(picks):
        Z = np.load(os.path.join(probe_dir, f))
        x, e, u = Z["x"], Z["e"], Z["u"]
        from omar_pfem.verification_agent.no_zoo import fe_ops
        o = fe_ops(x, e)
        nq = o["Gx"].shape[0] // len(e)
        wq = o["w"]
        u2 = ((o["Gx"] @ u) ** 2 + (o["Gy"] @ u) ** 2).sum(1)
        ref = np.sqrt((u2 * wq).sum() / wq.sum())
        tri = Triangulation(x[:, 0], x[:, 1], e[:, :3])
        el = {}
        for k, _ in models:
            d = Z[k] - u
            g2 = ((o["Gx"] @ d) ** 2 + (o["Gy"] @ d) ** 2).sum(1)
            el[k] = 100 * np.sqrt((g2 * wq).reshape(-1, nq).sum(1) / wq.reshape(-1, nq).sum(1)) / ref
        hi = max(np.percentile(v, 99) for v in el.values())
        lo = max(min(np.percentile(v, 1) for v in el.values()), hi * 1e-4)
        for j, (k, nm) in enumerate(models):
            ax = axs[i, j]
            m = ax.tripcolor(tri, facecolors=np.clip(el[k], lo, hi), cmap="magma", norm=LogNorm(vmin=lo, vmax=hi))
            fig.colorbar(m, ax=ax, shrink=0.75, extend="both")
            r = rows[f][k]
            ax.set_title(f"{f[:-4]}, {nm}\nrel. L2 {100 * r['rel_L2']:.2f} %, rel. H1 {100 * r['rel_H1']:.1f} %",
                         fontsize=8)
            ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Gradient error per element / RMS |grad u| (%, log scale, one scale per row, limits at the 1st and 99th "
                 "percentile of the elements; the top 1 % are the smallest corner elements)", fontsize=10)
    fig.tight_layout(); _save(fig, sub, "maps_gradient_error"); plt.close(fig)


def main(what):
    if what == "al2":
        al2()
    elif what == "ggh":
        ggh()
