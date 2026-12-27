"""Figures of rounds NC, QC, TS, AP, MF, AL, GG (26 Dec 2026), from the stored results (figures rule).

    python -m omar_pfem.verification_agent.round_figures nc|qc|ts|ap|mf|al|gg|lpp|ncr

Recomputed here (stated in the figure captions): the NC case-study fields (one prediction: supports imposed, repaired,
one damped Newton step, exactly as round_ncqc.unit) and their von Mises stresses.
"""
import glob
import json
import os

import numpy as np

from omar_pfem.verification_agent import round_figures as RF

HERE = RF.HERE
SRC_C = {"cpu_0_ep5": "#c7c7c7", "cpu_0_ep20": "#9ecae1", "cpu_0_ep80": "#4292c6", "cpu_0_ep200": "#08306b",
         "paper_case": "#d1495b", "paper_movie_l2": "#f28e2b", "paper_movie_l2h1": "#59a14f"}
SRC_ORDER = ("cpu_0_ep5", "cpu_0_ep20", "cpu_0_ep80", "cpu_0_ep200", "paper_case", "paper_movie_l2", "paper_movie_l2h1")
SRC_NAME = {"cpu_0_ep5": "DeepONet, epoch 5", "cpu_0_ep20": "DeepONet, epoch 20", "cpu_0_ep80": "DeepONet, epoch 80",
            "cpu_0_ep200": "DeepONet, epoch 200", "paper_case": "paper operators (case study)",
            "paper_movie_l2": "paper Transolver ($L^2$)", "paper_movie_l2h1": "paper Transolver ($L^2$+$H^1$)"}
CNAME = {"B_nh_cook": "B (Cook panel)", "D_nh_two_holes": "D (two holes)", "E_nh_square_hole": "E (square hole)",
         "F_nh_notched_bar": "F (notched bar)", "G_nh_stepped_plate": "G (stepped plate)",
         "H_nh_beam_hole": "H (cantilever with hole)"}
CLS = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole")
SHORT = {c: c[0] for c in CLS}


def _loglog(ax):
    """Both axes logarithmic with plain tick labels (0.05, 0.1, 0.2) instead of powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.set_xscale("log"); ax.set_yscale("log")
    for a, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        dec = np.log10(max(lim) / max(min(lim), 1e-300))
        a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if dec <= 2.5 else (1,)))
        a.set_minor_formatter(NullFormatter())
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _src_color(s):
    return SRC_C.get(s, "#d1495b")


def _ncqc_rows():
    from omar_pfem.verification_agent import round_ncqc as R
    return R.load()


# ------------------------------------------------------------------ NC ------------------------------------------
def nc():
    plt = RF._plt()
    from omar_pfem.verification_agent import round_ncqc as R
    from omar_pfem.verification_agent import round_ncqc_score as S
    rows = [r for r in _ncqc_rows() if "corrected" in r]
    # 1: raw vs corrected, stress and L2
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for ax, m, lab in zip(axs, ("rel_L2", "stress_L2"), ("relative $L^2$ displacement error", "relative $L^2$ stress error")):
        present = {r["source"] for r in rows}
        for s in [x for x in SRC_ORDER if x in present] + sorted(present - set(SRC_ORDER)):
            R_ = [r for r in rows if r["source"] == s]
            ax.scatter([r["raw"][m] for r in R_], [r["corrected"][m] for r in R_], s=8, color=_src_color(s),
                       label=SRC_NAME.get(s, s), alpha=0.8)
        lo = min(min(r["corrected"][m] for r in rows), min(r["raw"][m] for r in rows))
        hi = max(max(r["corrected"][m] for r in rows), max(r["raw"][m] for r in rows))
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        _loglog(ax)
        ax.set_xlabel("operator prediction: " + lab); ax.set_ylabel("after one Newton step")
    axs[1].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Round NC: operator prediction vs one damped Newton step ({len(rows)} predictions)")
    RF._save(fig, "nc", "raw_vs_corrected"); plt.close(fig)
    # 2: ratio per measure, against the raw prediction and against the start of the step (supports imposed)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    k = len(R.MEASURES)
    for off, base, col, lab in ((-0.18, "raw", "#1f6fb4", "corrected / operator prediction"),
                                (0.18, "pred_bc", "#d1495b", "corrected / prediction with supports imposed")):
        data = [[r["corrected"][m] / r[base][m] for r in rows if r[base][m] > 0 and np.isfinite(r["corrected"][m])]
                for m in R.MEASURES]
        bp = ax.boxplot(data, positions=np.arange(1, k + 1) + off, widths=0.3, showfliers=False, patch_artist=True)
        for b in bp["boxes"]:
            b.set_facecolor(col); b.set_alpha(0.5)
        ax.plot([], [], "s", color=col, alpha=0.5, label=lab)
    ax.set_xticks(range(1, k + 1), R.MEASURES, rotation=20)
    ax.axhline(1, color="k", lw=0.8, ls="--"); ax.set_yscale("log"); ax.set_ylabel("error ratio")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Round NC: error ratio after the Newton step, every platform measure (boxes: quartiles, whiskers 1.5 IQR)")
    RF._save(fig, "nc", "ratio_by_measure"); plt.close(fig)
    # 3: cost-accuracy per class (best operator), FEM levels vs NC
    fx = S.fem_exact()
    fig, axs = plt.subplots(2, 6, figsize=(15, 5.2), sharey="row")
    for j, c in enumerate(CLS):
        best = [r for r in rows if r["class"] == c and r["source"] == "cpu_0_ep200"]
        for i, m in enumerate(("rel_L2", "stress_L2")):
            ax = axs[i, j]
            if not best:
                ax.set_axis_off()
                continue
            t = [np.median([r["timing"][f"fem{n}_seconds"] for r in best]) for n in R.LEVELS]
            e = [np.median([fx[(c, r["i"], n)][m] for r in best if (c, r["i"], n) in fx]) for n in R.LEVELS]
            ax.plot(t, e, "o-", color="#555555", label="FEM levels 2-8")
            for n, x, y in zip(R.LEVELS, t, e):
                ax.annotate(str(n), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.plot(np.median([r["nc_seconds"] for r in best]), np.median([r["corrected"][m] for r in best]), "s",
                    color="#d1495b", ms=8, label="operator + Newton step")
            ax.axhline(np.median([r["raw"][m] for r in best]), color="#1f6fb4", ls=":", label="operator alone")
            _loglog(ax)
            if i == 0:
                ax.set_title(CNAME[c])
        axs[0, 0].set_ylabel("displacement $L^2$"); axs[1, 0].set_ylabel("stress $L^2$")
    axs[0, 0].legend(fontsize=7)
    fig.supxlabel("seconds per sample (one CPU process, this machine)", fontsize=9)
    fig.suptitle("Round NC: cost and accuracy, CPU DeepONet epoch 200 (medians over the test samples)")
    RF._save(fig, "nc", "cost_accuracy"); plt.close(fig)
    _nc_case(plt)


def _nc_case(plt):
    """One prediction of class D (epoch 80, test 0): reference, prediction, NC field; von Mises and error maps."""
    import warnings
    warnings.filterwarnings("ignore")
    from matplotlib.tri import Triangulation
    from omar_pfem.verification_agent import no_qoi as Q
    from omar_pfem.verification_agent import round_ce as CE
    from omar_pfem.verification_agent import round_ncqc as R
    cls, src, i = "D_nh_two_holes", "cpu_0_ep80", 0
    f = os.path.join(HERE, "ce_runs", cls, "deeponet_cpu_seed0_ep80_pred.npz")
    if not os.path.exists(f):
        return
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
    prob, lev = CE.stored_level(cls, i, Z)
    pred = np.load(f)[f"pred_{i}"]
    u_bc = pred.copy(); u_bc[lev["fixed"]] = 0.0
    c, (up, uc) = CE.certify(prob, lev, u_bc, nodes, elems)
    q = R.QoI(cls, i, Z, up)
    alpha = next((a for a in R.ALPHAS if R.min_det(q, up + a * (uc - up)) > 0), 0.0)
    u_nc = up + alpha * (uc - up)
    sr = q.sr

    def vm_nodes(u):                      # element-mean von Mises from the quadrature points of the stored mesh
        _, G = sr.fields(u)
        _, vm = Q.cauchy(prob, G)
        ne = len(elems)
        return np.nanmean(vm.reshape(ne, -1), 1)
    tri = Triangulation(nodes[:, 0], nodes[:, 1], elems[:, :3])
    fields = (("reference", u_ref), ("operator", pred), (f"operator + one Newton step (alpha = {alpha:g})", u_nc))
    vref = vm_nodes(u_ref)
    vmax = np.nanpercentile(vref, 99.5)
    errs = {name: np.abs(vm_nodes(u) - vref) / vmax * 100 for name, u in fields[1:]}
    emax = max(5, max(np.nanpercentile(e, 99) for e in errs.values()))       # one colour scale for both error maps
    fig, axs = plt.subplots(2, 3, figsize=(13, 6))
    for j, (name, u) in enumerate(fields):
        ax = axs[0, j]
        t2 = Triangulation(nodes[:, 0] + u[:, 0], nodes[:, 1] + u[:, 1], elems[:, :3])
        pc = ax.tripcolor(t2, facecolors=vm_nodes(u), cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(f"{name}\nvon Mises stress, deformed", fontsize=10); ax.set_aspect("equal"); ax.axis("off")
        fig.colorbar(pc, ax=ax, shrink=0.7)
        ax = axs[1, j]
        if j == 0:
            pc = ax.tripcolor(tri, facecolors=np.zeros(len(elems)), cmap="Greys")
            ax.triplot(tri, lw=0.1, color="k"); ax.set_title(f"mesh ({len(nodes)} nodes, graded)", fontsize=10)
        else:
            err = errs[name]
            pc = ax.tripcolor(tri, facecolors=err, cmap="magma", vmin=0, vmax=emax)
            ax.set_title(f"|von Mises error|, % of reference max\n(largest {np.nanmax(err):.0f}%, colours clipped at {emax:.0f}%)",
                         fontsize=10)
            fig.colorbar(pc, ax=ax, shrink=0.7)
        ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle(f"Round NC case study: class D (two holes), test sample {i}, CPU DeepONet epoch 80 (fields recomputed)")
    fig.tight_layout()
    RF._save(fig, "nc", "case_D_ep80_test0"); plt.close(fig)


# ------------------------------------------------------------------ QC ------------------------------------------
def qc():
    plt = RF._plt()
    rows = [r for r in _ncqc_rows() if r.get("qc")]
    names = {"W": "strain energy W", "R": "reaction R", "pt": "point displacement", "vm": "local von Mises (disk)"}
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.1))
    for ax, k in zip(axs, ("W", "R", "pt", "vm")):
        allv = []
        for est, col, lab in (("fullstar", "#d1495b", "full* (Newton step)"), ("H8", "#1f6fb4", "coarse adjoint (level 8)")):
            e, x = [], []
            for r in rows:
                blk = r["qc"].get(est, {})
                v = blk.get(k) if isinstance(blk, dict) else None
                t = r["qc"]["true"][k]
                if v is None or not np.isfinite(v) or t == 0 or v == 0:
                    continue
                e.append(abs(t)); x.append(abs(v))
            if e:
                ax.scatter(e, x, s=6, color=col, alpha=0.6, label=lab)
                allv += e + x
        if not allv:
            continue
        xs = np.array([min(allv), max(allv)])
        ax.plot(xs, xs, "k--", lw=0.8); ax.plot(xs, 2 * xs, "k:", lw=0.6); ax.plot(xs, xs / 2, "k:", lw=0.6)
        _loglog(ax); ax.set_title(names[k])
        ax.set_xlabel("|true error| (needs the reference)")
    axs[0].set_ylabel("|estimate| (no reference)"); axs[0].legend(fontsize=7)
    fig.suptitle("Round QC: goal-oriented error estimates against the true QoI errors (dotted: factor 2)", y=1.02)
    RF._save(fig, "qc", "estimate_vs_true"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, col in zip(("W", "R", "pt", "vm"), ("#1b9e77", "#d95f02", "#7570b3", "#e7298a")):
        th = [r["qc"]["fullstar"][k] / r["qc"]["true"][k] for r in rows
              if r["qc"]["true"][k] != 0 and np.isfinite(r["qc"]["fullstar"][k])]
        th = np.clip(th, 1e-2, 1e2)
        ax.hist(np.log10(th), bins=60, histtype="step", color=col, label=names[k])
    ax.axvspan(np.log10(0.5), np.log10(2), color="#999999", alpha=0.2)
    ax.set_xlabel("log10 effectivity (estimate / true), full*"); ax.set_ylabel("predictions"); ax.legend(fontsize=7)
    ax.set_title("Round QC: effectivity of full* (shaded: within a factor of 2; ratios beyond\n"
                 "100 or below 1/100, or of opposite sign, are drawn at the edges)", fontsize=10)
    RF._save(fig, "qc", "effectivity_hist"); plt.close(fig)


# ------------------------------------------------------------------ TS ------------------------------------------
def ts():
    plt = RF._plt()
    from omar_pfem.verification_agent import round_ts as T
    rows = _ncqc_rows()
    tab = T.table(rows)
    test = [t for t in tab if t["class"] in T.TEST]
    cal = [t for t in tab if t["class"] in T.CAL]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (m, tau) in zip(axs, T.CASES):
        for S_, col, lab in ((cal, "#1f6fb4", "calibration B, D, E"), (test, "#d1495b", "test F, G, H")):
            e = np.array([t["eta"] for t in S_]); x = np.array([t[f"nc_{m}"] for t in S_])
            ax.plot(T.GRID, [np.mean((e <= g) & (x > tau)) for g in T.GRID], color=col, label=lab + ": risk")
            ax.plot(T.GRID, [np.mean(e <= g) for g in T.GRID], color=col, ls=":", label=lab + ": accepted")
        lam = T.ltt(np.array([t["eta"] for t in cal]), np.array([t[f"nc_{m}"] for t in cal]), tau)
        if lam:
            ax.axvline(lam, color="k", lw=0.8)
        ax.axhline(T.ALPHA, color="#999999", ls="--", lw=0.8)
        ax.set_xscale("log"); ax.set_title(f"{m} <= {tau:g}"); ax.set_xlabel("threshold on the certificate $\\eta$")
    axs[0].set_ylabel("share of queries"); axs[0].legend(fontsize=6)
    for ax in axs:
        ax.xaxis.set_major_formatter(__import__("matplotlib.ticker", fromlist=["x"]).FuncFormatter(lambda v, _: f"{v:g}"))
    fig.suptitle("Round TS: risk (accepted and above the tolerance) and acceptance against the threshold; "
                 "vertical line: Learn-then-Test threshold from B, D, E; dashed: alpha", y=1.04)
    RF._save(fig, "ts", "risk_vs_lambda"); plt.close(fig)
    sc = os.path.join(HERE, "ts_score.json")
    if os.path.exists(sc):
        d = json.load(open(sc))["class_shift"]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        k = list(d)
        lab = {"rel_L2": "displacement $L^2$", "stress_L2": "stress $L^2$"}
        names = [f"{lab[x.rsplit('_', 1)[0]]} $\\leq$ {float(x.rsplit('_', 1)[1]) * 100:g}%" for x in k]
        b1 = ax.bar(np.arange(len(k)) - 0.2, [d[x]["cost_over_reference"] for x in k], 0.4,
                    color="#1f6fb4", label="trust-or-solve policy (operator + Newton step, else reference)")
        ax.bar(np.arange(len(k)) + 0.2, [d[x]["oracle_fem_mean_s"] / d[x]["reference_mean_s"] for x in k], 0.4,
               color="#f28e2b", label="cheapest FEM level 2-8 that meets the tolerance (hindsight, not attainable)")
        for j, x in enumerate(k):
            ax.annotate(f"risk {d[x]['test_risk']:.3f}\naccepted {d[x]['accept_share'] * 100:.0f}%",
                        (j - 0.2, d[x]["cost_over_reference"]), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(k)), names); ax.set_ylabel("mean cost / always solving the reference")
        ax.set_ylim(0, 1.15); ax.legend(fontsize=7, loc="upper left")
        ax.set_title("Round TS, class shift (calibrated on B, D, E; tested on F, G, H; alpha = 0.1)", fontsize=10)
        RF._save(fig, "ts", "cost"); plt.close(fig)


# ------------------------------------------------------------------ AP ------------------------------------------
def ap():
    plt = RF._plt()
    from omar_pfem.verification_agent import round_ap as A
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, arch in zip(axs[:2], ("deeponet", "transolver_film")):
        X, y, _ = A.dataset(arch, 1000)
        if len(y) < 10:
            continue
        L = A.loo(X, y)
        ax.scatter(100 * 10 ** y, 100 * 10 ** L["pred"], s=10, color=RF.C[arch])
        lo, hi = 100 * 10 ** min(y.min(), L["pred"].min()), 100 * 10 ** max(y.max(), L["pred"].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        _loglog(ax)
        ax.set_title(f"{RF.NAME[arch]}, 1000 samples\nleave-one-out $R^2$ {L['r2']:.2f} ({len(y)} classes)")
        ax.set_xlabel("true test error (rel. $L^2$, %)"); ax.set_ylabel("predicted before training (%)")
    pts = []
    for d in sorted(glob.glob(os.path.join(A.FINAL, "*_generated"))):
        c = os.path.basename(d)
        t = {n: A.target(c, "deeponet", n) for n in (100, 250, 1000)}
        if None not in t.values():
            b = (t[250] - t[100]) / (np.log10(250) - np.log10(100))
            pts.append((100 * 10 ** t[1000], 100 * 10 ** (t[250] + b * (np.log10(1000) - np.log10(250)))))
    if pts:
        p = np.array(pts)
        axs[2].scatter(p[:, 0], p[:, 1], s=10, color="#555555")
        lo, hi = p.min(), p.max()
        axs[2].plot([lo, hi], [lo, hi], "k--", lw=0.8)
        _loglog(axs[2])
        axs[2].set_title(f"DeepONet: 1000-sample error extrapolated\nfrom 100 and 250 samples ({len(p)} classes)")
        axs[2].set_xlabel("true test error (%)"); axs[2].set_ylabel("extrapolated (%)")
    note = "interim" if not os.path.exists(os.path.join(HERE, "ap_score.json")) else "final"
    fig.suptitle(f"Round AP ({note}): operator accuracy predicted before training (ridge on class features)", y=1.04)
    fig.tight_layout()
    RF._save(fig, "ap", "predicted_vs_true"); plt.close(fig)


# ------------------------------------------------------------------ MF ------------------------------------------
def mf():
    plt = RF._plt()
    from omar_pfem.verification_agent import round_mf as M
    T, K = {}, {}
    for c in M.CLASSES:
        for cfg in M.CONFIGS:
            R_ = [json.load(open(f)) for f in glob.glob(os.path.join(M.OUT, c, f"{cfg}_seed*.json"))]
            if R_:
                T[(c, cfg)] = {m: np.mean([r["qoi_summary"][m]["mean"] for r in R_]) for m in ("rel_L2", "stress_L2")}
                K[c] = R_[0].get("k")
    if not T:
        return
    # the pre-registered comparisons side by side: reference labels only (grey), the cost-matched reference arm
    # (blue) and the arm that uses level-8 labels (red)
    groups = (("F25", "F25k", "MF25"), ("F50", "F50k", "MF50"), ("Fk", "L8"))
    col = {"F25": "#b0b0b0", "F50": "#b0b0b0", "F25k": "#1f6fb4", "F50k": "#1f6fb4", "Fk": "#1f6fb4",
           "MF25": "#d1495b", "MF50": "#d1495b", "L8": "#d1495b"}
    x, xt, xl = [], [], []
    pos = 0.0
    for g in groups:
        for cfg in g:
            x.append((cfg, pos)); pos += 1
        xt.append(pos - (len(g) + 1) / 2); xl.append(" / ".join(g)); pos += 0.8
    cls = [c for c in M.CLASSES if any((c, cfg) in T for cfg in M.CONFIGS)]
    fig, axs = plt.subplots(2, len(cls), figsize=(2.9 * len(cls) + 1, 5.6), squeeze=False)
    for j, c in enumerate(cls):
        for i, m in enumerate(("rel_L2", "stress_L2")):
            ax = axs[i, j]
            for cfg, xp in x:
                v = T.get((c, cfg), {}).get(m, np.nan) * 100
                ax.bar(xp, v, 0.8, color=col[cfg])
                ax.text(xp, v, cfg, rotation=90, ha="center", va="bottom", fontsize=6)
            ax.set_xticks([]); ax.margins(y=0.25)
            if j == 0:
                ax.set_ylabel(("displacement" if m == "rel_L2" else "stress") + " $L^2$ error (%)")
            if i == 0:
                ax.set_title(f"{SHORT.get(c, c)} ({c.split('_', 2)[2].replace('_', ' ')}), k = {K.get(c)}", fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#b0b0b0", label="reference labels (25 or 50)"),
                        Patch(color="#1f6fb4", label="reference labels at the cost of the level-8 labels (+k, or k)"),
                        Patch(color="#d1495b", label="with the level-8 labels (MF: pretrain + fine-tune; L8: level-8 only)")],
               loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Round MF: mean test error over the 25 test samples, mean of 2 seeds "
                 "(k = reference labels that cost as much as the level-8 labels)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    RF._save(fig, "mf", "configs"); plt.close(fig)
    # paper version: displacement only, 2 x 3 classes, readable at text width
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.2), squeeze=False)
    for ax, c in zip(axs.ravel(), cls):
        for cfg, xp in x:
            v = T.get((c, cfg), {}).get("rel_L2", np.nan) * 100
            ax.bar(xp, v, 0.8, color=col[cfg])
            ax.text(xp, v, cfg, rotation=90, ha="center", va="bottom", fontsize=7)
        ax.set_xticks([]); ax.margins(y=0.22)
        ax.set_title(f"{SHORT.get(c, c)} ({c.split('_', 2)[2].replace('_', ' ')}), k = {K.get(c)}", fontsize=10)
    for ax in axs[:, 0]:
        ax.set_ylabel("displacement $L^2$ error (%)")
    for ax in axs.ravel()[len(cls):]:
        ax.set_visible(False)
    fig.legend(handles=[Patch(color="#b0b0b0", label="reference labels (25 or 50)"),
                        Patch(color="#1f6fb4", label="reference labels at the cost of the level-8 labels (+k, or k)"),
                        Patch(color="#d1495b", label="with the level-8 labels (MF: pretrain + fine-tune; L8: only)")],
               loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    RF._save(fig, "mf", "configs_displacement"); plt.close(fig)
    ph = os.path.join(M.HERE, "mf_posthoc.json")
    if not os.path.exists(ph):
        return
    P = json.load(open(ph))      # POST HOC (round_mf_posthoc): error of the level-8 labels vs the operators' errors
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    xs = np.arange(len(M.CLASSES))
    bars = (("level-8 labels themselves (FEM level 8 vs reference, 25 test samples)", "#b0b0b0",
             lambda c, m: P["level8_label_error"][c][m + "_mean"]),
            ("operator trained on the 100 level-8 labels (L8)", "#d1495b", lambda c, m: T[(c, "L8")][m]),
            ("operator trained on 50 + k reference labels (F50k)", "#1f6fb4", lambda c, m: T[(c, "F50k")][m]))
    for ax, m, nm in zip(axs, ("rel_L2", "stress_L2"), ("displacement", "stress")):
        for j, (lb, cl, f) in enumerate(bars):
            ax.bar(xs + (j - 1) * 0.27, [100 * f(c, m) for c in M.CLASSES], 0.27, color=cl, label=lb)
        ax.set_yscale("log"); ax.set_ylabel(f"mean {nm} $L^2$ error (%)")
        ax.set_xticks(xs, [f"{SHORT.get(c, c)}\nk = {K.get(c)}" for c in M.CLASSES])
        ax.set_title(f"{nm}", fontsize=10)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=8, frameon=False)
    rd = [v["operator_L8_over_label_rel_L2"] for v in P["operator_over_label_error"].values()]
    rs = [v["operator_L8_over_label_stress_L2"] for v in P["operator_over_label_error"].values()]
    fig.suptitle(f"Round MF, post hoc: the operator trained on the level-8 labels (L8) has a {min(rd):.1f} to {max(rd):.0f} "
                 f"times larger displacement error\nand a {min(rs):.0f} to {max(rs):.0f} times larger stress error than "
                 "the labels themselves: the operator, not the label, sets the test error", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    RF._save(fig, "mf", "label_vs_operator_error"); plt.close(fig)


# ------------------------------------------------------------------ AL ------------------------------------------
def al():
    plt = RF._plt()
    from omar_pfem.verification_agent import round_al as AL
    col = {"random": "#555555", "certificate": "#d1495b", "ensemble": "#1f6fb4"}
    lab = {"random": "random", "certificate": "largest certificate eta (round CE)",
           "ensemble": "largest disagreement of two models"}
    D = {}
    for c in AL.CLASSES:
        for s in AL.STRATEGIES:
            H = [json.load(open(f))["history"] for f in sorted(glob.glob(os.path.join(AL.OUT, c, f"{s}_seed*.json")))]
            if H:
                D[(c, s)] = H
    cls = [c for c in AL.CLASSES if any((c, s) in D for s in AL.STRATEGIES)]
    if not cls:
        return
    def panel(ax, c):
        for s in AL.STRATEGIES:
            if (c, s) not in D:
                continue
            H = D[(c, s)]
            n = [h["n_labels"] for h in H[0]]
            Y = np.array([[h["test_rel_L2_mean"] for h in hh] for hh in H]) * 100
            ax.plot(n, Y.mean(0), "o-", color=col[s], label=f"{lab[s]} ({len(H)} seeds)", ms=4)
            if len(H) > 1:   # the spread of the seeds, not a confidence interval
                ax.fill_between(n, Y.min(0), Y.max(0), color=col[s], alpha=0.12, lw=0)
            ax.set_xticks(n)
        ax.set_title(f"{SHORT.get(c, c)} ({c.split('_', 2)[2].replace('_', ' ')})", fontsize=9)

    fig, axs = plt.subplots(1, len(cls), figsize=(2.9 * len(cls) + 1.2, 3.8), squeeze=False)
    for ax, c in zip(axs[0], cls):
        panel(ax, c)
        ax.set_xlabel("labelled training samples")
    axs[0, 0].set_ylabel("mean test displacement $L^2$ error (%)")
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Round AL: test error against the number of labels for three ways to choose the next 10 labels "
                 "(line: mean of the seeds; band: their range)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    RF._save(fig, "al", "learning_curves"); plt.close(fig)
    if len(cls) == 6:                                   # the paper version: 2 x 3, larger type
        fig, axs = plt.subplots(2, 3, figsize=(9.2, 6.0))
        for ax, c in zip(axs.ravel(), cls):
            panel(ax, c)
        for ax in axs[1]:
            ax.set_xlabel("labelled training samples")
        for ax in axs[:, 0]:
            ax.set_ylabel("test $L^2$ error (%)")
        h_, l_ = axs[0, 0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        RF._save(fig, "al", "learning_curves_grid"); plt.close(fig)


# ------------------------------------------------------------------ GG ------------------------------------------
def gg():
    plt = RF._plt()
    from omar_pfem.verification_agent import round_gg as G
    p = os.path.join(G.OUT, "pretrain.json")
    if not os.path.exists(p):
        return
    pr = json.load(open(p))
    h = np.array(pr["history"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    axs[0].plot(h[:, 0], h[:, 1], "o-"); axs[0].set_yscale("log"); axs[0].set_xlabel("epoch")
    axs[0].set_ylabel("training loss (rel. L2)"); axs[0].set_title(f"pretraining: {pr['n_samples']} samples")
    axs[1].plot(np.cumsum(h[:, 2]) / 3600, h[:, 1], "o-"); axs[1].set_yscale("log"); axs[1].set_xlabel("hours")
    axs[1].set_title(f"{pr['host'].split('.')[0]}, peak GPU memory {pr['peak_gpu_mb'] / 1024:.1f} GiB")
    RF._save(fig, "gg", "pretrain_curve"); plt.close(fig)
    tc, hc, sc = G.class_lists()
    path = lambda st, c: os.path.join(G.OUT, st, f"{c}.json")
    J = lambda st, c, k="mean_rel_L2": json.load(open(path(st, c)))[k] if os.path.exists(path(st, c)) else np.nan
    fig, ax = plt.subplots(figsize=(8, 3.8))
    data = [[J("seen", c) for c in sc], [J("zeroshot", c) for c in hc], [J("finetune", c) for c in hc],
            [J("scratch", c) for c in hc]]
    ax.boxplot([[x for x in d if np.isfinite(x)] or [np.nan] for d in data], showfliers=True)
    ax.set_xticks(range(1, 5), ["seen classes", "unseen: zero-shot", "unseen: fine-tuned (100)", "unseen: scratch (100)"])
    ax.set_yscale("log"); ax.set_ylabel("mean test rel. L2 per class")
    RF._save(fig, "gg", "errors"); plt.close(fig)
    if not all(os.path.exists(path(st, c)) for st, cl in (("seen", sc), ("zeroshot", hc), ("finetune", hc),
                                                          ("scratch", hc)) for c in cl):
        return
    nbp = lambda c, a: os.path.join(HERE, "nb_runs", "final", c, f"{a}_n100.json")
    nbv = lambda c, a, k: json.load(open(nbp(c, a)))["other_meshes"]["test200"][k]
    have = [c for c in hc if os.path.exists(nbp(c, "transolver_film"))]
    hdon = [c for c in hc if os.path.exists(nbp(c, "deeponet"))]
    # (1) L2 and H1 per stage, with round NB's per-class operators (n = 100) on the held-out classes that have them
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    labels = ["GG seen\n(50)", "GG zero-shot\n(50)", "GG fine-tuned\n(50)", "GG scratch\n(50)",
              f"NB FiLM\n({len(have)})", f"NB DeepONet\n({len(hdon)})"]
    for ax, k, nm in zip(axs, ("mean_rel_L2", "mean_rel_H1"), ("relative $L^2$ error", "relative $H^1$-seminorm error")):
        D = [[J("seen", c, k) for c in sc], [J("zeroshot", c, k) for c in hc], [J("finetune", c, k) for c in hc],
             [J("scratch", c, k) for c in hc], [nbv(c, "transolver_film", k) for c in have],
             [nbv(c, "deeponet", k) for c in hdon]]
        bp = ax.boxplot([np.array(d) * 100 for d in D], showfliers=True, patch_artist=True, widths=0.6)
        for patch, cc in zip(bp["boxes"], ["#9ecae1"] * 4 + ["#fdae6b"] * 2):
            patch.set_facecolor(cc)
        ax.set_xticks(range(1, 7), labels, fontsize=8); ax.set_yscale("log"); ax.set_ylabel(nm + " per class (%)")
    axs[0].set_title("displacement")
    axs[1].set_title("displacement gradient (GG trained with an $L^2$ loss, NB with $L^2+H^1$)")
    fig.suptitle("Round GG: one Transolver-FiLM for 350 geometries (blue) against per-class operators of round NB "
                 "(orange, held-out classes with a result)", fontsize=10)
    fig.tight_layout()
    RF._save(fig, "gg", "errors_l2_h1"); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.9))     # the paper version: no title, larger type
    short = ["seen", "zero-\nshot", "fine-\ntuned", "scratch", f"NB FiLM\n({len(have)})", f"NB Deep-\nONet ({len(hdon)})"]
    for ax, k, nm in zip(axs, ("mean_rel_L2", "mean_rel_H1"), ("$L^2$ error per class (%)", "$H^1$ error per class (%)")):
        D = [[J("seen", c, k) for c in sc], [J("zeroshot", c, k) for c in hc], [J("finetune", c, k) for c in hc],
             [J("scratch", c, k) for c in hc], [nbv(c, "transolver_film", k) for c in have],
             [nbv(c, "deeponet", k) for c in hdon]]
        bp = ax.boxplot([np.array(d) * 100 for d in D], showfliers=True, patch_artist=True, widths=0.6)
        for patch, cc in zip(bp["boxes"], ["#9ecae1"] * 4 + ["#fdae6b"] * 2):
            patch.set_facecolor(cc)
        ax.set_xticks(range(1, 7), short, fontsize=9); ax.set_yscale("log"); ax.set_ylabel(nm, fontsize=10)
    axs[0].set_title("displacement", fontsize=10); axs[1].set_title("displacement gradient", fontsize=10)
    fig.tight_layout()
    RF._save(fig, "gg", "errors_l2_h1_paper"); plt.close(fig)
    # (2) paired: GG against NB FiLM on the same held-out classes
    if have:
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        x = np.array([nbv(c, "transolver_film", "mean_rel_L2") for c in have]) * 100
        for st, cc, mk in (("zeroshot", "#9ecae1", "s"), ("finetune", "#1f6fb4", "o")):
            y = np.array([J(st, c) for c in have]) * 100
            ax.scatter(x, y, s=22, color=cc, marker=mk, label=f"GG {st.replace('zeroshot', 'zero-shot').replace('finetune', 'fine-tuned (100)')}")
        ys = np.array([J(st, c) for st in ("zeroshot", "finetune") for c in have]) * 100
        xl, yl = (0.7 * x.min(), 1.4 * x.max()), (0.7 * min(ys.min(), x.min()), 1.4 * ys.max())
        t = np.geomspace(xl[0], xl[1], 10)
        ax.plot(t, t, "k-", lw=0.8, label="equal"); ax.plot(t, 2 * t, "k--", lw=0.8, label="twice NB")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*xl); ax.set_ylim(*yl)
        ax.set_xlabel("NB per-class FiLM, n = 100: test $L^2$ error (%)"); ax.set_ylabel("GG: test $L^2$ error (%)")
        ax.set_title(f"same {len(have)} held-out classes", fontsize=9); ax.legend(fontsize=8)
        fig.tight_layout(); RF._save(fig, "gg", "paired_vs_nb"); plt.close(fig)
    # (3) training: fine-tune against scratch (loss against epoch), time per class against NB FiLM
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for st, cc in (("finetune", "#1f6fb4"), ("scratch", "#555555")):
        H = np.array([json.load(open(path(st, c)))["history"] for c in hc])        # (classes, epochs, 3)
        ep = H[0, :, 0]
        q = np.percentile(H[:, :, 1], [25, 50, 75], axis=0)
        axs[0].plot(ep, q[1], color=cc, label=f"{st.replace('finetune', 'fine-tuned from the pooled model')} "
                    "(median of 50 classes)")
        axs[0].fill_between(ep, q[0], q[2], color=cc, alpha=0.15, lw=0)
    axs[0].set_yscale("log"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("training loss (rel. $L^2$)")
    axs[0].legend(fontsize=8); axs[0].set_title("100 samples per held-out class; band: quartiles", fontsize=9)
    T = [[J("finetune", c, "train_seconds") for c in hc], [J("scratch", c, "train_seconds") for c in hc]]
    lab = ["GG fine-tune\n(100 ep., batch 8)", "GG scratch\n(100 ep., batch 8)"]
    if have:
        T.append([json.load(open(nbp(c, "transolver_film")))["train_seconds"] for c in have])
        lab.append(f"NB FiLM\n(400 ep., batch 1; {len(have)})")
    axs[1].boxplot(T, widths=0.5); axs[1].set_xticks(range(1, len(T) + 1), lab, fontsize=8)
    axs[1].set_yscale("log"); axs[1].set_ylabel("training time per class (s, GPU)")
    axs[1].set_title("pretraining once: %.1f h on %s" % (pr["train_seconds"] / 3600, pr["host"].split(".")[0]),
                     fontsize=9)
    fig.tight_layout(); RF._save(fig, "gg", "training"); plt.close(fig)
    csv = os.path.join(G.OUT, "nvidia_smi.csv")
    if os.path.exists(csv):                             # RF.gpu names the figure after the csv: keep it in gg/
        RF.gpu([csv])
        for ext in ("png", "pdf"):
            src = os.path.join(HERE, "figures", "gpu", f"nvidia_smi.{ext}")
            if os.path.exists(src):
                os.replace(src, os.path.join(HERE, "figures", "gg", f"gpu_utilisation.{ext}"))
        g = os.path.join(HERE, "figures", "gpu")
        if os.path.isdir(g) and not os.listdir(g):
            os.rmdir(g)
    gg_posthoc_maps(plt)


def gg_posthoc_maps(plt):
    """POST HOC (round_gg_posthoc): zero-shot predictions of locally solved samples of held-out classes."""
    from matplotlib.tri import Triangulation
    from omar_pfem.verification_agent import no_zoo as NZ
    from omar_pfem.verification_agent import round_gg_posthoc as GP
    jp = os.path.join(HERE, "gg_posthoc.json")
    if not os.path.exists(jp):
        return
    R = json.load(open(jp))
    rows = R["probe"]
    # noise decomposition per probe sample
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = np.arange(len(rows))
    for k, (key, cc, nm) in enumerate((("raw", "#555555", "as predicted"),
                                       ("midside_removed", "#9ecae1", "midside noise removed"),
                                       ("vertex_smoothed", "#1f6fb4", "and vertex noise smoothed"))):
        ax.bar(xs + (k - 1) * 0.27, [100 * r[key]["rel_H1"] for r in rows], 0.27, color=cc, label=f"$H^1$: {nm}")
    ax.plot(xs, [100 * r["raw"]["rel_L2"] for r in rows], "rv", label="$L^2$ as predicted (changes < %.0f%%)"
            % (100 * R["probe_summary"]["L2_change_max_rel"] + 0.5))
    ax.set_xticks(xs, [r["file"][:-4].replace("_generated", "") for r in rows], fontsize=8, rotation=30)
    ax.set_ylabel("relative error (%)"); ax.set_yscale("log"); ax.legend(fontsize=8, ncol=2)
    ax.set_title("POST HOC: zero-shot GG on locally solved samples of three held-out classes (lowest, median, highest "
                 "zero-shot error): node-to-node noise in the $H^1$ error", fontsize=9)
    fig.tight_layout(); RF._save(fig, "gg", "posthoc_h1_noise"); plt.close(fig)
    # maps: one sample of each probe class
    cls = sorted({r["class"] for r in rows}, key=lambda c: [r["class"] for r in rows].index(c))
    fig, axs = plt.subplots(len(cls), 4, figsize=(16, 2.9 * len(cls)), squeeze=False)
    for i, c in enumerate(cls):
        Z = np.load(os.path.join(GP.OUT, f"{c}_1.npz"))
        x, e, u, pd, us = Z["x"], Z["e"], Z["u"], Z["pred"], float(Z["us"])
        d = pd - u
        tri = Triangulation(x[:, 0], x[:, 1], e[:, :3])
        L = float(np.ptp(x, 0).max())
        mag = max(1.0, 0.05 * L / (np.abs(u).max() * us))
        dt = Triangulation(x[:, 0] + mag * us * u[:, 0], x[:, 1] + mag * us * u[:, 1], e[:, :3])
        ax = axs[i, 0]; ax.triplot(tri, lw=0.15, color="#555555"); ax.set_title(f"{c}: mesh ({len(x)} nodes, P2)",
                                                                               fontsize=8)
        ax = axs[i, 1]; m = ax.tripcolor(dt, np.linalg.norm(u, axis=1) * us, shading="gouraud", cmap="viridis")
        fig.colorbar(m, ax=ax, shrink=0.8); ax.set_title(f"reference |u| on the deformed shape (x{mag:.0f})", fontsize=8)
        ax = axs[i, 2]; m = ax.tripcolor(tri, 100 * np.linalg.norm(d, axis=1) / np.abs(u).max(), shading="gouraud",
                                         cmap="magma")
        l2, h1 = GP._errs(d, u, NZ.fe_ops(x, e))
        fig.colorbar(m, ax=ax, shrink=0.8); ax.set_title(f"zero-shot |error| / max|u| (%); rel. L2 {100 * l2:.2f} %",
                                                         fontsize=8)
        o = NZ.fe_ops(x, e)
        nq = o["Gx"].shape[0] // len(e)
        g2 = ((o["Gx"] @ d) ** 2 + (o["Gy"] @ d) ** 2).sum(1)
        u2 = ((o["Gx"] @ u) ** 2 + (o["Gy"] @ u) ** 2).sum(1)
        w = o["w"]
        el = np.sqrt((g2 * w).reshape(-1, nq).sum(1) / w.reshape(-1, nq).sum(1)) / np.sqrt((u2 * w).sum() / w.sum())
        from matplotlib.colors import LogNorm
        ax = axs[i, 3]; m = ax.tripcolor(tri, facecolors=100 * el, cmap="magma",
                                         norm=LogNorm(vmin=max(np.percentile(100 * el, 1), 1e-3), vmax=(100 * el).max()))
        fig.colorbar(m, ax=ax, shrink=0.8)
        ax.set_title(f"gradient error per element / RMS |grad u| (%, log); rel. H1 {100 * h1:.1f} %", fontsize=8)
        for ax in axs[i]:
            ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("POST HOC: zero-shot predictions of the pooled GG model on held-out classes (samples solved locally "
                 "at the NB reference level)", fontsize=10)
    fig.tight_layout(); RF._save(fig, "gg", "posthoc_maps"); plt.close(fig)


# ------------------------------------------------------------------ LP post hoc -----------------------------------
def lpp():
    """POST HOC (round_lp_posthoc): at which mesh level and load the excluded classes lose stability."""
    plt = RF._plt()
    import collections
    BAD = ("unstable", "collapse")
    pairs, kinds = collections.Counter(), collections.Counter()
    for f in sorted(glob.glob(os.path.join(HERE, "lp_runs", "*.json"))):
        r = json.load(open(f))
        if r["outcome"] != "limited":
            continue
        k = set()
        for row in r["rows"]:
            n = row["level"]
            a, b = row.get(f"L{n}", {}), row.get(f"L{2 * n}", {})
            ba, bb = a.get("status") in BAD, b.get("status") in BAD
            if ba and bb:
                k.add("both")
                if a.get("lam_ok") is not None and b.get("lam_ok") is not None:
                    pairs[(a["lam_ok"], b["lam_ok"])] += 1
            elif ba:
                k.add("n")
            elif bb:
                k.add("2n")
        kinds["at both levels" if "both" in k else ("finer level only" if k == {"2n"} else
                                                    ("coarser level only" if k == {"n"} else "other"))] += 1
    if not kinds:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    lab = ["finer level only", "at both levels", "coarser level only"]
    axs[0].bar(lab, [kinds.get(x, 0) for x in lab], color=["#d1495b", "#f28e2b", "#1f6fb4"])
    for i, x in enumerate(lab):
        axs[0].annotate(str(kinds.get(x, 0)), (i, kinds.get(x, 0)), ha="center", va="bottom")
    axs[0].set_ylabel("limited classes (all with a singular corner)")
    axs[0].set_title(f"Where the {sum(kinds.values())} limited classes lose stability\n(first candidate, levels n and 2n)")
    xy = np.array(list(pairs)); c = np.array(list(pairs.values()))
    axs[1].scatter(xy[:, 0], xy[:, 1], s=8 + 4 * c, color="#d1495b", alpha=0.6)
    axs[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[1].set_xlabel("last stable load fraction at level n"); axs[1].set_ylabel("last stable load fraction at level 2n")
    axs[1].set_title(f"Same pilot point unstable at both levels ({c.sum()} points;\nmarker area ~ number of points)")
    axs[1].set_xlim(-0.03, 1.03); axs[1].set_ylim(-0.03, 1.03); axs[1].set_aspect("equal")
    fig.suptitle("Round LP, post hoc: refinement lowers the load at which stability is lost", y=1.03)
    fig.tight_layout()
    RF._save(fig, "lp", "posthoc_levels"); plt.close(fig)


def ncr():
    """POST HOC (round_nc_reaction_check): errors along damped Newton steps from the supports-imposed prediction."""
    f = os.path.join(HERE, "nc_reaction_check.json")
    if not os.path.exists(f):
        return
    plt = RF._plt()
    R = json.load(open(f))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m, lab in ((axs[0], "reaction", "relative reaction error"), (axs[1], "rel_L2", "displacement rel. $L^2$ error")):
        for j, u in enumerate(R["units"]):
            st = [s for s in u["steps"] if "errors" in s]
            k = [s["step"] for s in st]
            v = [max(s["errors"][m], 1e-16) for s in st]
            ax.semilogy(k, v, "-o", ms=3, lw=1, color=plt.cm.tab20(j % 20),
                        label=f"{SHORT.get(u['class'], u['class'])} {u['source'].replace('cpu_0_', '')} #{u['i']}")
        ax.axhline(R["pass_threshold"], color="k", ls="--", lw=0.8)
        ax.set_xlabel("Newton steps (0 = supports imposed, repaired)"); ax.set_ylabel(lab)
        kmax = max(len(u["steps"]) for u in R["units"])
        ax.set_xticks(range(0, kmax)); ax.set_xlim(-0.5, kmax - 0.5)
    nst = sum(u.get("stuck", False) for u in R["units"])
    axs[0].set_title(f"Reaction error: {sum(u['passes'] for u in R['units'])} of {len(R['units'])} below "
                     f"{R['pass_threshold']:g} (limit {R['max_steps']} steps);\n{nst} stop at step 1 or 2: no damped "
                     f"step down to 1/8 keeps det F > 0", fontsize=10)
    axs[1].set_title("Displacement error along the same steps", fontsize=10)
    axs[1].legend(fontsize=6.5, ncol=2, loc="upper right")
    fig.suptitle("Round NC, post hoc check: where Newton can continue, every measure converges to the reference "
                 "(reaction to 1e-11 or below)", y=1.02)
    fig.tight_layout()
    RF._save(fig, "nc", "reaction_check"); plt.close(fig)


def main(what):
    {"nc": nc, "qc": qc, "ts": ts, "ap": ap, "mf": mf, "al": al, "gg": gg, "lpp": lpp, "ncr": ncr}[what]()
