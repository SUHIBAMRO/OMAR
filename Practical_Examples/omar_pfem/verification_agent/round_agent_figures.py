"""Figures of the agent-improvement rounds of 26 Dec 2026 (LP, CB, CF, CE, ST), made from the stored results only.

    python -m omar_pfem.verification_agent.round_figures cb|cf|ce|lp|st
"""
import glob
import json
import math
import os

import numpy as np

from omar_pfem.verification_agent.round_figures import HERE, _plt, _save

BLUE, RED, GREY, GREEN, ORANGE = "#1f6fb4", "#d1495b", "#8c8c8c", "#2a9d8f", "#e9a03b"


def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ------------------------------------------------------------------ CB ------------------------------------------
def cb():
    plt = _plt()
    R = json.load(open(os.path.join(HERE, "cb_result.json")))
    rows = R["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    # left: confirmation rate per round in time order, by direction
    rounds = R["rounds"]
    x = np.arange(len(rounds))
    for d, col, lab in ((True, BLUE, "predicted True"), (False, RED, "predicted False")):
        k = [sum(r["confirmed"] for r in rows if r["round"] == rd and r["prediction"] == d) for rd in rounds]
        n = [sum(1 for r in rows if r["round"] == rd and r["prediction"] == d) for rd in rounds]
        ck = np.cumsum(k)
        cn = np.cumsum(n)
        rate = np.where(cn > 0, ck / np.maximum(cn, 1), np.nan)
        lo, hi = zip(*[_wilson(a, b) for a, b in zip(ck, cn)])
        ax[0].plot(x, rate, "-o", color=col, ms=3, label=f"{lab} (cumulative)")
        ax[0].fill_between(x, lo, hi, color=col, alpha=0.12)
    ax[0].axhline(1.0, color=GREY, ls="--", lw=1)
    ax[0].text(0, 1.02, "stated as certain", color=GREY, fontsize=8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(rounds, rotation=70, fontsize=7)
    ax[0].set_ylim(0, 1.1)
    ax[0].set_ylabel("share of predictions confirmed")
    ax[0].set_title("Track record of pre-registered predictions (19 rounds)")
    ax[0].legend(loc="lower left", fontsize=8)
    # right: scores of the four forecasts
    S = R["scores"]
    names = [("certain", "certain (p = 1)"), ("half", "p = 0.5"), ("pooled", "history, pooled"),
             ("direction", "history, by direction")]
    xb = np.arange(len(names))
    ax[1].bar(xb - 0.18, [S[k]["brier"] for k, _ in names], 0.36, color=BLUE, label="Brier score")
    ax2 = ax[1].twinx()
    ax2.bar(xb + 0.18, [S[k]["log_loss"] for k, _ in names], 0.36, color=ORANGE, label="log loss")
    for i, (k, _) in enumerate(names):
        ax[1].text(i - 0.18, S[k]["brier"] + 0.005, f"{S[k]['brier']:.3f}", ha="center", fontsize=7)
        ax2.text(i + 0.18, S[k]["log_loss"] + 0.03, f"{S[k]['log_loss']:.2f}", ha="center", fontsize=7)
    ax[1].set_xticks(xb)
    ax[1].set_xticklabels([n for _, n in names], fontsize=8)
    ax[1].set_ylabel("Brier score (lower is better)")
    ax2.set_ylabel("log loss")
    ax2.grid(False)
    ax[1].set_title(f"Forecasts from earlier rounds only ({R['n_scored']} predictions)")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.tight_layout()
    _save(fig, "cb", "track_record_and_scores")


# ------------------------------------------------------------------ CF ------------------------------------------
def cf():
    plt = _plt()
    S = json.load(open(os.path.join(HERE, "cf_score.json")))["summary"]
    groups = [g for g in S["improved"] if g != "all"]
    lab = [g.replace("@", "\n") for g in groups]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    x = np.arange(len(groups))
    w = 0.27
    for j, (name, col, txt) in enumerate((("improved", GREY, "improved memory (round NB)"),
                                          ("conformal_0.1", BLUE, "conformal, alpha = 0.10"),
                                          ("conformal_0.05", GREEN, "conformal, alpha = 0.05"))):
        acc = [S[name][g]["acc_miss"] * 100 if S[name][g] else np.nan for g in groups]
        over = [(S[name][g]["over_conservative_of_feasible"] or 0) * 100 if S[name][g] else np.nan for g in groups]
        ax[0].bar(x + (j - 1) * w, acc, w, color=col, label=txt)
        ax[1].bar(x + (j - 1) * w, over, w, color=col)
    ax[0].axhline(10, color=BLUE, ls="--", lw=1)
    ax[0].axhline(5, color=GREEN, ls="--", lw=1)
    ax[0].set_ylabel("accuracy misses (%)\n(coarse level fails the target)")
    ax[1].set_ylabel("'>8' although a coarse\nlevel meets it (% of feasible)")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(lab, fontsize=8)
    ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.3)
    ax[0].legend(loc="upper left", fontsize=8, ncol=3)
    a = S["conformal_0.1"]["all"]
    rows = json.load(open(os.path.join(HERE, "cf_result.json")))["rows"]
    ax[0].set_title(f"FEM level choice on {len({r['class'] for r in rows}):,} new classes ({a['n']:,} decisions): "
                    f"all decisions, accuracy misses "
                    f"{S['improved']['all']['acc_miss'] * 100:.1f}% (improved) vs {a['acc_miss'] * 100:.1f}% (alpha 0.10)")
    fig.tight_layout()
    _save(fig, "cf", "misses_by_target")
    # margin against calibration size for one group
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a_, (q, t) in zip(ax, (("rel_L2", 1e-3), ("rel_H1", 3e-3), ("energy", 1e-3))):
        rr = [r for r in rows if r["qoi"] == q and r["target"] == t]
        k = [r["k"] for r in rr]
        for al, col in ((0.1, BLUE), (0.05, GREEN)):
            m = [r[f"margin_{al}"] if isinstance(r[f"margin_{al}"], float) else np.nan for r in rr]
            a_.plot(k, np.exp(m), color=col, lw=1, label=f"alpha {al:g}")
        a_.set_yscale("log")
        a_.set_title(f"{q}, target {t:g}")
        a_.set_xlabel("new class (order drawn)")
    ax[0].set_ylabel("conformal safety factor exp(margin)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "cf", "margin_over_time")


# ------------------------------------------------------------------ CE ------------------------------------------
def ce():
    plt = _plt()
    rows = json.load(open(os.path.join(HERE, "ce_result.json")))["rows"]
    fin = [r for r in rows if np.isfinite(r["eta"])]
    err = np.array([r.get("true_rel_L2_after_repair", r["true_rel_L2"]) for r in fin])
    eta = np.array([r["eta"] for r in fin])
    src = [r["source"].split("_ep")[0] if r["source"].startswith("cpu") else "paper" for r in fin]
    ep = [r["source"] for r in fin]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    cls = sorted({r["class"] for r in fin})
    cmap = plt.get_cmap("tab10")
    for j, c in enumerate(cls):
        m = np.array([r["class"] == c for r in fin])
        ax[0].scatter(err[m], eta[m], s=9, color=cmap(j), label=c.split("_")[0], alpha=0.75)
    lim = [min(err.min(), eta.min()) * 0.7, max(err.max(), eta.max()) * 1.4]
    ax[0].plot(lim, lim, color="k", lw=1)
    ax[0].fill_between(lim, [l * 0.5 for l in lim], [l * 2 for l in lim], color=GREY, alpha=0.15, label="factor 2")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("true relative L2 error (needs the reference)")
    ax[0].set_ylabel("certificate eta (no reference)")
    ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title(f"{len(fin)} predictions")
    th = eta / err
    ax[1].hist(np.log10(th), bins=40, color=BLUE)
    for v in (0.5, 1, 2):
        ax[1].axvline(np.log10(v), color="k" if v == 1 else GREY, ls="-" if v == 1 else "--", lw=1)
    ax[1].set_xlabel("log10 effectivity eta / true error")
    ax[1].set_ylabel("predictions")
    ax[1].set_title(f"median effectivity {np.median(th):.2f}")
    cost = np.array([r["certificate_seconds"] / r["reference_seconds"] for r in rows]) * 100
    ax[2].hist(cost, bins=30, color=ORANGE)
    ax[2].set_xlabel("certificate time / reference solve time (%)")
    ax[2].set_ylabel("predictions")
    ax[2].set_title(f"median {np.median(cost):.1f}%")
    fig.tight_layout()
    _save(fig, "ce", "certificate_vs_true_error")
    # sample field: prediction error, certificate field, corrected error on one mesh
    _ce_sample(plt, fin)
    _ce_bc(plt)


def _ce_bc(plt):
    """Post hoc (round_ce_bc): the certificate with the supports imposed against the pre-registered one."""
    f = os.path.join(HERE, "ce_result_bc.json")
    if not os.path.exists(f):
        return
    A = json.load(open(os.path.join(HERE, "ce_result.json")))["rows"]
    B = json.load(open(f))["rows"]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for a_, R, err, title in ((ax[0], A, lambda r: r.get("true_rel_L2_after_repair", r["true_rel_L2"]), "pre-registered certificate"),
                              (ax[1], B, lambda r: r.get("true_rel_L2_after_repair", r["true_rel_L2_bc"]), "supports imposed first (post hoc)")):
        fin = [r for r in R if np.isfinite(r["eta"])]
        h = np.array([r["class"] == "H_nh_beam_hole" for r in fin])
        e = np.array([err(r) for r in fin])
        eta = np.array([r["eta"] for r in fin])
        a_.scatter(e[~h], eta[~h], s=7, color=BLUE, alpha=0.6, label="B, D, E, F, G")
        a_.scatter(e[h], eta[h], s=9, color=RED, alpha=0.8, label="H (cantilever with hole)")
        lim = [1e-3, 20]
        a_.plot(lim, lim, "k-", lw=1)
        a_.fill_between(lim, [l * 0.5 for l in lim], [l * 2 for l in lim], color=GREY, alpha=0.15)
        for tau in (0.01, 0.03):
            a_.add_patch(plt.Rectangle((tau, 1e-3), 20, 0.5 * tau - 1e-3, color=ORANGE, alpha=0.12, lw=0))
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.set_xlim(1e-3, 1)
        a_.set_ylim(1e-3, 20)
        a_.set_xlabel("true relative L2 error")
        a_.set_ylabel("certificate eta")
        th = eta / e
        a_.set_title(f"{title}\nwithin factor 2: {np.mean((th >= 0.5) & (th <= 2)):.1%}", fontsize=9)
    ax[0].legend(fontsize=7, loc="upper left")
    ax[0].text(0.3, 1.3e-3, "orange: false accepts\n(eta <= tau/2, error > tau)", fontsize=7, color=ORANGE)
    sv = np.array([r["support_violation"] for r in B]) * 100
    ax[2].hist(sv, bins=40, color=RED)
    ax[2].set_xlabel("largest |prediction| on the supports (% of max |u|)")
    ax[2].set_ylabel("predictions")
    ax[2].set_title(f"support violation of the operators (median {np.median(sv):.1f}%)", fontsize=9)
    fig.tight_layout()
    _save(fig, "ce", "supports_imposed")


def _ce_sample(plt, fin):
    import matplotlib.tri as mtri
    from omar_pfem.verification_agent import round_ce as CE
    cand = [r for r in fin if r["source"] == "paper_case"]
    if not cand:
        return
    r = sorted(cand, key=lambda r: r["true_rel_L2"])[len(cand) // 2]
    cls, i = r["class"], r["i"]
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = np.load(os.path.join(CE.REPO, r["file"]))
    nodes, elems, u = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
    pred = P[f"pred_{i}"]
    prob, lev = CE.stored_level(cls, i, Z)
    c, fields = CE.certify(prob, lev, pred, nodes, elems)
    if abs(c["eta"] - r["eta"]) > 1e-9 * max(1.0, r["eta"]):
        raise SystemExit("STOP: the figure's certificate does not reproduce the stored one")
    up, uc = fields
    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], elems[:, :3])
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    scale = np.abs(u).max()
    for a_, f, t in ((ax[0], np.linalg.norm(pred - u, axis=1), "|prediction - reference| (needs the reference)"),
                     (ax[1], np.linalg.norm(uc - up, axis=1), "|Newton step| (certificate, no reference)"),
                     (ax[2], np.linalg.norm(uc - u, axis=1), "|corrected - reference|")):
        tc = a_.tripcolor(tri, f / scale, shading="gouraud", cmap="viridis")
        a_.set_aspect("equal")
        a_.set_title(t, fontsize=8)
        a_.set_xticks([])
        a_.set_yticks([])
        plt.colorbar(tc, ax=a_, fraction=0.04, label="/ max |u|")
    fig.suptitle(f"{cls} test {i}: true error {r['true_rel_L2']:.2%}, certificate {r['eta']:.2%}, "
                 f"after one step {r.get('true_rel_L2_corrected', float('nan')):.3%}", fontsize=9)
    fig.tight_layout()
    _save(fig, "ce", "sample_fields")


# ------------------------------------------------------------------ LP ------------------------------------------
def lp():
    plt = _plt()
    from omar_pfem.verification_agent import round_lp as RL
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RL.OUT, "*.json")))]
    if not runs:
        return
    reasons = ["J<=0", "newton", "no_reference", "control"]
    outs = ["recovered", "limited", "no_reference", "error"]
    cols = {"recovered": GREEN, "limited": RED, "no_reference": GREY, "error": "k"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    bottom = np.zeros(len(reasons))
    for o in outs:
        v = np.array([sum(r["reason_nb"] == rs and r["outcome"] == o for r in runs) for rs in reasons])
        ax[0].bar(reasons, v, bottom=bottom, color=cols[o], label=o)
        bottom += v
    ax[0].set_ylabel("classes")
    ax[0].set_xlabel("reason of exclusion in round NB")
    ax[0].set_title(f"Robust load path: {len(runs)} classes run")
    ax[0].legend(fontsize=8)
    lam = []
    for r in runs:
        for row in r.get("rows", []):
            for k, v in row.items():
                if k.startswith("L") and isinstance(v, dict) and v.get("status") in ("unstable", "collapse"):
                    lam.append((v.get("lam_ok") or 0.0, int(k[1:]), v["status"]))
    if lam:
        levels = sorted({l for _, l, _ in lam})
        for j, lv in enumerate(levels):
            ax[1].hist([a for a, l, _ in lam if l == lv], bins=np.linspace(0, 1, 17), alpha=0.6, label=f"level {lv}")
        ax[1].set_xlabel("last stable load fraction (1 = full load of the pilot point)")
        ax[1].set_ylabel("pilot solves")
        ax[1].set_title("Where stability is lost on the load path")
        ax[1].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "lp", "outcomes")


# ------------------------------------------------------------------ ST ------------------------------------------
def st():
    plt = _plt()
    from omar_pfem.verification_agent import round_st as RS
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RS.OUT, "*.json")))]
    if not runs:
        return
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3), sharex=True)
    for a_, q in zip(ax, RS.QOIS):
        for r in runs:
            ok = [x for x in r["rows"] if "errors" in x]
            a_.plot([x["n"] for x in ok], [x["errors"][q] for x in ok], "-o", ms=2.5, lw=1, alpha=0.8)
        for t in RS.TARGETS:
            a_.axhline(t, color=GREY, ls="--", lw=0.8)
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.set_title(q)
        a_.set_xlabel("level")
    ax[0].set_ylabel("error against level 64")
    fig.suptitle(f"Beyond level 8: {len(runs)} classes, first test sample, levels 8-48", fontsize=9)
    fig.tight_layout()
    _save(fig, "st", "errors_beyond_8")
    sc = os.path.join(HERE, "st_score.json")
    if os.path.exists(sc):
        S = json.load(open(sc))
        rows = [r for r in S["rows"] if r["scorable"] and r["pick"] != ">48"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for q, col in zip(RS.QOIS, (BLUE, GREEN, ORANGE, RED)):
            rr = [r for r in rows if r["qoi"] == q and r["actual_at_pick"] is not None]
            ax[0].scatter([r["pred_at_pick"] for r in rr], [r["actual_at_pick"] for r in rr], s=14, color=col, label=q)
        lim = [1e-4, 5e-2]
        ax[0].plot(lim, lim, "k-", lw=1)
        ax[0].set_xscale("log")
        ax[0].set_yscale("log")
        ax[0].set_xlabel("predicted error at the pick (with safety)")
        ax[0].set_ylabel("actual error at the pick")
        ax[0].legend(fontsize=8)
        sr = [r["seconds_ratio"] for r in S["rows"] if "seconds_ratio" in r]
        if sr:
            ax[1].hist(np.log2(sr), bins=20, color=BLUE)
            ax[1].axvline(-1, color=GREY, ls="--")
            ax[1].axvline(1, color=GREY, ls="--")
            ax[1].set_xlabel("log2 (predicted / measured time growth from level 8)")
            ax[1].set_ylabel("decisions")
        fig.tight_layout()
        _save(fig, "st", "pick_prediction")
    _st_exact(plt, RS, runs)


def _st_exact(plt, RS, runs):
    """Post hoc (round QA): the ST errors with the exact P2 evaluation (st_runs_exact/) against the pre-registered
    central-difference ones (st_runs/), class by class."""
    d = os.path.join(HERE, "st_runs_exact")
    ex = {json.load(open(f))["class"]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))}
    pairs = [(r, ex[r["class"]]) for r in runs if r["class"] in ex]
    if not pairs:
        return
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    cmap = plt.get_cmap("tab20")
    for j, (o, e) in enumerate(pairs):
        oo = {x["n"]: x["errors"] for x in o["rows"] if "errors" in x}
        ee = {x["n"]: x["errors"] for x in e["rows"] if "errors" in x}
        n = sorted(set(oo) & set(ee))
        for a_, q in ((ax[0], "stress_L2"), (ax[1], "rel_H1")):
            a_.plot(n, [oo[k][q] for k in n], "--", color=cmap(j), lw=0.9)
            a_.plot(n, [ee[k][q] for k in n], "-o", color=cmap(j), lw=1.1, ms=2.5, label=o["class"].split("_")[0])
        ax[2].scatter([oo[k]["stress_L2"] for k in n], [ee[k]["stress_L2"] for k in n], s=12, color=cmap(j))
    for a_, q in ((ax[0], "stress_L2"), (ax[1], "rel_H1")):
        for t in RS.TARGETS:
            a_.axhline(t, color=GREY, ls=":", lw=0.8)
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.set_xlabel("level")
        a_.set_ylabel(f"{q} against level 64")
        a_.set_title(f"{q}: exact (solid) vs central differences (dashed)", fontsize=9)
    ax[0].legend(fontsize=6, ncol=2)
    lim = [min(ax[2].get_xlim()[0], ax[2].get_ylim()[0]), max(ax[2].get_xlim()[1], ax[2].get_ylim()[1])]
    ax[2].plot(lim, lim, "k-", lw=1)
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("stress_L2, central differences (pre-registered)")
    ax[2].set_ylabel("stress_L2, exact P2 gradients")
    ax[2].set_title(f"{len(pairs)} classes, levels 8-48 (post hoc)", fontsize=9)
    fig.tight_layout()
    _save(fig, "st", "old_vs_exact")


# ------------------------------------------------------------------ QA ------------------------------------------
def qa():
    plt = _plt()
    from omar_pfem.verification_agent import round_qa as RQ
    H_, N_ = RQ.load("handmade"), RQ.load("nb")
    if not (H_ or N_):
        return
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for U, col, lab in ((H_, BLUE, "hand-made B-H (25 samples)"), (N_, RED, "round NB (40 classes, sample 0)")):
        o = [r["old"]["stress_L2"] for u in U if "levels" in u for r in u["levels"] if "old" in r]
        e = [r["exact"]["stress_L2"] for u in U if "levels" in u for r in u["levels"] if "old" in r]
        ax[0].scatter(o, e, s=7, color=col, alpha=0.6, label=lab)
        oh = [r["old"]["rel_H1"] for u in U if "levels" in u for r in u["levels"] if "old" in r]
        eh = [r["exact"]["rel_H1"] for u in U if "levels" in u for r in u["levels"] if "old" in r]
        ax[1].scatter(oh, eh, s=7, color=col, alpha=0.6, label=lab)
    for a_, t in ((ax[0], "stress_L2"), (ax[1], "rel_H1")):
        lo, hi = a_.get_xlim()[0], a_.get_xlim()[1]
        lim = [min(a_.get_xlim()[0], a_.get_ylim()[0]), max(a_.get_xlim()[1], a_.get_ylim()[1])]
        a_.plot(lim, lim, "k-", lw=1)
        a_.plot(lim, [l / 2 for l in lim], color=GREY, ls="--", lw=1)
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.set_xlabel(f"{t}, central differences (old)")
        a_.set_ylabel(f"{t}, exact P2 gradients")
        a_.set_title(f"{t} of coarse FEM levels 2-8")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[0].text(0.97, 0.03, "dashed: half", transform=ax[0].transAxes, ha="right", fontsize=7, color=GREY)
    # distance of the wrong difference points from the nearest singular corner
    dist = []
    for u in H_ + N_:
        for r in u.get("levels", []):
            for x in r.get("worst_points", []):
                if u.get("corners"):
                    dist.append(min(np.hypot(x[0] - cx, x[1] - cy) for cx, cy in u["corners"]) / u["a"])
    if dist:
        dist = np.maximum(np.array(dist), 1e-12)
        ax[2].hist(np.log10(dist), bins=40, color=ORANGE)
        ax[2].axvline(np.log10(1e-6), color="k", lw=1)
        ax[2].text(np.log10(1e-6), ax[2].get_ylim()[1] * 0.9, " difference step 1e-6 a", fontsize=7)
        ax[2].set_xlabel("log10 (distance to the nearest singular corner / a)")
        ax[2].set_ylabel("quadrature points (50 worst per row)")
        ax[2].set_title("Where the difference gradient is off by > 1e-3")
    fig.tight_layout()
    _save(fig, "qa", "old_vs_exact")
    # ladder of the round-ST sample with both evaluations (stored test of qoi_exact)
    f = os.path.join(HERE, "qa_x2240_ladder.json")
    if os.path.exists(f):
        d = json.load(open(f))
        n = sorted(int(k) for k in d)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot(n, [d[str(k)]["old"]["stress_L2"] for k in n], "o-", color=RED, label="central differences (old)")
        ax[0].plot(n, [d[str(k)]["exact"]["stress_L2"] for k in n], "o-", color=BLUE, label="exact P2 gradients")
        ax[1].plot(n, [d[str(k)]["old"]["rel_H1"] for k in n], "o-", color=RED, label="old")
        ax[1].plot(n, [d[str(k)]["exact"]["rel_H1"] for k in n], "o--", color=BLUE, label="exact")
        for a_, t in ((ax[0], "stress_L2"), (ax[1], "rel_H1")):
            a_.set_xscale("log")
            a_.set_yscale("log")
            a_.set_xlabel("level")
            a_.set_ylabel(f"{t} against level 64")
            a_.set_xticks(n)
            a_.set_xticklabels([str(k) for k in n])
            a_.legend(fontsize=8)
        ax[0].set_title("X2240 (round ST sample): stress error")
        ax[1].set_title("X2240: displacement-gradient error")
        fig.tight_layout()
        _save(fig, "qa", "x2240_ladder")


def main(what):
    {"cb": cb, "cf": cf, "ce": ce, "lp": lp, "st": st, "qa": qa}[what]()
