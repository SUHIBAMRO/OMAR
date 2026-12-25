"""Figures of rounds AR-PH2 (repair v1 on the PH2 runs) and AR2 (repair v2 on the AR and PH2 cases).

    python -m omar_pfem.verification_agent.round_ar2_figures [--ph2src <dir with ph2_runs>]

Summary figures come from the stored records only (arph2_runs/, ar2_runs/). The sample figure re-runs the repair
of one stored prediction (needs --ph2src) and stops if it does not reproduce the stored record.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ("l2", "l2h1", "l2h1_adm", "physics", "physics_adm")
MODE_NAME = {"l2": "L2", "l2h1": "L2+H1", "l2h1_adm": "L2+H1\n+penalty", "physics": "physics", "physics_adm": "physics\n+penalty"}


def _mode(run):
    return run.split("_", 1)[1].rsplit("_seed", 1)[0] if run.startswith("deeponet") else run[len("transolver_film_"):].rsplit("_seed", 1)[0]


def _arch(run):
    return "deeponet" if run.startswith("deeponet") else "transolver_film"


def _load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, pattern)))]


def _success(plt, save, V1, V2):
    """Share of inverted test samples repaired, per training mode and architecture, v1 against v2."""
    from omar_pfem.verification_agent.round_figures import C, NAME
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    x = np.arange(len(MODES))
    for ax, a in zip(axs, ("deeponet", "transolver_film")):
        for k, (D, lab, alpha) in enumerate(((V1, "repair v1 (load steps from zero)", 0.45), (V2, "repair v2 (untangle, then Newton)", 1.0))):
            if not D:
                continue
            fr, txt = [], []
            for m in MODES:
                ds = [d for d in D if _arch(d["run"]) == a and _mode(d["run"]) == m]
                n = sum(d["n_inverted_samples"] for d in ds); s = sum(d["n_success"] for d in ds)
                fr.append(100 * s / n if n else np.nan); txt.append(f"{s}/{n}" if n else "none\ninverted")
            ax.bar(x + (k - 0.5) * 0.38, fr, 0.38, color=C[a], alpha=alpha, label=lab)
            for xi, f, t in zip(x + (k - 0.5) * 0.38, fr, txt):
                ax.text(xi, (0 if np.isnan(f) else f) + 2, t, ha="center", va="bottom", fontsize=6.2, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([MODE_NAME[m] for m in MODES], fontsize=8)
        ax.set_title(NAME[a]); ax.set_ylim(0, 128); ax.set_yticks([0, 25, 50, 75, 100])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    axs[0].set_ylabel("inverted test samples repaired (%)")
    fig.suptitle("Repair of the inverted test samples of the 120 PH2 runs (4 classes x 2 architectures x 5 losses x 3 seeds)", y=1.02)
    fig.tight_layout()
    save(fig, "success_by_mode"); plt.close(fig)


def _errors(plt, save, V2, AR2):
    """Displacement and stress error before and after repair v2, and the repair time against the reference solve."""
    from omar_pfem.verification_agent.round_figures import C, NAME
    rows = [(d, r) for d in V2 + AR2 for r in d["rows"] if r["repaired"] and r["success"]]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    for a, mk in (("deeponet", "o"), ("transolver_film", "s")):
        R = [r for d, r in rows if _arch(d["run"]) == a or d["run"] == a]
        axs[0].scatter([r["before"]["rel_L2"] * 100 for r in R], [r["after"]["rel_L2"] * 100 for r in R], s=8, marker=mk,
                       color=C[a], alpha=0.5, lw=0, label=f"{NAME[a]} ({len(R)})")
        S = [r for r in R if r["before"]["stress_L2"] is not None and r["after"]["stress_L2"] is not None]
        axs[1].scatter([r["before"]["stress_L2"] * 100 for r in S], [r["after"]["stress_L2"] * 100 for r in S], s=8, marker=mk,
                       color=C[a], alpha=0.5, lw=0, label=NAME[a])
        axs[2].scatter([r["fe_seconds"] for r in R], [r["seconds"] for r in R], s=8, marker=mk, color=C[a], alpha=0.5, lw=0,
                       label=NAME[a])
    for ax, t, xl, yl in ((axs[0], "Displacement error (relative L2)", "before repair (%)", "after repair (%)"),
                          (axs[1], "Stress error (relative L2 of the Cauchy stress)", "before repair (%)", "after repair (%)"),
                          (axs[2], "Cost of repair v2", "reference finite-element solve (s)", "repair (s)")):
        ax.set_xscale("log"); ax.set_yscale("log")
        if ax is axs[2]:
            (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
            ax.plot([x0, x1], [x0, x1], color="#777", lw=0.8, label="equal time")
            ax.plot([x0, x1], [x0 / 10, x1 / 10], "--", color="#777", lw=0.8, label="10% of the reference")
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        else:
            lo = min(ax.get_xlim()[0], ax.get_ylim()[0]); hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
            ax.plot([lo, hi], [lo, hi], color="#777", lw=0.8, label="equal")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(t, fontsize=9); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=7)
    fig.suptitle(f"Repair v2 on {len(rows)} repaired test samples (PH2 runs and the final runs of round AR)", y=1.02)
    fig.tight_layout()
    save(fig, "errors_and_cost"); plt.close(fig)


def _sample(plt, save, ph2src, cls="B_nh_cook", run="deeponet_l2_seed0", i=3):
    """Det F and von Mises around the inverted elements: prediction, repair v2, reference (a sample that v1 did not repair)."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    from omar_pfem.verification_agent import admissible_repair as A1
    from omar_pfem.verification_agent import admissible_repair2 as A2
    from omar_pfem.verification_agent.no_qoi import StoredRef, cauchy
    from omar_pfem.verification_agent.no_zoo import fe_ops
    rec = json.load(open(os.path.join(HERE, "ar2_runs", "ph2", cls, f"{run}.json")))["rows"][i]
    v1 = json.load(open(os.path.join(HERE, "arph2_runs", cls, f"{run}.json")))["rows"]
    v1 = next((r for r in v1 if r["i"] == i), None)
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = np.load(os.path.join(ph2src, "ph2_runs", cls, f"{run}_pred.npz"))
    R = StoredRef(cls, "test", i, Z)
    u0 = P[f"pred_{i}"]
    u1, info = A2.repair(R.nodes, R.elems, u0, R.prob)
    if info.get("patch_elements") != rec.get("patch_elements") or info.get("n_inverted_elements") != rec["n_inverted_elements"] \
            or info["success"] != rec["success"]:
        raise RuntimeError(f"repair v2 of {cls} {run} {i} does not reproduce the stored record")
    x, e = R.nodes, R.elems
    ops = fe_ops(x, e)
    ne = len(e)

    def fields(u):
        F, J = A1.kinematics(ops, u)
        G = F - np.eye(2)[:, :, None]
        with np.errstate(all="ignore"):
            _, vm = cauchy(R.prob, G)
        Jm = J.reshape(ne, -1).min(1)
        vme = np.nanmean(vm.reshape(ne, -1), 1)
        vme[Jm <= 0] = np.nan
        return Jm, vme
    J0, s0 = fields(u0)
    J1, s1v = fields(u1)
    Jr, sr = fields(Z[f"u_{i}"])
    bad = J0 <= 0
    patch = (np.abs(u1 - u0).max(1) > 0)[e].any(1)
    cen = x[e[:, :3]].mean(1)
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 7.6))
    jn = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=1.5)
    c = cen[np.argmin(J0)]                                   # zoom of the top row: around the worst inverted element
    hb = np.sqrt(ops["w"].reshape(ne, -1).sum(1)[bad].max())
    span = 15 * hb
    zlo, zhi = np.maximum(c - span, x.min(0)), np.minimum(c + span, x.max(0))
    nb = int((bad & (np.abs(cen - c).max(1) < span)).sum())
    lo, hi = x.min(0), x.max(0)
    for ax, J, t in ((axs[0, 0], J0, f"prediction: {nb} of {int(bad.sum())} inverted elements in this window"),
                     (axs[0, 1], J1, f"repair v2: smallest det F {J1.min():.2f}\n(changed elements outlined)"),
                     (axs[0, 2], Jr, "reference")):
        pc = PolyCollection(x[e[:, :3]], array=np.clip(J, -0.5, 1.5), cmap="RdBu", norm=jn, edgecolors="k", linewidths=0.15)
        ax.add_collection(pc); ax.set_xlim(zlo[0], zhi[0]); ax.set_ylim(zlo[1], zhi[1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=8.5)
    axs[0, 1].add_collection(PolyCollection(x[e[patch, :3]], facecolors="none", edgecolors="#f2a900", linewidths=1.0))
    fig.colorbar(pc, ax=axs[0, :], shrink=0.8, label="smallest det F in the element")
    vmax = np.nanmax(sr)
    vn = LogNorm(vmin=vmax / 300, vmax=vmax)
    v1txt = "repair v1 failed" if v1 is not None and not v1["success"] else ("repair v1 succeeded" if v1 else "")
    for ax, v, t in ((axs[1, 0], s0, f"prediction (inverted: white), stress error {rec['before']['stress_L2'] * 100:.1f}%"),
                     (axs[1, 1], s1v, f"repair v2, stress error {rec['after']['stress_L2'] * 100:.2f}%"),
                     (axs[1, 2], sr, "reference")):
        pc = PolyCollection(x[e[:, :3]], array=np.ma.masked_invalid(v), cmap="magma", norm=vn, edgecolors="none")
        pc.cmap.set_bad("white")
        ax.add_collection(pc); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=8.5)
    fig.colorbar(pc, ax=axs[1, :], shrink=0.8, label="von Mises stress (element mean)")
    fig.suptitle(f"Class {cls.split('_')[0]}, PH2 run {run}, test sample {i} ({v1txt}): repair v2 changed {int(patch.sum())} of {ne} "
                 f"elements in {rec['seconds']:.2f} s (reference solve {rec['fe_seconds']:.1f} s);\n"
                 f"displacement error {rec['before']['rel_L2'] * 100:.3f}% before, {rec['after']['rel_L2'] * 100:.3f}% after. "
                 f"Top: det F, window {2 * span / R.prob.a * 100:.2f}% of the body size around the worst element; bottom: whole body",
                 y=1.0, fontsize=10)
    save(fig, f"sample_{cls.split('_')[0]}_{run}_{i}"); plt.close(fig)


def main(argv=None):
    import argparse
    from omar_pfem.verification_agent import round_figures as RF
    ap = argparse.ArgumentParser()
    ap.add_argument("--ph2src")
    a = ap.parse_args(argv if argv is not None else [])
    plt = RF._plt()
    V1 = _load("arph2_runs/*/*.json")
    V2 = _load("ar2_runs/ph2/*/*.json")
    AR2 = _load("ar2_runs/ar/*/*.json")
    if not (V1 or V2):
        print("no arph2/ar2 results"); return
    save = lambda fig, name: RF._save(fig, "ar2", name)
    _success(plt, save, V1, V2)
    if V2:
        _errors(plt, save, V2, AR2)
    if a.ph2src and V2:
        _sample(plt, save, a.ph2src)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main(sys.argv[1:])
