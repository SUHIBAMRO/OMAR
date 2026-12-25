"""Figures of round AR (admissibility repair). Made from ar_runs/*.json; the one-sample field figure repeats the
repair of that sample (deterministic, same code) to have the fields, and checks that it reproduces the stored record.

    python -m omar_pfem.verification_agent.round_ar_figures [--src <dir with no_zoo_runs/final>]
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DEFAULT = os.environ.get("AR_SRC", "")


def _summary(plt, save):
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "ar_runs", "*", "*.json")))]
    cases = [d for d in D if d["n_inverted_samples"] > 0]
    lab = [f"{d['class'].split('_')[0]} {'DON' if d['arch'] == 'deeponet' else 'FiLM'}" for d in cases]
    inv = np.array([d["n_inverted_samples"] / len(d["rows"]) * 100 for d in cases])
    after = np.array([(d["n_inverted_samples"] - d["n_success"]) / len(d["rows"]) * 100 for d in cases])
    order = np.argsort(-inv)
    fig, ax = plt.subplots(figsize=(max(7, 0.28 * len(cases)), 3.4))
    x = np.arange(len(cases))
    ax.bar(x, inv[order], color="#d1495b", label="before the repair")
    ax.bar(x, after[order], color="#1f6fb4", label="after the repair")
    ax.set_xticks(x); ax.set_xticklabels([lab[i] for i in order], rotation=90, fontsize=7)
    ax.set_ylabel("test samples with inverted elements (%)"); ax.set_ylim(0, 102)
    nrep = sum(d["n_inverted_samples"] for d in cases); nok = sum(d["n_success"] for d in cases)
    ax.text(0.98, 0.62, f"after the repair: {nrep - nok} inverted samples left\n({nok} of {nrep} repaired)",
            transform=ax.transAxes, ha="right", fontsize=8, color="#1f6fb4")
    ax.legend(loc="upper right")
    ax.set_title(f"Inverted predictions before and after the repair ({len(cases)} of {len(D)} class-operator cases "
                 "have inverted samples)")
    save(fig, "inverted_before_after"); plt.close(fig)
    # stress error and cost, repaired samples
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for d in cases:
        col = "#1f6fb4" if d["arch"] == "deeponet" else "#d1495b"
        for r in d["rows"]:
            if not r["repaired"] or not r["success"]:
                continue
            b, a = r["before"]["stress_L2"], r["after"]["stress_L2"]
            if b is not None and a is not None:
                axs[0].scatter(b * 100, a * 100, s=9, color=col, alpha=0.6, lw=0)
            axs[1].scatter(r["fe_seconds"], r["seconds"], s=9, color=col, alpha=0.6, lw=0)
    lim = axs[0].get_xlim() + axs[0].get_ylim()
    lo, hi = min(lim), max(lim)
    axs[0].plot([lo, hi], [lo, hi], color="#777", lw=0.8); axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("stress L2 error before the repair (%)"); axs[0].set_ylabel("after the repair (%)")
    axs[0].set_title("Stress error of each repaired sample (below the line: better)")
    x = np.array(axs[1].get_xlim())
    for f, ls in ((1, "-"), (0.1, "--"), (0.01, ":")):
        axs[1].plot(x, f * x, ls, color="#777", lw=0.8, label=f"{f:g} x reference solve")
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel("stored reference solve (s, cluster CPU)"); axs[1].set_ylabel("repair (s, this machine)")
    axs[1].set_title("Cost of the repair"); axs[1].legend(fontsize=7)
    for ax, (c, n) in zip([axs[0]] * 2, (("#1f6fb4", "DeepONet"), ("#d1495b", "Transolver-FiLM"))):
        ax.scatter([], [], color=c, label=n)
    axs[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "stress_and_cost"); plt.close(fig)


def _sample(plt, save, src, cls="B_nh_cook", arch="deeponet", i=3):
    """Det F and von Mises stress around the inverted elements before and after the repair, and the reference."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    from omar_pfem.verification_agent import admissible_repair as AR
    from omar_pfem.verification_agent.no_qoi import StoredRef, cauchy
    from omar_pfem.verification_agent.no_zoo import fe_ops
    rec = json.load(open(os.path.join(HERE, "ar_runs", cls, f"{arch}.json")))["rows"][i]
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = np.load(os.path.join(src, "no_zoo_runs", "final", cls, f"{arch}_l2h1_seed0_pred.npz"))
    R = StoredRef(cls, "test", i, Z)
    u0 = P[f"pred_{i}"]
    u1, info = AR.repair(R.nodes, R.elems, u0, R.prob)
    if info.get("patch_elements") != rec.get("patch_elements") or info.get("n_inverted_elements") != rec["n_inverted_elements"]:
        raise RuntimeError(f"repair of {cls} {arch} {i} does not reproduce the stored record")
    x, e = R.nodes, R.elems
    ops = fe_ops(x, e)
    ne = len(e)

    def fields(u):
        F, J = AR.kinematics(ops, u)
        G = F - np.eye(2)[:, :, None]
        with np.errstate(all="ignore"):
            _, vm = cauchy(R.prob, G)
        Jm = J.reshape(ne, -1).min(1)
        vme = np.nanmean(vm.reshape(ne, -1), 1)
        vme[Jm <= 0] = np.nan
        return Jm, vme
    J0, v0 = fields(u0)
    J1, v1 = fields(u1)
    Jr, vr = fields(Z[f"u_{i}"])
    bad = J0 <= 0
    changed = np.abs(u1 - u0).max(1) > 0
    patch = changed[e].any(1)
    cen = x[e[:, :3]].mean(1)
    c = cen[bad].mean(0)
    hb = np.sqrt(ops["w"].reshape(ne, -1).sum(1)[bad].max())

    def win(ax, span):
        near = np.hypot(*(cen - c).T) < span
        lo, hi = x[e[near, :3]].reshape(-1, 2).min(0), x[e[near, :3]].reshape(-1, 2).max(0)
        lo, hi = np.maximum(lo, c - span), np.minimum(hi, c + span)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        return near
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.4))
    jn = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=1.5)
    s1 = 12 * hb
    for ax, J, t in ((axs[0, 0], J0, f"prediction ({int(bad.sum())} inverted, red)"),
                     (axs[0, 1], J1, f"repaired (min {J1.min():.2f}; patch outlined)"),
                     (axs[0, 2], Jr, "reference")):
        pc = PolyCollection(x[e[:, :3]], array=np.clip(J, -0.5, 1.5), cmap="RdBu", norm=jn, edgecolors="k", linewidths=0.2)
        ax.add_collection(pc); win(ax, s1); ax.set_title(t, fontsize=9)
    axs[0, 1].add_collection(PolyCollection(x[e[patch, :3]], facecolors="none", edgecolors="#f2a900", linewidths=1.2))
    fig.colorbar(pc, ax=axs[0, :], shrink=0.8, label="smallest det F in the element")
    s2 = 40 * hb
    near = np.hypot(*(cen - c).T) < 1.5 * s2
    vmax = np.nanmax(vr[near])
    vn = LogNorm(vmin=vmax / 100, vmax=vmax)
    for ax, v, t in ((axs[1, 0], v0, f"prediction (inverted: white), stress error {rec['before']['stress_L2'] * 100:.1f}%"),
                     (axs[1, 1], v1, f"repaired, stress error {rec['after']['stress_L2'] * 100:.1f}%"),
                     (axs[1, 2], vr, "reference")):
        pc = PolyCollection(x[e[near, :3]], array=np.ma.masked_invalid(v[near]), cmap="magma", norm=vn, edgecolors="none")
        pc.cmap.set_bad("white")
        ax.add_collection(pc); win(ax, s2); ax.set_title(t, fontsize=8.5)
    fig.colorbar(pc, ax=axs[1, :], shrink=0.8, label="von Mises stress (element mean)")
    span = s2
    fig.suptitle(f"Class {cls.split('_')[0]}, {'DeepONet' if arch == 'deeponet' else 'Transolver-FiLM'}, test sample {i}: "
                 f"repair on {info['patch_elements']} of {ne} elements in {info['seconds']:.2f} s "
                 f"(reference solve {rec['fe_seconds']:.1f} s)\ntop: det F, window {2 * s1 / R.prob.a * 100:.3f}% of the body size; "
                 f"bottom: von Mises, window {2 * s2 / R.prob.a * 100:.2f}%", y=1.0, fontsize=10)
    save(fig, f"sample_{cls.split('_')[0]}_{arch}_{i}"); plt.close(fig)


def main(argv=None):
    import argparse
    from omar_pfem.verification_agent import round_figures as RF
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DEFAULT)
    a = ap.parse_args(argv if argv is not None else [])
    plt = RF._plt()
    save = lambda fig, name: RF._save(fig, "ar", name)
    _summary(plt, save)
    if a.src:
        _sample(plt, save, a.src)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main(sys.argv[1:])
