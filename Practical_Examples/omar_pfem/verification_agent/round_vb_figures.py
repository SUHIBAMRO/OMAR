"""Figures of round VB (29 Dec 2026), made only from the stored results (vb_runs/<family>/*.json and round V4's
100-sample seed-0 models in v4_runs), never on the cluster:

    python -m omar_pfem.verification_agent.round_figures vb      (or: python -m ...round_vb_figures)

  samples_effect   test rel. L2 error at the training level, 100 against 1,000 training samples, every (family,
                   architecture, loss, level, seed) pair; lines y = x and y = x / 2 (hypotheses VB1/VB2).
  resolution       rel. L2 error against the inference level (exact field), 1,000-sample models, H1 loss, mean of
                   the seeds with min-max band; one panel per family, training levels t1/t2 marked (VB6).
  seed_spread      largest / smallest error over the three seeds per configuration (VB3, threshold 1.25).
  ood              error on the two out-of-distribution sets divided by the in-distribution error (VB7).
  training         training loss against epoch and against wall time (seconds) and the test H1 error of the
                   early-stopping snapshots, one family (MS_D_steep), both architectures, H1 loss, level t2.
  train_time       training hours per 1,000-sample model against the training level, by architecture and GPU type.

Not possible from the stored results: error maps and deformed shapes (round VB stores no predictions and its test
fields are not fetched) and GPU utilisation over time (round VB's job script predates the nvidia-smi log).
"""
import json
import os

import numpy as np

from omar_pfem.verification_agent import round_figures as RF
from omar_pfem.verification_agent import round_vb as VB

RND = "vb"
MARK = {True: "o", False: "^"}                       # smooth / steep family
LS = {"l2": "--", "l2h1": "-"}


def _load():
    keys = [(c, a, lo, lv, s) for c in VB.FAMILIES for a in VB.ARCHS for lo in VB.LOSSES for lv in VB.LEVELS
            for s in VB.SEEDS]
    return keys, {k: VB._big(*k) for k in keys}, {k: VB._small(*k) for k in keys}


# GPU model per host as recorded in the stored results of rounds BSA/GG/NB (device names); other hosts: not recorded
GPU_SEEN = {"makalu81": "A100 80GB PCIe", "makalu84": "A100 SXM4 40GB", "makalu91": "A100 PCIe 40GB",
            "makalu94": "A100 SXM4 80GB"}


def _gpu(host):
    h = str(host).split(".")[0]
    return GPU_SEEN.get(h, f"{h} (type not recorded)")


def _plain_xy(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.set_minor_formatter(NullFormatter())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def samples_effect(keys, big, small):
    plt = RF._plt()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    pts = []
    for k in keys:
        s, b = small[k], big[k]
        if s and b:
            x, y = 100 * VB._err(s), 100 * VB._err(b)
            pts.append((x, y))
            ax.scatter(x, y, s=14, marker=MARK[k[0] in VB.SMOOTH], color=RF.C[k[1]], alpha=0.75, lw=0)
    p = np.array(pts)
    lo, hi = 1.0, p.max() * 1.3
    ax.plot([lo, hi], [lo, hi], "k-", lw=0.7, label="same error")
    ax.plot([lo, hi], [lo / 2, hi / 2], "k--", lw=0.7, label="half the error (VB1/VB2)")
    for a in VB.ARCHS:
        ax.scatter([], [], color=RF.C[a], label=RF.NAME[a], s=14)
    ax.scatter([], [], color="grey", marker="o", label="smooth families", s=14)
    ax.scatter([], [], color="grey", marker="^", label="steep families", s=14)
    ax.set_xscale("log"); ax.set_yscale("log")
    _plain_xy(ax)
    ax.set_xlabel("100 training samples: test error (rel. $L^2$, %)")
    ax.set_ylabel("1,000 training samples: test error (%)")
    ax.set_title(f"Round VB: ten times the training data ({len(p)} pairs)")
    ax.legend(fontsize=7, loc="upper left")
    RF._save(fig, RND, "samples_effect"); plt.close(fig)


def resolution(big):
    plt = RF._plt()
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.4), sharey=False)
    for ax, c in zip(axs.ravel(), VB.FAMILIES):
        L = VB.V4.levels(c)
        for a in VB.ARCHS:
            for lv, ls in (("t1", "--"), ("t2", "-")):
                rs = [big[(c, a, "l2h1", lv, s)] for s in VB.SEEDS if big[(c, a, "l2h1", lv, s)]]
                if not rs:
                    continue
                E = np.array([[100 * r["exact"][f"v4_test_L{x}"]["rel_L2"] for x in L["test"]] for r in rs])
                ax.plot(L["test"], E.mean(0), ls, color=RF.C[a], lw=1.2,
                        label=f"{RF.NAME[a]}, trained at {lv} = level {L[lv]} ({len(rs)} seeds)")
                ax.fill_between(L["test"], E.min(0), E.max(0), color=RF.C[a], alpha=0.12, lw=0)
                if len(rs) < len(VB.SEEDS):
                    ax.text(0.02, 0.03, f"{RF.NAME[a]} at {lv}: {len(rs)} seeds (one diverged)", fontsize=6.5,
                            color=RF.C[a], transform=ax.transAxes)
                ax.axvline(L[lv], color="grey", ls=ls, lw=0.6)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(L["test"]); ax.set_xticklabels([str(x) for x in L["test"]])
        RF._plain(ax)
        ax.set_title(c.replace("_", " "))
        ax.set_xlabel("inference level (exact field)")
        ax.set_ylabel("test error (rel. $L^2$, %)")
    axs[0, 0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle("Round VB: error against the inference level, 1,000 training samples, $H^1$ loss "
                 "(line: mean of seeds; band: min-max; grey: training levels)", y=1.01)
    fig.tight_layout()
    RF._save(fig, RND, "resolution"); plt.close(fig)


def seed_spread(big):
    plt = RF._plt()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    xs, n_ok, n = [], 0, 0
    for i, c in enumerate(VB.FAMILIES):
        for a in VB.ARCHS:
            for lo in VB.LOSSES:
                for lv in VB.LEVELS:
                    e = [VB._err(big[(c, a, lo, lv, s)]) for s in VB.SEEDS if big[(c, a, lo, lv, s)]]
                    if len(e) != len(VB.SEEDS):
                        continue
                    r = max(e) / min(e)
                    n += 1; n_ok += r <= 1.25
                    j = i + (VB.ARCHS.index(a) - 0.5) * 0.3 + (VB.LOSSES.index(lo) - 0.5) * 0.12
                    ax.scatter(j, r, s=18, color=RF.C[a], marker="o" if lo == "l2h1" else "s", alpha=0.8, lw=0)
    ax.axhline(1.25, color="k", ls="--", lw=0.8, label="1.25 (VB3)")
    for a in VB.ARCHS:
        ax.scatter([], [], color=RF.C[a], label=RF.NAME[a], s=18)
    ax.scatter([], [], color="grey", marker="o", label="$H^1$ loss", s=18)
    ax.scatter([], [], color="grey", marker="s", label="$L^2$ loss", s=18)
    ax.set_xticks(range(len(VB.FAMILIES))); ax.set_xticklabels([c.replace("_", " ") for c in VB.FAMILIES], fontsize=8)
    ax.set_ylabel("largest / smallest error over 3 seeds")
    ax.set_title(f"Round VB: seed spread at 1,000 samples ({n_ok} of {n} configurations within 1.25)")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    RF._save(fig, RND, "seed_spread"); plt.close(fig)


def ood(big):
    plt = RF._plt()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key, title in zip(axs, ("ood_strain", "ood_freq"), ("larger strain (x1.5)", "higher wavenumber (x1.5)")):
        for i, c in enumerate(VB.FAMILIES):
            for a in VB.ARCHS:
                rs = [r for (c_, a_, lo, lv, s), r in big.items() if r and c_ == c and a_ == a and lv == "t2"]
                v = [r["exact"][key]["rel_L2"] / VB._err(r) for r in rs]
                j = i + (VB.ARCHS.index(a) - 0.5) * 0.3
                ax.scatter(np.full(len(v), j), v, s=14, color=RF.C[a], alpha=0.75, lw=0)
        ax.axhline(2, color="k", ls="--", lw=0.8)
        ax.axhline(1, color="grey", lw=0.6)
        ax.set_yscale("log"); RF._plain(ax)
        ax.set_xticks(range(len(VB.FAMILIES)))
        ax.set_xticklabels([c.replace("MS_", "").replace("_", " ") for c in VB.FAMILIES], fontsize=8)
        ax.set_title(f"out of distribution: {title}")
    axs[0].set_ylabel("OOD error / in-distribution error")
    for a in VB.ARCHS:
        axs[1].scatter([], [], color=RF.C[a], label=RF.NAME[a], s=14)
    axs[1].plot([], [], "k--", lw=0.8, label="twice (VB7, strain set)")
    axs[1].legend(fontsize=7)
    fig.suptitle("Round VB: out-of-distribution sets, models trained at t2 with 1,000 samples (all losses, seeds)", y=1.02)
    fig.tight_layout()
    RF._save(fig, RND, "ood"); plt.close(fig)


def training(big, c="MS_D_steep", lv="t2"):
    plt = RF._plt()
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for a in VB.ARCHS:
        for s in VB.SEEDS:
            r = big[(c, a, "l2h1", lv, s)]
            if not r:
                continue
            h = np.array(r["history"], float)
            lab = f"{RF.NAME[a]}" if s == 0 else None
            axs[0].plot(h[:, 0], h[:, 1], color=RF.C[a], lw=1, alpha=0.4 + 0.2 * s, label=lab)
            axs[1].plot(h[:, 2] / 60, h[:, 1], color=RF.C[a], lw=1, alpha=0.4 + 0.2 * s, label=lab)
            es = r.get("es_curve") or []
            axs[2].plot([e["epoch"] for e in es], [100 * e["test_H1"] for e in es], color=RF.C[a], lw=1,
                        alpha=0.4 + 0.2 * s, label=lab)
    for ax in axs:
        ax.set_yscale("log")
    RF._plain(axs[2])
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("training loss ($L^2 + H^1$)")
    axs[1].set_xlabel("wall time (min)"); axs[1].set_ylabel("training loss")
    axs[2].set_xlabel("epoch"); axs[2].set_ylabel("test error of the snapshot (rel. $H^1$, %)")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Round VB: training of the 1,000-sample models, {c.replace('_', ' ')}, level {lv}, $H^1$ loss "
                 f"(three seeds, darker = higher seed)", y=1.03)
    fig.tight_layout()
    RF._save(fig, RND, "training"); plt.close(fig)


def train_time(big):
    plt = RF._plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    gpus = sorted({_gpu(r["host"]) for r in big.values() if r})
    marks = dict(zip(gpus, "osD^v<>p"))
    for r in big.values():
        if not r:
            continue
        x = r["train_level"] * (1.05 if r["arch"] == "transolver_film" else 0.95)
        ax.scatter(x, r["train_seconds"] / 3600, s=16, color=RF.C[r["arch"]], marker=marks[_gpu(r["host"])],
                   alpha=0.7, lw=0)
    for a in VB.ARCHS:
        ax.scatter([], [], color=RF.C[a], label=RF.NAME[a], s=16)
    for g in gpus:
        ax.scatter([], [], color="grey", marker=marks[g], label=g, s=16)
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32]); ax.set_xticklabels(["8", "16", "32"])
    ax.set_xlabel("training level (mesh refinement)")
    ax.set_ylabel("training time per model (h, 400 epochs)")
    tot = sum(r["train_seconds"] for r in big.values() if r) / 3600
    ax.set_title(f"Round VB: training time, 1,000 samples ({tot:.0f} GPU hours in total)")
    ax.legend(fontsize=7)
    RF._save(fig, RND, "train_time"); plt.close(fig)


def main():
    keys, big, small = _load()
    samples_effect(keys, big, small)
    resolution(big)
    seed_spread(big)
    ood(big)
    training(big)
    train_time(big)


if __name__ == "__main__":
    main()
