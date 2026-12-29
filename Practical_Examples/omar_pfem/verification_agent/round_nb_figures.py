"""Figures of round NB, operator part (training data 100-1,000 samples on 400 generated classes), made only from the
stored results (nb_runs/final/<class>/<arch>_n<N>.json, nb_runs/<class>/bench.json and the break-even of
round_nb.unit_cost), never on the cluster:

    python -m omar_pfem.verification_agent.round_figures nb      (or: python -m ...round_nb_figures)

  learning_curves   test rel. L2 and H1 error (200 test samples) against the number of training samples: median over
                    the classes with every unit of the architecture (band: 25-75 %), thin lines: 40 classes (NB1-NB3).
  breakeven         Transolver-FiLM break-even (rel. L2 matched, one query at a time) with 1,000 against 100 training
                    samples, one point per class, line y = x (NB4); classes where no FEM level <= 8 reaches the
                    operator error are upper bounds (open markers).
  film_vs_deeponet  test H1 error of Transolver-FiLM against DeepONet, both with 1,000 samples, one point per class (NB5).
  train_time        training time against the mesh size (nodes of the test meshes), 1,000-sample units, by architecture.
  gpu_models        number of classes per GPU model (device name stored in bench.json).

Every figure states in its title how many classes it uses, so an interim set (cluster still running) is visible.
Not possible from the stored results: error maps and deformed shapes (round NB stores per-sample errors, not the
predicted fields) and GPU utilisation over time (nb_job.sh writes no nvidia-smi log).
"""
import glob
import json
import math
import os

import numpy as np

from omar_pfem.verification_agent import round_figures as RF
from omar_pfem.verification_agent import round_nb as N

RND = "nb"


def _plainx(ax, ticks=None):
    """Plain numbers on a log x axis (as round_figures._plain does for y)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    ax.xaxis.set_major_locator(FixedLocator(ticks) if ticks else LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))


def _final(c, a, n):
    f = os.path.join(N.OUT, "final", c, f"{a}_n{n}.json")
    if not os.path.exists(f):
        return None
    r = json.load(open(f))
    t = r.get("other_meshes", {}).get("test200", {})
    if r.get("diverged") or t.get("mean_rel_L2") is None:
        return None
    return {"L2": t["mean_rel_L2"], "H1": t["mean_rel_H1"], "nodes": t.get("nodes_mean"), "train_s": r["train_seconds"]}


def _load():
    don, film = N.lists()
    R = {}
    for c in don:
        for a, ns in (("deeponet", N.N_DON), ("transolver_film", N.N_FILM)):
            if a == "transolver_film" and c not in film:
                continue
            for n in ns:
                R[(c, a, n)] = _final(c, a, n)
    full = {a: [c for c in don if (a == "deeponet" or c in film) and all(R.get((c, a, n)) for n in ns)]
            for a, ns in (("deeponet", N.N_DON), ("transolver_film", N.N_FILM))}
    return don, film, R, full


def learning_curves(R, full):
    plt = RF._plt()
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.5))
    rng = np.random.default_rng(0)
    for ax, q in zip(axs, ("L2", "H1")):
        for a, ns in (("deeponet", N.N_DON), ("transolver_film", N.N_FILM)):
            cl = full[a]
            if not cl:
                continue
            Y = np.array([[R[(c, a, n)][q] for n in ns] for c in cl]) * 100
            for i in rng.choice(len(cl), size=min(40, len(cl)), replace=False):
                ax.plot(ns, Y[i], color=RF.C[a], lw=0.4, alpha=0.25)
            med, lo, hi = (np.percentile(Y, p, axis=0) for p in (50, 25, 75))
            ax.fill_between(ns, lo, hi, color=RF.C[a], alpha=0.18, lw=0)
            ax.plot(ns, med, "o-", color=RF.C[a], lw=1.8, label=f"{RF.NAME[a]} ({len(cl)} classes)")
        ax.set_xscale("log"); ax.set_yscale("log"); RF._plain(ax)
        ax.set_xticks(N.N_DON); ax.set_xticklabels([str(n) for n in N.N_DON])
        ax.set_xlabel("training samples"); ax.set_ylabel(f"test rel. {q.replace('2', chr(178)).replace('1', chr(185))} error (%)")
    axs[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Round NB: error against training data (median, band 25-75 %, thin lines: 40 classes)", fontsize=9)
    fig.tight_layout(); RF._save(fig, RND, "learning_curves"); plt.close(fig)


def breakeven(full):
    plt = RF._plt()
    pts = []
    for c in full["transolver_film"]:
        u0, u1 = N.unit_cost(c, "transolver_film", 100), N.unit_cost(c, "transolver_film", 1000)
        if not u0 or not u1 or u0.get("diverged") or u1.get("diverged"):
            continue
        q0, q1 = u0["qoi"]["rel_L2"], u1["qoi"]["rel_L2"]
        if q0.get("status") or q1.get("status"):
            continue
        b0, b1 = q0["break_even_batch1"], q1["break_even_batch1"]
        if math.isfinite(b0) and math.isfinite(b1):
            pts.append((b0, b1, q0["upper_bound"] or q1["upper_bound"]))
    if not pts:
        print("breakeven: no class with both units and a finite break-even"); return
    P = np.array([(a, b) for a, b, _ in pts]); ub = np.array([u for *_, u in pts])
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.scatter(P[~ub, 0], P[~ub, 1], s=14, color=RF.C["transolver_film"], label="matched level <= 8")
    if ub.any():
        ax.scatter(P[ub, 0], P[ub, 1], s=16, facecolors="none", edgecolors=RF.C["transolver_film"],
                   label="upper bound (no level <= 8 as accurate)")
    lim = [P.min() / 1.5, P.max() * 1.5]
    ax.plot(lim, lim, "k--", lw=0.8, label="same break-even")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("break-even, 100 training samples (queries)"); ax.set_ylabel("break-even, 1,000 training samples (queries)")
    grows = int(np.sum(P[:, 1] > P[:, 0]))
    ax.set_title(f"Transolver-FiLM, rel. L2 matched, batch 1: {grows} of {len(P)} classes grow", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); RF._save(fig, RND, "breakeven"); plt.close(fig)


def film_vs_deeponet(R, full):
    plt = RF._plt()
    cl = [c for c in full["transolver_film"] if R.get((c, "deeponet", 1000))]
    if not cl:
        print("film_vs_deeponet: no class"); return
    x = np.array([R[(c, "deeponet", 1000)]["H1"] for c in cl]) * 100
    y = np.array([R[(c, "transolver_film", 1000)]["H1"] for c in cl]) * 100
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.scatter(x, y, s=14, color="#555555")
    lim = [min(x.min(), y.min()) / 1.5, max(x.max(), y.max()) * 1.5]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); RF._plain(ax); _plainx(ax)
    ax.set_xlabel("DeepONet test rel. H¹ error (%)"); ax.set_ylabel("Transolver-FiLM test rel. H¹ error (%)")
    ax.set_title(f"1,000 training samples: FiLM lower in {int(np.sum(y < x))} of {len(cl)} classes", fontsize=9)
    fig.tight_layout(); RF._save(fig, RND, "film_vs_deeponet"); plt.close(fig)


def train_time(R):
    plt = RF._plt()
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for a in ("deeponet", "transolver_film"):
        u = [v for (c, aa, n), v in R.items() if aa == a and n == 1000 and v and v["nodes"]]
        if not u:
            continue
        ax.scatter([v["nodes"] for v in u], [v["train_s"] / 3600 for v in u], s=10, alpha=0.6, color=RF.C[a],
                   label=f"{RF.NAME[a]} ({len(u)} units)")
    ax.set_xscale("log"); ax.set_yscale("log"); RF._plain(ax); _plainx(ax, [1000, 2000, 5000, 10000, 20000])
    ax.set_xlabel("nodes of the test mesh (mean)"); ax.set_ylabel("training time, 1,000 samples (h)")
    ax.legend(fontsize=8); ax.set_title("Round NB: training time against problem size", fontsize=9)
    fig.tight_layout(); RF._save(fig, RND, "train_time"); plt.close(fig)


def gpu_models():
    plt = RF._plt()
    cnt = {}
    for f in glob.glob(os.path.join(N.OUT, "*", "bench.json")):
        g = json.load(open(f)).get("gpu") or "not recorded"
        cnt[g] = cnt.get(g, 0) + 1
    if not cnt:
        print("gpu_models: no bench.json"); return
    k = sorted(cnt, key=cnt.get)
    fig, ax = plt.subplots(figsize=(5.2, 0.35 * len(k) + 1.0))
    ax.barh([s.replace("NVIDIA ", "") for s in k], [cnt[s] for s in k], color="#7a7a7a")
    for i, s in enumerate(k):
        ax.text(cnt[s], i, f" {cnt[s]}", va="center", fontsize=8)
    ax.set_xlabel("classes (FEM bench and operators on the same GPU)")
    ax.set_title(f"Round NB: GPU models ({sum(cnt.values())} classes)", fontsize=9)
    fig.tight_layout(); RF._save(fig, RND, "gpu_models"); plt.close(fig)


def main():
    don, film, R, full = _load()
    print(f"classes: DeepONet {len(full['deeponet'])} of {len(don)} complete, "
          f"Transolver-FiLM {len(full['transolver_film'])} of {len(film)} complete")
    learning_curves(R, full)
    breakeven(full)
    film_vs_deeponet(R, full)
    train_time(R)
    gpu_models()


if __name__ == "__main__":
    main()
