"""Groove stress maps for Reviewer 4, comment 3 (revision of CAS-D-26-02380), drawn from the maps.npz written by
revision_b3_eval.py. Each figure shows one sample and one reference: reference, predictions and FEM (production
mesh, transferred) in the top row on one common colour scale, and the absolute errors in the bottom row on a
second common scale. Points are the Gauss points of the element layer next to the mirror plane y = 0, plotted
in the (r, z) meridian plane around the groove (groove bottom at r = 0.30, z = 0.50).

    python -m omar_pfem.revision_b3_figures OUT_DIR
"""
import json
import os
import sys

import numpy as np

COMP = {"sxx": 0, "syy": 1, "szz": 2, "sxy": 3, "sxz": 4, "syz": 5, "vm": 6}
PRED = [("PI baseline", "Physics-informed"),
        ("Item 2, local-integration-refinement (seed 1, paper's headline run)", "Local refinement (seed 1)"),
        ("Item 4, DD rel_l2 @ N=200 (break-even baseline)", "Data-driven, 200 samples"),
        ("Item 4, DD hybrid", "Data-driven, hybrid")]


def key_of(name):                      # same as revision_b3_eval.key_of
    import re
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60]


def draw(out_dir, ref_tag, s, comp="vm", variant="query"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = np.load(os.path.join(out_dir, "maps.npz"))
    r, z = m[f"coords__{ref_tag}__r"], m[f"coords__{ref_tag}__z"]
    ref = m[f"reference__{ref_tag}__s{s}"][:, COMP[comp]]
    panels = [("Reference", ref)]
    for key, lab in PRED:
        k = f"{key_of(key)}__{ref_tag}_{variant}__s{s}"
        if k in m:
            panels.append((lab, m[k][:, COMP[comp]]))
    k = f"fem6840__{ref_tag}_transfer__s{s}"
    if k in m:
        panels.append(("FEM, 6,840 elements", m[k][:, COMP[comp]]))
    hi = float(np.percentile(np.abs(ref), 99.5))
    lo = 0.0 if comp == "vm" else -hi
    errs = [np.abs(v - ref) for _, v in panels[1:]]
    ehi = float(max(np.percentile(e, 99.5) for e in errs)) if errs else 1.0
    n = len(panels)
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 5.6), sharex=True, sharey=True, constrained_layout=True)
    ax = np.atleast_2d(ax)
    for j, (lab, v) in enumerate(panels):
        sc = ax[0, j].scatter(r, z, c=v, s=3, marker="s", cmap="viridis" if comp == "vm" else "RdBu_r",
                              vmin=lo, vmax=hi, rasterized=True)
        ax[0, j].set_title(lab, fontsize=8)
        ax[0, j].set_aspect("equal")
        if j:
            se = ax[1, j].scatter(r, z, c=errs[j - 1], s=3, marker="s", cmap="magma", vmin=0, vmax=ehi, rasterized=True)
            rel = float(np.sqrt(np.sum(errs[j - 1] ** 2) / np.sum(ref ** 2)))
            ax[1, j].set_title(f"|error|, rel. L2 {100 * rel:.0f}%", fontsize=8)
            ax[1, j].set_aspect("equal")
        else:
            ax[1, 0].axis("off")
    fig.colorbar(sc, ax=ax[0, :], shrink=0.8, label=comp)
    if errs:
        fig.colorbar(se, ax=ax[1, 1:], shrink=0.8, label=f"|error| ({comp})")
    for a in ax[:, 0]:
        a.set_ylabel("z")
    for a in ax[1, :]:
        a.set_xlabel("r")
    path = os.path.join(out_dir, "figures", f"groove_{comp}_{ref_tag}_{variant}_s{s}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(out_dir):
    common = json.load(open(os.path.join(out_dir, "common.json")))
    m = np.load(os.path.join(out_dir, "maps.npz"))
    made = []
    for s in common["map_samples"]:
        for ref_tag in ("fine", "q20"):
            if f"reference__{ref_tag}__s{s}" not in m:
                continue
            for variant in ("query", "transfer"):
                made.append(draw(out_dir, ref_tag, s, "vm", variant))
            made.append(draw(out_dir, ref_tag, s, "sxx", "query"))
    print("\n".join(made))


if __name__ == "__main__":
    main(sys.argv[1])
