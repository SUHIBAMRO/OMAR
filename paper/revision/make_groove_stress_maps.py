"""Groove stress maps for the revised manuscript (Reviewer 4, comment 3).

Same data and same construction as Practical_Examples/omar_pfem/revision_b3_figures.py (maps.npz written by
revision_b3_eval.py on the cluster, job 3470922), restricted to the checkpoints that are part of the submitted
manuscript: the physics-informed baseline and the local-integration-refinement checkpoint (seed 1). Von Mises
stress at the Gauss points of the element layer next to the mirror plane y = 0, in the meridian (r, z) plane
around the groove; reference = 950,400-element FEM; operators queried at the reference nodes; FEM on the
6,840-element production mesh transferred to the reference mesh. Top row: one common colour scale; bottom row:
absolute error on one common scale, with the relative L2 error over the plotted window. The circle marks the
spherical evaluation region of Section 7.3 (centre (0.30, 0, 0.50), radius 2 rho = 0.0456).

    python3 paper/revision/make_groove_stress_maps.py [sample]   ->  paper/figures/b3_groove_vm_maps.{png,pdf}
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "..", "..", "Practical_Examples", "omar_pfem", "revision_results", "maps.npz")
OUT = os.path.join(HERE, "..", "figures")
PRED = [("PI baseline", "Physics-informed operator"),
        ("Item 2, local-integration-refinement (seed 1, paper's headline run)", "Operator, local refinement")]
RHO2 = 2 * 2 * 0.15 ** 2 / (0.20 * np.pi ** 2)


def key_of(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60]


def main(s=7):
    m = np.load(NPZ)
    r, z = m["coords__fine__r"], m["coords__fine__z"]
    ref = m[f"reference__fine__s{s}"][:, 6]
    panels = [("Reference (FEM, 950,400 el.)", ref)]
    for key, lab in PRED:
        panels.append((lab, m[f"{key_of(key)}__fine_query__s{s}"][:, 6]))
    panels.append(("FEM, 6,840 el. (transferred)", m[f"fem6840__fine_transfer__s{s}"][:, 6]))
    hi = float(np.percentile(ref, 99.5))
    errs = [np.abs(v - ref) for _, v in panels[1:]]
    ehi = float(max(np.percentile(e, 99.5) for e in errs))
    n = len(panels)
    fig, ax = plt.subplots(2, n, figsize=(2.75 * n, 5.6), sharex=True, sharey=True, constrained_layout=True)
    th = np.linspace(0, 2 * np.pi, 200)
    for j, (lab, v) in enumerate(panels):
        sc = ax[0, j].scatter(r, z, c=v, s=3, marker="s", cmap="viridis", vmin=0, vmax=hi, rasterized=True)
        ax[0, j].set_title(lab, fontsize=8.5)
        ax[0, j].set_aspect("equal")
        ax[0, j].plot(0.30 + RHO2 * np.cos(th), 0.50 + RHO2 * np.sin(th), color="white", lw=0.9)
        if j:
            se = ax[1, j].scatter(r, z, c=errs[j - 1], s=3, marker="s", cmap="magma", vmin=0, vmax=ehi,
                                  rasterized=True)
            rel = float(np.sqrt(np.sum(errs[j - 1] ** 2) / np.sum(ref ** 2)))
            ax[1, j].set_title(f"|error|, rel. $L^2$ {100 * rel:.0f}%", fontsize=8.5)
            ax[1, j].set_aspect("equal")
            ax[1, j].plot(0.30 + RHO2 * np.cos(th), 0.50 + RHO2 * np.sin(th), color="white", lw=0.9)
        else:
            ax[1, 0].axis("off")
    fig.colorbar(sc, ax=ax[0, :], shrink=0.8, label="von Mises stress")
    fig.colorbar(se, ax=ax[1, 1:], shrink=0.8, label="|error| (von Mises)")
    for a in ax[:, 0]:
        a.set_ylabel("$z$")
    for a in ax[1, :]:
        a.set_xlabel("$r$")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"b3_groove_vm_maps.{ext}"), dpi=200)
    print("written", os.path.abspath(os.path.join(OUT, "b3_groove_vm_maps.png")),
          [f"{lab}: {100 * np.sqrt(np.sum(e ** 2) / np.sum(ref ** 2)):.1f}%" for (lab, _), e in zip(panels[1:], errs)])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
