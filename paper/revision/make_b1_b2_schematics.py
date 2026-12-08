"""Mechanical schematics of B1 and B2 (Reviewer 4, comment 3), drawn from the definitions in Section 3 of the
manuscript and checked against the data generators:
  B1: unit square; bottom edge y = 0 fixed (u = v = 0, data_generate_B1: fixed_dofs 2n, 2n+1 on y = 0); top edge
      y = 1 loaded by a vertical traction t_y(x) (Gaussian random field, mean -5.0, std 2.0, correlation length 0.5 L_x;
      assemble_traction_top_spatial: t = (0, t_y)); vertical edges traction-free.
  B2: quarter annulus R_in = 1, R_out = 2, theta in [0, pi/2]; pressure p(theta) on the inner arc, normal to the
      reference (undeformed) boundary and directed away from the centre (assemble_traction_inner_curved: t = p n,
      n oriented away from the centre), a dead load; outer arc traction-free; symmetry u_y = 0 on theta = 0 (y = 0)
      and u_x = 0 on theta = pi/2 (x = 0) (data_generate_B2: fixed_dofs).
The arrow lengths along the loaded edges show one illustrative realisation of the random load (smooth profile with the
stated mean); they are not data from a particular sample.

    python3 paper/revision/make_b1_b2_schematics.py      ->  paper/figures/b1_b2_schematics.{png,pdf}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Wedge

INK = "#1f1f1f"
LOAD = "#c0392b"
FIX = "#2c3e50"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def hatch_line(ax, p0, p1, side, n=14, size=0.05):
    """Ground hatching along the segment p0-p1 on the given side (unit normal pointing into the support)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax.plot(*zip(p0, p1), color=FIX, lw=2.2, solid_capstyle="butt")
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    s = np.asarray(side, float)
    for a in np.linspace(0, 1, n):
        q = p0 + a * (p1 - p0)
        ax.plot(*zip(q, q + size * (s - 0.7 * t)), color=FIX, lw=0.9)


def roller(ax, p, normal, size=0.045):
    """Roller support symbol at p, sitting on the side given by the outward unit normal."""
    p, nrm = np.asarray(p, float), np.asarray(normal, float)
    tan = np.array([-nrm[1], nrm[0]])
    tip = p
    base = p + 1.6 * size * nrm
    tri = np.array([tip, base + size * tan, base - size * tan])
    ax.add_patch(Polygon(tri, closed=True, fc="white", ec=FIX, lw=0.9))
    for o in (-0.6, 0.6):
        c = base + 0.45 * size * nrm + o * size * tan
        ax.add_patch(plt.Circle(c, 0.28 * size, fc="white", ec=FIX, lw=0.8))
    ground = base + 0.95 * size * nrm
    ax.plot(*zip(ground + 1.3 * size * tan, ground - 1.3 * size * tan), color=FIX, lw=0.9)


def arrow(ax, start, end, color=LOAD, lw=1.2):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                                          shrinkA=0, shrinkB=0, mutation_scale=9))


def axes_triad(ax, o, L=0.22):
    arrow(ax, o, (o[0] + L, o[1]), color=INK, lw=1.0)
    arrow(ax, o, (o[0], o[1] + L), color=INK, lw=1.0)
    ax.text(o[0] + L + 0.02, o[1], "$x$", va="center", fontsize=10)
    ax.text(o[0], o[1] + L + 0.02, "$y$", ha="center", fontsize=10)


def b1(ax):
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    ax.add_patch(Polygon(sq, closed=True, fc="#eef3f8", ec=INK, lw=1.4))
    hatch_line(ax, (0, 0), (1, 0), side=(0, -1))
    ax.text(0.5, -0.17, r"fixed: $\mathbf{u}=\mathbf{0}$ on $y=0$", ha="center", fontsize=9, color=FIX)
    xs = np.linspace(0.04, 0.96, 12)
    mag = 5.0 + 1.6 * np.sin(2 * np.pi * xs / 1.1 + 0.6)          # illustrative smooth profile, mean about 5
    for x, m in zip(xs, mag):
        L = 0.045 * m
        arrow(ax, (x, 1 + L), (x, 1.0))
    ax.plot(xs, 1 + 0.045 * mag, color=LOAD, lw=0.8)
    ax.text(0.5, 1.42, r"traction $\mathbf{t}=(0,\,t_y(x))$, $t_y$: random field, mean $-5.0$", ha="center",
            fontsize=9, color=LOAD)
    for x, ha in ((-0.04, "right"), (1.04, "left")):
        ax.text(x, 0.5, "traction-free", rotation=90, va="center", ha="center", fontsize=8.5, color=INK,
                transform=ax.transData)
    ax.text(0.5, 0.5, r"$E(\mathbf{X}),\ \nu(\mathbf{X})$" "\nrandom fields", ha="center", va="center", fontsize=9)
    # dimensions
    ax.annotate("", xy=(1, -0.3), xytext=(0, -0.3), arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK))
    ax.text(0.5, -0.36, "$L_x = 1$", ha="center", va="top", fontsize=9)
    ax.annotate("", xy=(1.22, 1), xytext=(1.22, 0), arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK))
    ax.text(1.25, 0.5, "$L_y = 1$", va="center", fontsize=9)
    axes_triad(ax, (-0.42, -0.05))
    ax.set_xlim(-0.55, 1.45)
    ax.set_ylim(-0.5, 1.55)
    ax.set_title("(a) B1: unit square, top-edge traction", fontsize=10)


def b2(ax):
    ax.add_patch(Wedge((0, 0), 2.0, 0, 90, width=1.0, fc="#eef3f8", ec=INK, lw=1.4))
    th = np.linspace(0.06, np.pi / 2 - 0.06, 12)
    mag = 5.0 + 1.6 * np.sin(2 * np.pi * th / 1.4 + 1.0)          # illustrative smooth profile, mean about 5
    tips = []
    for t, m in zip(th, mag):
        e = np.array([np.cos(t), np.sin(t)])
        L = 0.075 * m
        arrow(ax, e * (1.0 - L), e * 1.0)                          # acts on the inner arc, directed away from the centre
        tips.append(e * (1.0 - L))
    tips = np.array(tips)
    ax.plot(tips[:, 0], tips[:, 1], color=LOAD, lw=0.8)
    ax.text(0.16, 0.16, r"$p(\theta)$" "\nmean $5.0$", fontsize=9, color=LOAD, ha="center", va="center")
    ax.text(1.55, 1.55, "outer arc\ntraction-free", fontsize=8.5, ha="left", va="bottom")
    for r in (1.2, 1.5, 1.8):
        roller(ax, (r, 0), (0, -1))
    ax.text(2.05, -0.13, r"symmetry: $u_y=0$" "\non $y=0$", ha="left", va="top", fontsize=9, color=FIX)
    for r in (1.2, 1.5, 1.8):
        roller(ax, (0, r), (-1, 0))
    ax.text(-0.33, 1.5, r"symmetry: $u_x=0$ on $x=0$", rotation=90, va="center", ha="center", fontsize=9, color=FIX)
    # radial dimensions along the x-axis
    for r, y, lab in ((1.0, -0.42, r"$R_{\mathrm{in}}=1$"), (2.0, -0.62, r"$R_{\mathrm{out}}=2$")):
        ax.annotate("", xy=(r, y), xytext=(0, y), arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK))
        ax.plot([r, r], [y - 0.04, -0.02], color=INK, lw=0.5, ls=":")
        ax.text(r / 2, y + 0.03, lab, ha="center", va="bottom", fontsize=9)
    ax.plot([0, 0], [-0.66, 0], color=INK, lw=0.5, ls=":")
    ax.text(1.12, 1.0, r"$E(\mathbf{X}),\ \nu(\mathbf{X})$" "\nrandom fields", fontsize=9, ha="center")
    axes_triad(ax, (-0.7, -0.85), L=0.3)
    ax.text(0.95, 2.32, "pressure normal to the reference inner boundary\n(dead load, not a follower load)",
            ha="center", fontsize=8.5, color=LOAD)
    ax.set_xlim(-0.8, 2.75)
    ax.set_ylim(-0.95, 2.55)
    ax.set_title(r"(b) B2: quarter ring, internal pressure, $\theta\in[0,\pi/2]$", fontsize=10)


def main():
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.9))
    b1(axs[0])
    b2(axs[1])
    for ax in axs:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"b1_b2_schematics.{ext}"), dpi=300, bbox_inches="tight")
    print("written", os.path.abspath(os.path.join(OUT, "b1_b2_schematics.png")))


if __name__ == "__main__":
    main()
