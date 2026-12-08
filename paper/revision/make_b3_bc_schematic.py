"""B3 boundary-condition schematic (Reviewer 4, comment 3), drawn from Section 3.3 of the manuscript and checked
against the B3 solver (data_generate_B3_dataset.solve_one_sample and data_generate_B3):
  * half model theta in [0, pi] (y >= 0), mirror plane y = 0 with u_y = 0 (constraints[sym, 1]);
  * outer housing r = R_out = 1 fixed, u = 0 (constraints[outer, :]);
  * inner core bonded over the whole groove profile r = R_in(z); every core node gets the rigid-body rotation by phi
    about the y-axis through (0, 0, L_z/2) (rigid_rotation_displacement), all three components prescribed;
  * end faces z = 0 and z = L_z traction-free;
  * groove: raised cosine, depth 0.20, half-width 0.15, R_in0 = 0.5, rho = 2 w^2/(d pi^2) = 0.0228;
  * evaluation sphere of the paper (Section 7.3): centre at the groove bottom (0.30, 0, 0.50), radius 2 rho.

    python3 paper/revision/make_b3_bc_schematic.py   ->  paper/figures/b3_bc_schematic.{png,pdf}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Wedge

R_IN0, R_OUT, LZ, DEPTH, HW = 0.5, 1.0, 1.0, 0.20, 0.15
RHO = 2 * HW ** 2 / (DEPTH * np.pi ** 2)
INK, LOAD, FIX, RUB, CORE = "#1f1f1f", "#c0392b", "#2c3e50", "#eef3f8", "#d5d8dc"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def r_in(z):
    z = np.asarray(z, float)
    r = np.full_like(z, R_IN0)
    b = np.abs(z - LZ / 2) < HW
    r[b] = R_IN0 - DEPTH / 2 * (1 + np.cos(np.pi * (z[b] - LZ / 2) / HW))
    return r


def arrow(ax, a, b, color=INK, lw=1.0, style="-|>"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                                    mutation_scale=9))


def hatch(ax, p0, p1, side, n=12, size=0.04, color=FIX):
    p0, p1, s = np.asarray(p0, float), np.asarray(p1, float), np.asarray(side, float)
    ax.plot(*zip(p0, p1), color=color, lw=2.0)
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    for a in np.linspace(0, 1, n):
        q = p0 + a * (p1 - p0)
        ax.plot(*zip(q, q + size * (s - 0.7 * t)), color=color, lw=0.8)


def top_view(ax):
    ax.add_patch(Wedge((0, 0), R_OUT, 0, 180, width=R_OUT - R_IN0, fc=RUB, ec=INK, lw=1.2))
    ax.add_patch(Wedge((0, 0), R_IN0, 0, 180, fc=CORE, ec=INK, lw=1.0))
    ax.add_patch(Wedge((0, 0), R_IN0 - DEPTH, 0, 180, fc="none", ec=INK, lw=0.6, ls="--"))
    th = np.linspace(0, np.pi, 40)
    for a in th[1:-1:3]:
        e = np.array([np.cos(a), np.sin(a)])
        ax.plot(*zip(e * R_OUT, e * (R_OUT + 0.06)), color=FIX, lw=0.8)
    ax.plot(R_OUT * np.cos(th), R_OUT * np.sin(th), color=FIX, lw=2.0)
    ax.text(-0.5, 1.12, r"outer housing fixed, $\mathbf{u}=\mathbf{0}$", ha="center", fontsize=8.5, color=FIX)
    ax.text(-0.2, 0.36, "rigid\ncore", ha="center", va="center", fontsize=8)
    ax.text(-0.74, 0.42, "rubber", ha="center", fontsize=8.5)
    ax.plot([-1.05, 1.05], [0, 0], color=FIX, lw=1.6)
    ax.text(0.0, -0.13, r"mirror plane $y=0$: $u_y=0$", ha="center", fontsize=8.5, color=FIX)
    ax.plot([0, 0], [-0.02, 1.25], color=LOAD, lw=1.0, ls="-.")
    ax.text(0.04, 1.28, r"rocking axis ($y$, at $z=L_z/2$)", fontsize=8.5, color=LOAD)
    ax.text(-0.62, -0.32, r"$R_{\mathrm{in}}=0.5$ (dashed: $0.3$ at the groove bottom), $R_{\mathrm{out}}=1$",
            fontsize=8, ha="left")
    arrow(ax, (-1.15, -0.25), (-0.9, -0.25)); ax.text(-0.88, -0.25, "$x$", va="center", fontsize=9)
    arrow(ax, (-1.15, -0.25), (-1.15, 0.0)); ax.text(-1.15, 0.02, "$y$", ha="center", va="bottom", fontsize=9)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.4, 1.4)
    ax.set_title(r"(a) top view: half model $\theta\in[0,\pi]$", fontsize=10)


def section(ax):
    z = np.linspace(0, LZ, 400)
    r = r_in(z)
    for s in (1, -1):
        ax.add_patch(Polygon(np.c_[np.r_[s * r, s * np.full(2, R_OUT)], np.r_[z, LZ, 0]][[*range(400), 400, 401]],
                             closed=True, fc=RUB, ec="none"))
        ax.plot(s * r, z, color=LOAD, lw=1.6)
        hatch(ax, (s * R_OUT, 0), (s * R_OUT, LZ), side=(s, 0), n=12)
    ax.add_patch(Polygon(np.c_[np.r_[r, -r[::-1]], np.r_[z, z[::-1]]], closed=True, fc=CORE, ec="none"))
    ax.text(0, 0.86, "rigid core", ha="center", fontsize=8.5)
    ax.text(0.75, 0.86, "rubber", ha="center", fontsize=8.5)
    ax.text(1.12, 0.5, r"housing fixed, $\mathbf{u}=\mathbf{0}$", rotation=90, va="center", fontsize=8.5, color=FIX)
    ax.text(0.78, 0.12, "bonded\ninterface", fontsize=8, color=LOAD, ha="center")
    arrow(ax, (0.7, 0.17), (0.51, 0.2), color=LOAD, lw=0.8)
    ax.text(0.0, -0.08, "end faces $z=0$, $z=L_z$ traction-free", ha="center", fontsize=8.5)
    # rotation phi about y through (0, 0, L_z/2)
    c = np.array([0.0, LZ / 2])
    ax.plot(*c, marker="o", ms=4, color=LOAD)
    arc = FancyArrowPatch(posA=(0.16 * np.cos(2.4), LZ / 2 + 0.16 * np.sin(2.4)),
                          posB=(0.16 * np.cos(0.9), LZ / 2 + 0.16 * np.sin(0.9)),
                          connectionstyle="arc3,rad=-0.5", arrowstyle="-|>", mutation_scale=9, color=LOAD, lw=1.1)
    ax.add_patch(arc)
    ax.text(-0.22, LZ / 2 + 0.22, r"prescribed rotation $\phi$ about $y$", ha="center", fontsize=8.5, color=LOAD)
    ax.text(0.0, LZ / 2 - 0.1, r"$(0,0,L_z/2)$", ha="center", fontsize=8)
    ax.add_patch(plt.Rectangle((0.2, 0.3), 0.4, 0.4, fill=False, ec=INK, lw=0.7, ls=":"))
    ax.text(0.6, 0.72, "(c)", fontsize=8, ha="right")
    arrow(ax, (-1.25, -0.02), (-1.0, -0.02)); ax.text(-0.98, -0.02, "$x$", va="center", fontsize=9)
    arrow(ax, (-1.25, -0.02), (-1.25, 0.23)); ax.text(-1.25, 0.25, "$z$", ha="center", va="bottom", fontsize=9)
    ax.set_xlim(-1.3, 1.25); ax.set_ylim(-0.15, 1.08)
    ax.set_title("(b) meridian section $y=0$", fontsize=10)


def zoom(ax):
    z = np.linspace(0.3, 0.7, 400)
    r = r_in(z)
    ax.add_patch(Polygon(np.c_[np.r_[r, 0.6, 0.6], np.r_[z, 0.7, 0.3]], closed=True, fc=RUB, ec="none"))
    ax.add_patch(Polygon(np.c_[np.r_[r, 0.2, 0.2], np.r_[z, 0.7, 0.3]], closed=True, fc=CORE, ec="none"))
    ax.plot(r, z, color=LOAD, lw=1.6)
    cx, cz = R_IN0 - DEPTH, LZ / 2
    ax.add_patch(Circle((cx, cz), 2 * RHO, fc="none", ec=INK, lw=1.3))
    ax.plot(cx, cz, marker="+", color=INK, ms=7)
    ax.text(cx + 2 * RHO + 0.012, cz + 0.035, "evaluation region\n(sphere, radius $2\\rho=0.0456$,\n"
            "centre $(0.30,0,0.50)$;\nonly its rubber part is used)", fontsize=8, va="bottom")
    arrow(ax, (cx, cz), (cx + 2 * RHO * np.cos(-0.6), cz + 2 * RHO * np.sin(-0.6)))
    ax.text(0.47, 0.34, r"groove: depth $0.20$, half-width $0.15$," "\n" r"$\rho\approx0.0228$", fontsize=8)
    ax.text(0.23, 0.62, "rigid core", fontsize=8.5)
    ax.set_xlim(0.2, 0.6); ax.set_ylim(0.3, 0.7)
    ax.set_xlabel("$x$ (= $r$ on $y=0$)", fontsize=9); ax.set_ylabel("$z$", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title("(c) groove, enlarged", fontsize=10)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.2, 0.95]})
    top_view(axs[0]); section(axs[1]); zoom(axs[2])
    for ax in axs[:2]:
        ax.set_aspect("equal"); ax.axis("off")
    axs[2].set_aspect("equal")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"b3_bc_schematic.{ext}"), dpi=300, bbox_inches="tight")
    print("written", os.path.abspath(os.path.join(OUT, "b3_bc_schematic.png")), "rho", RHO)


if __name__ == "__main__":
    main()
