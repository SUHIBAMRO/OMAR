"""Explainer movie, version 3 (18 Dec 2026): one continuous animation, no slides.

Story: the three original benchmarks (B1 square block, B2 quarter ring, B3 rubber bushing) with their real finite
element solutions -> the neural-operator idea and the groove comparison -> the automated verification workflow
-> what it found. Every drawing and chart is built on screen. Scenes overlap by a cross-dissolve; narration
(Piper TTS, offline) and subtitles. Content about the work only.

Data: data/case_B1.npz, data/case_B2.npz, data/gallery_all.json (prep_cases.py); data/refinement.npz,
data/stress_fields.npz (prep_data.py); revision_results/maps.npz (B3 groove maps); the *_score.json files.

    python verification_workflow/movie/make_movie3.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import wave
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import matplotlib.tri as mtri                                      # noqa: E402
import numpy as np                                                 # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import Normalize                            # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PF = os.path.join(ROOT, "Practical_Examples", "omar_pfem")
VA = os.path.join(PF, "verification_agent")
DATA, AUD = os.path.join(HERE, "data"), os.path.join(HERE, "audio3")
OUT = os.path.join(HERE, "explainer_v3_2026-12-18.mp4")
FPS, WPX, HPX = 24, 1280, 720
XF = 0.6                                         # cross-dissolve between scenes (s)
LEAD = 0.35                                      # narration starts this long after the scene
BG, FG, MUTED, ACC, ACC2, GRN, RED, GRID = ("#0b1118", "#f3f5f7", "#8f9caa", "#4cc3ff", "#ffb347", "#7bd88f",
                                            "#ff6b6b", "#26313d")
CMAP = "plasma"
plt.rcParams.update({"font.size": 16, "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})
NARR = dict(json.load(open(os.path.join(HERE, "narration3.json"))))
DUR = json.load(open(os.path.join(AUD, "durations.json")))


# ------------------------------------------------------------------ helpers -----------------------------
def clamp(x):
    return min(max(x, 0.0), 1.0)


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def typed(s, p):
    return s[:int(round(len(s) * clamp(p)))]


def stage(f):
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.set_facecolor(BG)
    return ax


def panel(ax, items, t, x=9.6, y0=6.4, dy=0.62):
    """Right-hand text panel; items = [(start time, text, style)], typed in one after another."""
    for i, (ts, txt, style) in enumerate(items):
        p = clamp((t - ts) / 0.8)
        if p <= 0:
            continue
        kw = dict(fontsize=24, weight="bold", color=FG) if style == "h" else dict(fontsize=16, color=MUTED)
        if style == "a":
            kw = dict(fontsize=16, color=ACC2)
        if style == "b":
            kw = dict(fontsize=16, color=ACC)
        ax.text(x, y0 - i * dy - (0.25 if i else 0), typed(txt, p), va="center", **kw)


def sentences(key):
    s = re.split(r"(?<=[.!?])\s+", NARR[key].strip())
    n = np.array([len(x) + 12 for x in s], float)
    c = np.concatenate([[0], np.cumsum(n)]) / n.sum() * DUR[key]
    return s, c


def subtitle(f, key, t):
    s, c = sentences(key)
    tt = t - LEAD
    if tt < 0 or tt > c[-1] + 0.4:
        return
    i = min(int(np.searchsorted(c, tt, side="right")) - 1, len(s) - 1)
    f.text(0.5, 0.035, "\n".join(textwrap.wrap(s[i], 92)), ha="center", va="bottom", fontsize=14, color=FG,
           bbox=dict(boxstyle="round,pad=0.4", fc="#000000", ec="none", alpha=0.6), zorder=50)


def quads(ax, xy, el, vals=None, cmap=CMAP, norm=None, fc="#1d2b38", ec=ACC, lw=0.4, alpha=1.0, z=2):
    pc = PolyCollection(xy[el], edgecolors=ec, linewidths=lw, alpha=alpha, zorder=z)
    if vals is not None:
        pc.set_array(vals)
        pc.set_cmap(cmap)
        pc.set_norm(norm)
    else:
        pc.set_facecolor(fc)
    ax.add_collection(pc)
    return pc


def cbar(f, rect, cmap, vmin, vmax, label, a=1.0):
    if a <= 0:
        return
    ax = f.add_axes(rect)
    ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap, extent=[vmin, vmax, 0, 1], alpha=a)
    ax.set_yticks([])
    ax.tick_params(labelsize=11, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(label, fontsize=12, color=MUTED, alpha=a)


def arrow(ax, p0, p1, color=FG, lw=1.6, ms=10, a=1.0, z=5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, alpha=a,
                                 zorder=z, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ data --------------------------------
B1 = dict(np.load(os.path.join(DATA, "case_B1.npz")))
B2 = dict(np.load(os.path.join(DATA, "case_B2.npz")))
GAL = json.load(open(os.path.join(DATA, "gallery_all.json")))
RF = dict(np.load(os.path.join(DATA, "refinement.npz")))
SF = dict(np.load(os.path.join(DATA, "stress_fields.npz")))
MAPS = dict(np.load(os.path.join(PF, "revision_results", "maps.npz")))
B3S = 7                                                      # the sample shown in the paper's groove figure
S1, O1 = 4.0, np.array([2.5, 2.0])                           # B1 on the stage: x, y in [0, 1] -> box
S2, O2 = 2.0, np.array([2.5, 2.0])                           # B2: radius 2 -> same box
MAG1, MAG2 = 40.0, 25.0
N1 = Normalize(0, float(np.percentile(B1["vm"][-1], 99)))
N2 = Normalize(0, float(np.percentile(B2["vm"][-1], 99)))
NE1 = Normalize(float(B1["E_nodes"].min()), float(B1["E_nodes"].max()))


def ramp(case, lam):
    """Displacement and element stress at load fraction lam, interpolated between the solved load levels."""
    fr = np.concatenate([[0.0], case["fracs"]])
    U = np.concatenate([np.zeros_like(case["u"][:1]), case["u"]])
    V = np.concatenate([np.zeros_like(case["vm"][:1]), case["vm"]])
    k = int(np.clip(np.searchsorted(fr, lam) - 1, 0, len(fr) - 2))
    w = (lam - fr[k]) / (fr[k + 1] - fr[k])
    return (1 - w) * U[k] + w * U[k + 1], (1 - w) * V[k] + w * V[k + 1]


def b1_xy(lam=0.0):
    u, vm = ramp(B1, lam)
    return O1 + S1 * (B1["nodes"] + MAG1 * u), vm


def b2_xy(lam=0.0):
    u, vm = ramp(B2, lam)
    return O2 + S2 * (B2["nodes"] + MAG2 * u), vm


def b1_elem_E():
    return B1["E_nodes"][B1["elements"]].mean(1)


def groove_r(z):
    z = np.asarray(z, float)
    r = np.full_like(z, 0.5)
    band = np.abs(z - 0.5) < 0.15
    r[band] = 0.5 - 0.1 * (1 + np.cos(np.pi * (z[band] - 0.5) / 0.15))
    return r


def b3_tri():
    r, z = MAPS["coords__fine__r"].astype(float), MAPS["coords__fine__z"].astype(float)
    tri = mtri.Triangulation(r, z)
    T = tri.triangles
    rc, zc = r[T].mean(1), z[T].mean(1)
    e = np.max([np.hypot(r[T[:, i]] - r[T[:, (i + 1) % 3]], z[T[:, i]] - z[T[:, (i + 1) % 3]]) for i in range(3)], 0)
    keep = (rc > groove_r(zc) - 1e-4) & (e < 0.02)
    return r, z, T[keep]


B3R, B3Z, B3T = b3_tri()
B3F = {"ref": MAPS[f"reference__fine__s{B3S}"][:, 6],
       "pi": MAPS[f"pi_baseline__fine_query__s{B3S}"][:, 6],
       "loc": MAPS[f"item_2_local_integration_refinement_seed_1_paper_s_headline___fine_query__s{B3S}"][:, 6],
       "fem": MAPS[f"fem6840__fine_transfer__s{B3S}"][:, 6]}
B3N = Normalize(0, float(np.percentile(B3F["ref"], 99.5)))
B3ERR = {k: float(np.sqrt(np.sum((B3F[k] - B3F["ref"]) ** 2) / np.sum(B3F["ref"] ** 2))) for k in ("pi", "loc", "fem")}


def b3_field(ax, key, reveal=None, alpha=1.0):
    T = B3T
    if reveal is not None:
        T = T[reveal(B3R[T].mean(1), B3Z[T].mean(1))]
    if len(T):
        ax.tripcolor(mtri.Triangulation(B3R, B3Z, T), B3F[key], shading="gouraud", cmap=CMAP, norm=B3N, alpha=alpha,
                     rasterized=True)


def groove_axes(f, rect, lim=((0.28, 0.74), (0.24, 0.76))):
    ax = f.add_axes(rect)
    ax.set_facecolor(BG)
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect("equal")
    ax.axis("off")
    zz = np.linspace(0, 1, 400)
    ax.fill_betweenx(zz, 0, groove_r(zz), color="#5d6b78", zorder=1)
    ax.plot(groove_r(zz), zz, color=RED, lw=1.5, zorder=3)
    return ax


# ------------------------------------------------------------------ scenes -------------------------------
def s_intro(f, t, d):
    ax = stage(f)
    el = B1["elements"]
    xy0 = B1["nodes"]
    move = seg(t, d - 2.6, d - 0.6)
    o = (1 - move) * np.array([6.0, 1.5]) + move * O1
    xy = o + S1 * xy0
    c = xy0[el].mean(1)
    order = np.hypot(c[:, 0], c[:, 1]) / np.sqrt(2)
    show = order <= seg(t, 0.2, 4.0) * 1.02
    if show.any():
        quads(ax, xy, el[show], fc="#16212c", ec=ACC, lw=0.6)
    a = 1 - move
    ax.text(8, 7.7, typed("Simulating soft solids", seg(t, 1.0, 2.6)), ha="center", fontsize=40, weight="bold",
            alpha=a)
    ax.text(8, 6.85, typed("finite elements, neural operators, and how to compare them fairly", seg(t, 2.6, 4.6)),
            ha="center", fontsize=20, color=ACC, alpha=a)
    n = int(show.sum())
    if 0 < n:
        ax.text(10.6 * (1 - move) + 7.0 * move, 3.4, f"{n} elements", fontsize=16, color=MUTED, alpha=a)


def b1_support(ax, a, n_ticks):
    y = O1[1]
    ax.plot([O1[0], O1[0] + S1], [y, y], color=RED, lw=3, alpha=a, zorder=6)
    for i in range(n_ticks):
        x = O1[0] + S1 * i / 20
        ax.plot([x, x - 0.18], [y, y - 0.22], color=RED, lw=1.4, alpha=a, zorder=6)


def b1_arrows(ax, xy, lam, g):
    top = np.where(np.abs(B1["nodes"][:, 1] - 1) < 1e-12)[0]
    top = top[np.argsort(B1["nodes"][top, 0])]
    for k, n in enumerate(top):
        L = 0.11 * abs(B1["top_t"][k]) * g * (0.35 + 0.65 * lam)
        if L < 0.02:
            continue
        x, y = xy[n]
        arrow(ax, (x, y + 0.08 + L), (x, y + 0.08), color=ACC2, lw=1.4, ms=8)


def s_b1(f, t, d):
    ax = stage(f)
    xy, _ = b1_xy(0)
    el = B1["elements"]
    sweep = seg(t, 0.4, 2.4)
    c = B1["nodes"][el].mean(1)
    quads(ax, xy, el, fc="#16212c", ec=ACC, lw=0.3, alpha=0.6)
    on = c[:, 0] <= sweep * 1.02
    if on.any():
        quads(ax, xy, el[on], vals=b1_elem_E()[on], cmap="viridis", norm=NE1, ec="#0b1118", lw=0.2)
    cbar(f, [0.12, 0.84, 0.2, 0.025], "viridis", NE1.vmin, NE1.vmax, "Young's modulus E (random field)", sweep)
    b1_support(ax, seg(t, 2.6, 3.0), int(21 * seg(t, 2.6, 3.6)))
    b1_arrows(ax, xy, 0.0, seg(t, 3.8, 5.4))
    panel(ax, [(0.2, "B1  square block", "h"), (0.8, "2D, plane strain, neo-Hookean", ""),
               (1.4, "E and Poisson ratio: random fields", ""), (2.6, "bottom edge fixed", "a"),
               (3.8, "top edge: random traction, mean -5", "a"), (5.6, "20 x 20 elements (21 x 21 nodes)", "")], t)


def s_b1solve(f, t, d):
    ax = stage(f)
    lam = seg(t, 0.8, d - 1.6)
    xy, vm = b1_xy(lam)
    el = B1["elements"]
    fadeE = 1 - seg(t, 0.0, 0.8)
    xy0, _ = b1_xy(0)
    if fadeE > 0:
        quads(ax, xy0, el, vals=b1_elem_E(), cmap="viridis", norm=NE1, ec="#0b1118", lw=0.2, alpha=fadeE, z=3)
    quads(ax, xy, el, vals=vm, norm=N1, ec="#0b1118", lw=0.2, alpha=1 - fadeE * 0.999)
    ax.plot(*(O1[None, :] + S1 * np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])).T, color=MUTED, lw=0.8,
            ls="--", zorder=1)
    b1_support(ax, 1, 21)
    b1_arrows(ax, xy, lam, 1)
    cbar(f, [0.12, 0.84, 0.2, 0.025], CMAP, 0, N1.vmax, "von Mises stress", seg(t, 0.4, 1.2))
    ax.text(9.6, 6.3, "load", fontsize=18, color=MUTED)
    ax.add_patch(Rectangle((9.6, 5.35), 4.5, 0.4, fc=GRID, ec="none"))
    ax.add_patch(Rectangle((9.6, 5.35), 4.5 * lam, 0.4, fc=ACC2, ec="none"))
    ax.text(14.3, 5.55, f"{100 * lam:3.0f} %", fontsize=18, va="center", weight="bold")
    step = max(1, int(np.ceil(lam * 10))) if lam > 0 else 0
    ax.text(9.6, 4.6, f"load step {step} / 10", fontsize=16, color=FG)
    ax.text(9.6, 4.0, "Newton iterations to equilibrium", fontsize=15, color=MUTED)
    ax.text(9.6, 3.1, f"deformation shown x {MAG1:.0f}", fontsize=14, color=MUTED)
    ax.text(9.6, 2.6, "dashed: undeformed shape", fontsize=14, color=MUTED)


def s_b2(f, t, d):
    ax = stage(f)
    el = B2["elements"]
    m = seg(t, 0.2, 2.4)
    xyA, _ = b1_xy(0)
    lam = seg(t, 4.0, d - 1.2)
    xyB, vm = b2_xy(lam)
    xyB0, _ = b2_xy(0)
    if m < 1:
        xy = (1 - m) * xyA + m * xyB0
        quads(ax, xy, el, fc="#16212c", ec=ACC, lw=0.5)
    else:
        th = np.linspace(0, np.pi / 2, 100)
        ax.plot(O2[0] + S2 * np.cos(th), O2[1] + S2 * np.sin(th), color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.plot(O2[0] + 2 * S2 * np.cos(th), O2[1] + 2 * S2 * np.sin(th), color=MUTED, lw=0.8, ls="--", zorder=1)
        if lam > 0:
            quads(ax, xyB, el, vals=vm, norm=N2, ec="#0b1118", lw=0.2)
        else:
            quads(ax, xyB, el, fc="#16212c", ec=ACC, lw=0.5)
        g = seg(t, 2.6, 3.8)
        n = int(11 * g)
        for i in range(n):                                     # rollers: symmetry conditions
            s = 1 + i / 10
            ax.add_patch(Circle((O2[0] + S2 * s, O2[1] - 0.1), 0.08, fc="none", ec=RED, lw=1.2, zorder=6))
            ax.add_patch(Circle((O2[0] - 0.1, O2[1] + S2 * s), 0.08, fc="none", ec=RED, lw=1.2, zorder=6))
        inner = np.where(np.abs(np.linalg.norm(B2["nodes"], axis=1) - 1) < 1e-9)[0]
        thn = np.arctan2(B2["nodes"][inner, 1], B2["nodes"][inner, 0])
        inner = inner[np.argsort(thn)]
        ga = seg(t, 3.0, 4.0)
        for k, nidx in enumerate(inner):
            L = 0.12 * B2["inner_p"][k] * ga * (0.35 + 0.65 * lam)
            if L < 0.03:
                continue
            x, y = xyB[nidx]
            th0 = B2["inner_th"][k]
            e = np.array([np.cos(th0), np.sin(th0)])
            arrow(ax, (x - e[0] * (L + 0.05), y - e[1] * (L + 0.05)), (x - e[0] * 0.05, y - e[1] * 0.05),
                  color=ACC2, lw=1.3, ms=8)
        cbar(f, [0.12, 0.84, 0.2, 0.025], CMAP, 0, N2.vmax, "von Mises stress", seg(t, 4.0, 4.6))
    panel(ax, [(0.3, "B2  quarter ring", "h"), (1.0, "inner radius 1, outer radius 2", ""),
               (3.0, "inner arc: random pressure, mean 5", "a"), (2.6, "straight edges: symmetry", "a"),
               (3.4, "outer arc: free", ""), (4.0, f"deformation shown x {MAG2:.0f}", "")], t)


def b3_surfaces(ax3, t, phi):
    th_h = np.pi * seg(t, 0.2, 2.2)
    th_c = np.pi * seg(t, 1.6, 3.4)
    z = np.linspace(0, 1, 60)
    if th_h > 0.02:
        TH, Z = np.meshgrid(np.linspace(0, th_h, 40), z)
        ax3.plot_surface(np.cos(TH), np.sin(TH), Z, color="#6f8fb0", alpha=0.22, linewidth=0, shade=False)
        ax3.plot(np.cos(np.linspace(0, th_h, 60)), np.sin(np.linspace(0, th_h, 60)), 0, color="#9fb8d0", lw=1)
        ax3.plot(np.cos(np.linspace(0, th_h, 60)), np.sin(np.linspace(0, th_h, 60)), 1, color="#9fb8d0", lw=1)
    if th_c > 0.02:
        TH, Z = np.meshgrid(np.linspace(0, th_c, 40), z)
        R = groove_r(Z)
        X, Y = R * np.cos(TH), R * np.sin(TH)
        Xr = X * np.cos(phi) + (Z - 0.5) * np.sin(phi)
        Zr = -X * np.sin(phi) + (Z - 0.5) * np.cos(phi) + 0.5
        ax3.plot_surface(Xr, Y, Zr, color=ACC2, alpha=0.95, linewidth=0, shade=True)
        for zc in (0.0, 1.0):                                     # rubber end faces (half annuli)
            th = np.linspace(0, th_c, 40)
            rr = np.array([0.5, 1.0])
            THr, RR = np.meshgrid(th, rr)
            xa = RR * np.cos(THr)
            ax3.plot_surface(xa, RR * np.sin(THr), np.full_like(xa, zc), color="#c9d6e2", alpha=0.25 * seg(t, 3.0, 4),
                             linewidth=0, shade=False)


def s_b3(f, t, d):
    ax = stage(f)
    ax3 = f.add_axes([0.0, 0.08, 0.58, 0.86], projection="3d")
    ax3.set_facecolor(BG)
    ax3.set_axis_off()
    ax3.set_box_aspect((2, 1, 1))
    ax3.set_xlim(-1, 1)
    ax3.set_ylim(0, 1)
    ax3.set_zlim(0, 1)
    ax3.view_init(elev=22, azim=-62 + 20 * t / d)
    rock = seg(t, 4.2, 5.0)
    phi = 0.2 * seg(t, 4.2, 6.2)                                    # 0.05 rad, drawn x 4
    b3_surfaces(ax3, t, phi)
    panel(ax, [(0.2, "B3  rubber bushing (3D)", "h"), (0.6, "outer housing: fixed", ""),
               (1.8, "inner core: rigid, rocking rotation", "a"), (3.0, "rubber in between, neo-Hookean", ""),
               (3.6, "half model, mirror symmetry", "")], t, x=9.8)
    if rock > 0:
        ax.text(9.8, 2.7, "rotation 0.05 rad, shown x 4", fontsize=14, color=MUTED, alpha=rock)


def s_b3groove(f, t, d):
    ax = stage(f)
    z = seg(t, 2.6, 4.8)
    full, win = ((-0.04, 1.04), (-0.04, 1.04)), ((0.28, 0.74), (0.24, 0.76))
    lim = tuple(tuple((1 - z) * a + z * b for a, b in zip(fa, wa)) for fa, wa in zip(full, win))
    ga = f.add_axes([0.05, 0.12, 0.42, 0.78])
    ga.set_facecolor(BG)
    ga.set_xlim(*lim[0])
    ga.set_ylim(*lim[1])
    ga.set_aspect("equal")
    ga.axis("off")
    zz = np.linspace(0, 1, 400)
    tr = seg(t, 0.2, 1.8)
    k = max(2, int(400 * tr))
    ga.fill_betweenx(zz, groove_r(zz), 1, color="#c9d6e2", alpha=0.18 * seg(t, 1.0, 2.0), zorder=0)
    ga.fill_betweenx(zz[:k], 0, groove_r(zz[:k]), color="#5d6b78", zorder=1)
    ga.plot(groove_r(zz[:k]), zz[:k], color=RED, lw=2, zorder=3)
    ga.plot([1, 1], [0, tr], color="#9fb8d0", lw=3, zorder=3)
    for i in range(int(16 * tr)):
        ga.plot([1, 1.03], [i / 15, i / 15 + 0.03], color="#9fb8d0", lw=1)
    if t < 2.8:
        a = 1 - seg(t, 2.2, 2.8)
        ga.text(0.18, 0.86, "rigid core", fontsize=14, color=FG, ha="center", alpha=a * seg(t, 1, 1.6))
        ga.text(0.75, 0.86, "rubber", fontsize=14, color=FG, ha="center", alpha=a * seg(t, 1, 1.6))
        ga.text(0.93, 0.08, "housing", fontsize=12, color="#9fb8d0", ha="right", alpha=a * seg(t, 1, 1.6))
    rv = seg(t, 5.0, 8.2) * 0.45
    if rv > 0:
        b3_field(ga, "ref", reveal=lambda r, zc: np.hypot(r - 0.3, zc - 0.5) < rv)
        cbar(f, [0.565, 0.26, 0.2, 0.025], CMAP, 0, B3N.vmax, "von Mises stress", seg(t, 5.0, 5.6))
    panel(ax, [(0.2, "Meridian section", "h"), (1.6, "groove: depth 0.2, tip radius 0.023", "a"),
               (5.0, "reference FEM: 950,400 elements", "b"),
               (6.4, "low stress inside the groove,", ""), (6.8, "local peaks at its shoulders", "")], t, x=9.0)


NET = [5, 7, 7, 5]


def s_operator(f, t, d):
    ax = stage(f)
    # inputs
    a_in = seg(t, 0.2, 1.0)
    if a_in > 0:
        xy = np.array([1.0, 4.4]) + 2.0 * B1["nodes"]
        quads(ax, xy, B1["elements"], vals=b1_elem_E(), cmap="viridis", norm=NE1, ec="none", lw=0, alpha=a_in)
        ax.text(2.0, 6.75, "material field", fontsize=13, ha="center", color=MUTED, alpha=a_in)
    tp = seg(t, 0.6, 1.8)
    if tp > 0:
        n = max(2, int(len(B1["top_x"]) * tp))
        ax.plot(1.0 + 2.0 * B1["top_x"][:n], 3.0 + 0.12 * B1["top_t"][:n] + 0.6, color=ACC2, lw=2.2)
        ax.plot([1.0, 3.0], [3.6, 3.6], color=GRID, lw=0.8)
        ax.text(2.0, 3.9, "load profile", fontsize=13, ha="center", color=MUTED, alpha=tp)
    # network
    xs = np.linspace(5.0, 10.2, len(NET))
    pos = [np.c_[np.full(n, x), np.linspace(4.65 - 0.3 * (n - 1), 4.65 + 0.3 * (n - 1), n)] for n, x in zip(NET, xs)]
    ea = seg(t, 1.4, 2.8)
    pulse = (t - 3.0) / 2.6
    segs, cols = [], []
    for li in range(len(NET) - 1):
        for p in pos[li]:
            for q in pos[li + 1]:
                segs.append([p, q])
                mid = (li + 0.5) / (len(NET) - 1)
                h = np.exp(-((pulse - mid) / 0.12) ** 2) if 0 <= pulse <= 1.2 else 0
                cols.append((0.3 + 0.7 * h, 0.76, 1.0, (0.12 + 0.75 * h) * ea))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.9, zorder=2))
    for li, P in enumerate(pos):
        h = np.exp(-((pulse - li / (len(NET) - 1)) / 0.12) ** 2) if 0 <= pulse <= 1.2 else 0
        for p in P:
            ax.add_patch(Circle(p, 0.16, fc=ACC if h > 0.3 else "#1d2b38", ec=ACC, lw=1.2, alpha=ea, zorder=3))
    ax.text(7.6, 7.25, typed("neural operator", seg(t, 1.6, 2.6)), ha="center", fontsize=20, weight="bold")
    if ea > 0:
        arrow(ax, (3.4, 4.65), (4.6, 4.65), color=MUTED, a=ea)
        arrow(ax, (10.6, 4.65), (11.8, 4.65), color=MUTED, a=ea)
    # output
    ro = seg(t, 5.0, 6.6)
    if ro > 0:
        u, vm = ramp(B1, 1.0)
        xy = np.array([12.1, 3.4]) + 2.6 * (B1["nodes"] + MAG1 * u)
        c = B1["nodes"][B1["elements"]].mean(1)
        on = c[:, 0] <= ro * 1.02
        quads(ax, xy, B1["elements"][on], vals=vm[on], norm=N1, ec="none", lw=0)
        ax.text(13.4, 6.75, "solution field", fontsize=13, ha="center", color=MUTED, alpha=ro)
    # cost bars
    cb = seg(t, 6.8, 7.4)
    if cb > 0:
        ax.text(1.0, 2.15, "finite element solve", fontsize=14, color=FG, alpha=cb)
        ax.text(1.0, 1.45, "trained operator", fontsize=14, color=FG, alpha=cb)
        fe = seg(t, 7.2, 10.2)
        ax.add_patch(Rectangle((4.6, 2.0), 8.0 * fe, 0.32, fc=ACC2, ec="none", alpha=cb))
        ax.text(4.7 + 8.0 * fe, 2.15, "load steps x Newton iterations" if fe > 0.98 else "", fontsize=12,
                color=MUTED, va="center")
        op = seg(t, 7.2, 7.5)
        ax.add_patch(Rectangle((4.6, 1.3), 0.35 * op, 0.32, fc=ACC, ec="none", alpha=cb))
        ax.text(5.1, 1.45, "one forward pass", fontsize=12, color=ACC, va="center", alpha=op)
        ax.text(9.0, 1.45, "(after a one-time training cost)", fontsize=12, color=MUTED, va="center",
                alpha=seg(t, 9.6, 10.4))


def s_compare(f, t, d):
    ax = stage(f)
    items = [("ref", "reference FEM\n950,400 elements", 0.3, FG), ("pi", "physics-informed\noperator", 2.6, ACC),
             ("loc", "operator, locally\nrefined integration", 6.2, ACC), ("fem", "FEM, 6,840 elements", 9.0, ACC2)]
    for i, (k, lab, ts, col) in enumerate(items):
        p = seg(t, ts, ts + 1.4)
        if p <= 0:
            continue
        x0 = 0.03 + i * 0.245 + 0.04 * (1 - p)
        ga = groove_axes(f, [x0, 0.22, 0.22, 0.53])
        b3_field(ga, k, reveal=lambda r, z: z > 0.76 - 0.52 * p, alpha=p)
        f.text(x0 + 0.11, 0.775, lab, ha="center", va="bottom", fontsize=14, color=col, alpha=p)
        if k != "ref":
            q = seg(t, ts + 1.2, ts + 2.8)
            val = 100 * B3ERR[k] * q
            f.text(x0 + 0.11, 0.155, f"{val:4.0f} %", ha="center", fontsize=28, weight="bold", color=col, alpha=p)
            f.text(x0 + 0.11, 0.125, "rel. L2 error, von Mises", ha="center", fontsize=11, color=MUTED, alpha=p)
    cbar(f, [0.4, 0.925, 0.2, 0.02], CMAP, 0, B3N.vmax, "von Mises stress near the groove (one test case)", seg(t, 0.3, 1))


WF = ["problem class", "register\npredictions", "verified FE\nreference", "train and run", "score", "memory"]


def s_workflow(f, t, d):
    ax = stage(f)
    c, rx, ry = np.array([8.0, 4.7]), 5.6, 2.7
    ang = np.pi / 2 - np.arange(len(WF)) * 2 * np.pi / len(WF)
    P = c + np.c_[rx * np.cos(ang), ry * np.sin(ang)]
    per = 5.0
    dot = (t - 3.4) / per % 1 if t > 3.4 else None
    for i in range(len(WF)):
        p = seg(t, 0.3 + 0.45 * i, 0.8 + 0.45 * i)
        if p <= 0:
            continue
        a0, a1 = ang[i] - 0.33, ang[(i + 1) % len(WF)] + 0.33 - (2 * np.pi if i == len(WF) - 1 else 0)
        if i == len(WF) - 1:
            a1 = ang[0] - 2 * np.pi + 0.33
        pa = seg(t, 0.6 + 0.45 * i, 1.2 + 0.45 * i)
        if pa > 0:
            aa = np.linspace(a0, a0 + (a1 - a0) * pa, 40)
            ax.plot(c[0] + rx * np.cos(aa), c[1] + ry * np.sin(aa), color=MUTED, lw=1.6, zorder=1)
            if pa > 0.95:
                arrow(ax, (c[0] + rx * np.cos(aa[-3]), c[1] + ry * np.sin(aa[-3])),
                      (c[0] + rx * np.cos(aa[-1]), c[1] + ry * np.sin(aa[-1])), color=MUTED, ms=14)
        hl = 0
        if dot is not None:
            da = (dot * len(WF) - i) % len(WF)
            hl = max(0, 1 - min(da, len(WF) - da) / 0.5)
        ec = ACC if hl > 0.05 else "#3a4856"
        ax.add_patch(FancyBboxPatch(P[i] - [1.15, 0.45], 2.3, 0.9, boxstyle="round,pad=0.08", fc="#12202c",
                                    ec=ec, lw=1.5 + 2 * hl, alpha=p, zorder=3))
        ax.text(*P[i], WF[i], ha="center", va="center", fontsize=14, color=FG, alpha=p, zorder=4)
    if dot is not None:
        a = np.pi / 2 - dot * 2 * np.pi
        ax.add_patch(Circle(c + [rx * np.cos(a), ry * np.sin(a)], 0.14, fc=ACC, ec="none", zorder=5))
    # centre: verification by mesh refinement
    ra = seg(t, 6.5, 7.3) * (1 - seg(t, d - 1.4, d - 0.6))
    if ra > 0:
        lv = list(RF["levels"])
        k = min(len(lv) - 1, int(max(0, t - 6.5) / 1.1))
        n = lv[k]
        x, e = RF[f"nodes_{n}"], RF[f"elements_{n}"]
        sx = 3.4 / 20
        ax.triplot(mtri.Triangulation(c[0] - 1.7 + sx * x[:, 0], c[1] - 1.05 + sx * x[:, 1], e), color=ACC,
                   lw=0.5 if n < 8 else 0.25, alpha=ra)
        ax.text(c[0], c[1] + 0.95, f"mesh refinement, level {n}", ha="center", fontsize=13, color=MUTED, alpha=ra)


def shape_draw(ax, s, box, p, col):
    o = np.array(s["outer"], float)
    lo, hi = o.min(0), o.max(0)
    sc = min(box[2] / (hi - lo)[0], box[3] / (hi - lo)[1])
    off = np.array(box[:2]) + (np.array(box[2:]) - sc * (hi - lo)) / 2 - sc * lo
    O = off + sc * o
    loop = np.vstack([O, O[:1]])
    L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(loop, axis=0).T))])
    s_len = p * L[-1] / 0.6 if p < 0.6 else L[-1]
    k = np.searchsorted(L, s_len)
    pts = loop[:max(k, 1)]
    if k < len(loop):
        w = (s_len - L[k - 1]) / (L[k] - L[k - 1]) if k > 0 else 0
        pts = np.vstack([pts, loop[k - 1] + w * (loop[k] - loop[k - 1])])
    ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.6, zorder=3)
    fa = clamp((p - 0.6) / 0.4)
    if fa > 0:
        poly = ax.add_patch(Polygon(O, closed=True, fc=col, ec="none", alpha=0.75 * fa, zorder=2))
        for h in s["holes"]:
            if "circle" in h:
                cx, cy, r = h["circle"]
                hp = Circle(off + sc * np.array([cx, cy]), sc * r, fc=BG, ec=col, lw=1, alpha=fa, zorder=4)
            else:
                hp = Polygon(off + sc * np.array(h["polygon"]), closed=True, fc=BG, ec=col, lw=1, alpha=fa, zorder=4)
            ax.add_patch(hp)
            hp.set_clip_path(poly)
        for bc in s["bcs"]:
            (x0, y0), (x1, y1) = bc["segment"]
            q = off + sc * np.array([[x0, y0], [x1, y1]])
            ax.plot(q[:, 0], q[:, 1], color=ACC2 if bc["type"] == "traction" else RED, lw=2.4, alpha=fa, zorder=5)


def s_platform(f, t, d):
    ax = stage(f)
    nh = ng = 0
    for i, s in enumerate(GAL):
        ts = 0.3 + i * 0.24
        p = clamp((t - ts) / 1.0)
        if p <= 0:
            continue
        r, c = divmod(i, 6)
        box = (0.5 + c * 2.55, 6.15 - r * 1.5, 2.25, 1.15)
        shape_draw(ax, s, box, p, ACC if i < 8 else GRN)
        if p >= 1:
            nh, ng = nh + (i < 8), ng + (i >= 8)
    ax.text(15.6, 8.35, f"designed by hand: {nh}", ha="right", fontsize=16, color=ACC)
    ax.text(15.6, 7.85, f"generated automatically: {ng}  (reference data being computed)", ha="right",
            fontsize=16, color=GRN)
    ax.text(15.6, 7.4, "red: support    orange: load", ha="right", fontsize=12, color=MUTED, alpha=seg(t, 1, 2))


def chart_axes(f, rect, t, t0=0.0):
    ax = f.add_axes(rect)
    ax.set_facecolor(BG)
    a = seg(t, t0, t0 + 0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_alpha(a)
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.label.set_alpha(a)
    return ax, a


def s_operators(f, t, d):
    ax0 = stage(f)
    Z = json.load(open(os.path.join(VA, "no_zoo_score.json")))
    tab = Z["table_mean_l2"]
    archs = ["deeponet", "deeponet_ff", "lno", "gnot", "mgn", "transolver", "transolver_film"]
    names = ["DeepONet", "DeepONet\nFourier", "LNO", "GNOT", "MeshGraph\nNet", "Transolver", "Transolver\nFiLM"]
    gm = np.array([np.exp(np.mean([np.log(tab[c][a]["rel_L2"]) for c in tab])) for a in archs]) * 1e3
    ax, a = chart_axes(f, [0.1, 0.22, 0.86, 0.56], t)
    hl = seg(t, 6.6, 7.4)
    for i, v in enumerate(gm):
        g = seg(t, 0.8 + 0.55 * i, 1.6 + 0.55 * i)
        best = archs[i] == "transolver_film"
        col = ACC if best else MUTED
        alpha = 1.0 if best else 1 - 0.5 * hl
        ax.bar(i, v * g, color=col, alpha=alpha, width=0.62)
        if g >= 1:
            ax.text(i, v + 0.25, f"{v:.1f}", ha="center", fontsize=13, color=col, alpha=alpha)
    ax.set_xlim(-0.6, len(archs) - 0.4)
    ax.set_ylim(0, gm.max() * 1.25)
    ax.set_xticks(range(len(archs)), names, fontsize=12)
    for lab in ax.get_xticklabels():
        lab.set_alpha(a)
    ax.set_ylabel("displacement error x 1e-3\n(geometric mean over 8 classes)", fontsize=13)
    ax0.text(0.8, 7.7, typed("Seven architectures, same tuning budget", seg(t, 0.1, 1.2)), fontsize=22, weight="bold")
    if hl > 0:
        i = archs.index("transolver_film")
        ax.annotate("parameters modulate every block\nbest on 6 of 8 classes", (i, gm[i] + 0.9), (i - 1.6, gm.max() * 1.05),
                    ha="center", color=ACC, fontsize=14, alpha=hl, arrowprops=dict(arrowstyle="->", color=ACC, alpha=hl))


def s_stress(f, t, d):
    ax0 = stage(f)
    x, e = SF["nodes"], SF["elements"]
    tri = mtri.Triangulation(x[:, 0], x[:, 1], e[:, :3])
    ref = SF["ref"]
    vmax = float(np.nanpercentile(ref, 95))
    panels = [("reference (FEM)", ref, FG, 0.3), ("trained on displacements", SF["l2"], ACC2, 1.8),
              ("+ displacement gradient", SF["l2h1"], ACC, 3.6)]
    for i, (lab, v, col, ts) in enumerate(panels):
        p = seg(t, ts, ts + 1.2)
        if p <= 0:
            continue
        ax = f.add_axes([0.03 + i * 0.325, 0.53, 0.29, 0.29])
        ax.set_facecolor(BG)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.3, 20.3)
        ax.set_ylim(-0.3, 10.3)
        c = x[e[:, :3]].mean(1)
        vv = np.clip(np.nan_to_num(v, nan=vmax * 3), 0, vmax)
        m = c[:, 0] > 20 * p
        trm = mtri.Triangulation(x[:, 0], x[:, 1], e[:, :3], mask=m)
        if (~m).any():
            ax.tripcolor(trm, facecolors=vv, cmap=CMAP, vmin=0, vmax=vmax)
        ax.set_title(lab, color=col, fontsize=14, alpha=p)
    ax0.text(0.5, 7.85, "von Mises stress, stepped plate (illustration)", fontsize=13, color=MUTED,
             alpha=seg(t, 0.3, 1))
    # per-class chart from the scored runs (DeepONet, finals)
    Z6 = json.load(open(os.path.join(VA, "no_zoo_score.json")))["Z6_h1_loss"]["deeponet"]
    cls = list(Z6)
    a2 = seg(t, 5.2, 6.0)
    if a2 > 0:
        ax, _ = chart_axes(f, [0.1, 0.16, 0.86, 0.29], t, 5.2)
        xs = np.arange(len(cls))
        lo = 1e-3
        for i, c in enumerate(cls):
            g1 = seg(t, 5.6 + 0.3 * i, 6.4 + 0.3 * i)
            g2 = seg(t, 8.2 + 0.3 * i, 9.0 + 0.3 * i)
            v1, v2 = Z6[c]["stress_l2"], Z6[c]["stress_l2h1"]
            ax.bar(i - 0.2, v1 ** g1 * lo ** (1 - g1) - lo, 0.38, bottom=lo, color=ACC2)
            ax.bar(i + 0.2, v2 ** g2 * lo ** (1 - g2) - lo, 0.38, bottom=lo, color=ACC)
            if g2 >= 1:
                ax.text(i, max(v1, v2) * 2.2, f"/{v1 / v2:.0f}" if v1 > v2 else "no gain", ha="center", fontsize=11,
                        color=FG if v1 > v2 else RED)
        ax.set_yscale("log")
        ax.set_ylim(lo, 1e5)
        ax.set_xticks(xs, list("ABCDEFGH"), fontsize=12)
        ax.set_ylabel("stress error\n(DeepONet)", fontsize=12)
        ax.text(0.30, 0.99, "trained on displacements", color=ACC2, transform=ax.transAxes, fontsize=12, va="top")
        ax.text(0.56, 0.99, "+ gradient", color=ACC, transform=ax.transAxes, fontsize=12, va="top",
                alpha=seg(t, 8.2, 8.8))


RACE = [("scikit-fem (CPU, reference)", 0.15, 1.30, MUTED), ("torch-fem (GPU)", 0.62, 0.93, MUTED),
        ("TensorMesh (GPU)", 0.22, 0.42, MUTED), ("optimised solver (CPU)", 0.012, 0.087, ACC),
        ("optimised solver (GPU)", 0.023, 0.046, ACC)]


def s_fem(f, t, d):
    ax = stage(f)
    ax.text(0.8, 7.7, typed("Samples solved per second of computing", seg(t, 0.1, 1.2)), fontsize=22, weight="bold")
    clock = seg(t, 1.4, 9.4) ** 1.0
    tile = 0.24
    for i, (lab, lo, hi, col) in enumerate(RACE):
        y = 6.4 - i * 1.05
        a = seg(t, 0.4 + 0.15 * i, 1.0 + 0.15 * i)
        ax.text(0.8, y, lab, fontsize=15, color=FG if col == ACC else MUTED, va="center", alpha=a)
        ts = np.sqrt(lo * hi)
        n = int(clock / ts)
        for j in range(min(n, 40)):
            ax.add_patch(Rectangle((5.6 + j * tile, y - 0.18), tile * 0.82, 0.36, fc=col, ec="none", zorder=3))
        ax.plot([5.6, 15.3], [y - 0.26, y - 0.26], color=GRID, lw=0.8, alpha=a)
        ax.text(15.6, y, f"{n}", fontsize=17, va="center", ha="right", weight="bold", color=col, alpha=a)
        ax.text(5.6, y + 0.36, f"{lo:g} to {hi:g} s per sample", fontsize=10, color=MUTED, alpha=a)
    ax.text(15.6, 7.75, f"computing time {clock:4.2f} s", fontsize=15, color=MUTED, ha="right", alpha=seg(t, 1.2, 1.6))
    q = seg(t, 9.6, 10.4)
    ax.text(0.8, 7.1, "same solutions as scikit-fem (max. relative difference 1.3e-10);  optimised CPU path 10 to 16 x "
                      "faster than scikit-fem", fontsize=14, color=ACC, alpha=q)
    ax.text(0.8, 1.65, "bars use the typical time per sample (geometric mean of the range); all solvers in the same "
                       "cluster job", fontsize=10, color=MUTED, alpha=seg(t, 1.2, 1.6))


def s_breakeven(f, t, d):
    ax0 = stage(f)
    rows = json.load(open(os.path.join(VA, "fem_fast_score.json")))["F6_breakeven"]["rows"]
    rc = list(rows)
    ax, a = chart_axes(f, [0.12, 0.2, 0.84, 0.58], t)
    ax.set_yscale("log")
    ax.set_ylim(2e3, 8e5)
    ax.set_xlim(-0.6, len(rc) - 0.4)
    ax.set_xticks(range(len(rc)), list("ABCDEFGH"))
    ax.set_xlabel("problem class", fontsize=13)
    ax.set_ylabel("queries needed to repay training", fontsize=13)
    for i, c in enumerate(rc):
        o, n = rows[c]["break_even_old"], rows[c]["break_even_new"]
        p0 = seg(t, 0.6 + 0.15 * i, 1.0 + 0.15 * i)
        if p0 > 0:
            ax.plot(i, o, "o", color=MUTED, ms=10, alpha=p0)
        p1 = seg(t, 2.2 + 0.25 * i, 3.4 + 0.25 * i)
        if p1 > 0:
            y = o * (n / o) ** p1
            ax.plot([i, i], [o, y], color=ACC, lw=2.5)
            ax.plot(i, y, "o", color=ACC, ms=10)
            if p1 >= 1:
                ax.text(i + 0.12, np.sqrt(o * n), f"x{n / o:.1f}", fontsize=12, color=ACC, va="center")
    ax.text(0.01, 0.97, "against the earlier fastest FEM", color=MUTED, transform=ax.transAxes, fontsize=12,
            va="top", alpha=seg(t, 0.6, 1.2))
    ax.text(0.01, 0.89, "against the optimised FEM", color=ACC, transform=ax.transAxes, fontsize=12, va="top",
            alpha=seg(t, 2.2, 2.8))
    ax0.text(0.8, 7.7, typed("When does an operator pay off?", seg(t, 0.1, 1.0)), fontsize=22, weight="bold")


def s_kinn(f, t, d):
    ax = stage(f)
    K = json.load(open(os.path.join(VA, "kinn_accel_score.json")))["K6_fem"]["fastest"]["plate_nh/0.001"]
    rows = [("KINN, original setting", K["baseline_seconds"], MUTED), ("KINN, accelerated", K["kinn"][0], ACC),
            ("finite elements, same GPU", K["fem_seconds"], ACC2)]
    ax.text(0.8, 7.7, typed("Time to reach an error of 1e-3 (plate, neo-Hookean)", seg(t, 0.1, 1.2)), fontsize=22,
            weight="bold")
    lmin, lmax, x0, W = -2, 3, 5.4, 9.6

    def X(v):
        return x0 + W * (np.log10(v) - lmin) / (lmax - lmin)
    a = seg(t, 0.4, 1.0)
    ax.plot([x0, x0 + W], [2.2, 2.2], color=MUTED, lw=1, alpha=a)
    for e in range(lmin, lmax + 1):
        ax.plot([X(10.0 ** e)] * 2, [2.2, 2.05], color=MUTED, lw=1, alpha=a)
        ax.text(X(10.0 ** e), 1.75, f"{10.0 ** e:g} s", ha="center", fontsize=12, color=MUTED, alpha=a)
    for i, (lab, v, col) in enumerate(rows):
        y = 6.0 - i * 1.3
        g = seg(t, 1.0 + 1.6 * i, 2.4 + 1.6 * i)
        if g <= 0:
            continue
        cur = 10 ** (lmin + (np.log10(v) - lmin) * g)
        ax.add_patch(Rectangle((x0, y - 0.3), X(cur) - x0, 0.6, fc=col, ec="none"))
        ax.text(0.8, y, lab, fontsize=16, va="center", color=FG)
        ax.text(X(cur) + 0.15, y, f"{cur:.3g} s", fontsize=16, va="center", color=col, weight="bold")
    q = seg(t, 6.2, 7.0)
    ax.text(0.8, 2.75, f"here FEM is {K['ratio']:,.0f} x faster; 371 to 5,340 x across tolerances (neo-Hookean plate)",
            fontsize=14, color=ACC2, alpha=q)


SCORE = [("GPU finite elements", [("F1", 1), ("F2", 1), ("F3", 1), ("F4", 0), ("F5", 0), ("F6", 1)]),
         ("physics-informed network", [("K1", 0), ("K2", 0), ("K3", 0), ("K4", 0), ("K5", 0), ("K6", 1)]),
         ("neural operators", [("Z1", 1), ("Z2", 0), ("Z3", 1), ("Z4", 1), ("Z5", 1), ("Z7", 0), ("Z8", 0),
                               ("Z9", 1)])]


def s_score(f, t, d):
    ax = stage(f)
    ax.text(0.8, 7.7, typed("Predictions registered before the runs", seg(t, 0.1, 1.2)), fontsize=22, weight="bold")
    k = 0
    yes = no = 0
    for r, (lab, items) in enumerate(SCORE):
        y = 5.9 - r * 1.5
        ax.text(0.8, y, lab, fontsize=16, va="center", color=FG, alpha=seg(t, 0.4 + r * 0.3, 1.0 + r * 0.3))
        for j, (nm, ok) in enumerate(items):
            ts = 0.8 + k * 0.22
            k += 1
            p = seg(t, ts, ts + 0.4)
            if p <= 0:
                continue
            v = seg(t, ts + 0.5, ts + 0.8)
            col = (GRN if ok else ACC2) if v > 0.5 else "#3a4856"
            ax.add_patch(FancyBboxPatch((6.0 + j * 1.05, y - 0.4), 0.85, 0.8, boxstyle="round,pad=0.05", fc=col,
                                        ec="none", alpha=p))
            ax.text(6.425 + j * 1.05, y + 0.1, nm, ha="center", va="center", fontsize=12, color=BG if v > 0.5 else FG,
                    alpha=p, weight="bold")
            if v > 0.5:
                ax.text(6.425 + j * 1.05, y - 0.22, "\u2713" if ok else "\u2717", ha="center", va="center",
                        fontsize=13, color=BG, weight="bold")
                yes, no = yes + ok, no + (1 - ok)
    ax.text(15.6, 7.0, f"confirmed  {yes}", ha="right", fontsize=20, color=GRN, weight="bold")
    ax.text(15.6, 6.35, f"refuted  {no}", ha="right", fontsize=20, color=ACC2, weight="bold")
    ax.text(0.8, 1.75, "every outcome, positive or negative, is stored in the workflow's memory", fontsize=14,
            color=MUTED, alpha=seg(t, 5.5, 6.3))
    ax.text(0.8, 1.3, "Z6 still running; round F: one solver correction after its first run, labelled post hoc",
            fontsize=11, color=MUTED, alpha=seg(t, 5.5, 6.3))


def s_end(f, t, d):
    ax = stage(f)
    for i in range(3):
        p = seg(t, 0.2 + 0.4 * i, 1.2 + 0.4 * i)
        if p <= 0:
            continue
        dy = -0.8 * (1 - p)
        if i == 0:
            u, vm = ramp(B1, 1.0)
            xy = np.array([1.5, 3.9 + dy]) + 3.0 * (B1["nodes"] + MAG1 * u)
            quads(ax, xy, B1["elements"], vals=vm, norm=N1, ec="none", lw=0, alpha=p)
        elif i == 1:
            u, vm = ramp(B2, 1.0)
            xy = np.array([6.3, 3.9 + dy]) + 1.5 * (B2["nodes"] + MAG2 * u)
            quads(ax, xy, B2["elements"], vals=vm, norm=N2, ec="none", lw=0, alpha=p)
        else:
            ga = groove_axes(f, [0.69, 0.42 + dy / 9, 0.2, 0.4])
            b3_field(ga, "ref", alpha=p)
    ax.text(8, 2.6, typed("Verified simulations.  Fair comparisons.  An honest record of what works.",
                          seg(t, 1.8, 4.0)), ha="center", fontsize=20, weight="bold")
    ax.text(8, 1.9, "B1 square block     B2 quarter ring     B3 rubber bushing", ha="center", fontsize=14,
            color=MUTED, alpha=seg(t, 3.8, 4.6))


CH1, CH2, CH3, CH4 = ("1  The benchmark problems", "2  Neural operators", "3  The verification workflow",
                      "4  What the workflow found")
SCENES = [("intro", s_intro, 1.6, ""), ("b1", s_b1, 1.4, CH1), ("b1solve", s_b1solve, 1.6, CH1),
          ("b2", s_b2, 3.8, CH1), ("b3", s_b3, 2.6, CH1), ("b3groove", s_b3groove, 2.4, CH1),
          ("operator", s_operator, 1.4, CH2), ("compare", s_compare, 1.4, CH2),
          ("workflow", s_workflow, 1.0, CH3), ("platform", s_platform, 2.4, CH3),
          ("operators", s_operators, 1.0, CH4), ("stress", s_stress, 1.2, CH4), ("fem", s_fem, 1.0, CH4),
          ("breakeven", s_breakeven, 3.2, CH4), ("kinn", s_kinn, 1.2, CH4), ("score", s_score, 1.4, CH4),
          ("end", s_end, 2.8, "")]


def scene_len(i):
    key, _, pad, _ = SCENES[i]
    return DUR[key] + LEAD + pad


def render_frame(args):
    i, j, path = args
    key, fn, _, ch = SCENES[i]
    d = scene_len(i)
    t = j / FPS
    f = plt.figure(figsize=(WPX / 100, HPX / 100), dpi=100)
    f.patch.set_facecolor(BG)
    fn(f, t, d)
    if ch:
        prev = SCENES[i - 1][3] if i else ""
        a = 1.0 if prev == ch else seg(t, 0.3, 1.0)
        f.text(0.02, 0.965, ch, fontsize=13, color=MUTED, va="top", alpha=a)
    subtitle(f, key, t)
    f.savefig(path, facecolor=BG)
    plt.close(f)


def main(only=None):
    tmp = os.environ.get("MOVIE_TMP") or tempfile.mkdtemp()
    starts, s = [], 0.0
    for i in range(len(SCENES)):
        starts.append(s)
        s += scene_len(i) - XF
    total = starts[-1] + scene_len(len(SCENES) - 1)
    jobs = []
    for i in range(len(SCENES)):
        if only and SCENES[i][0] not in only:
            continue
        os.makedirs(os.path.join(tmp, f"s{i:02d}"), exist_ok=True)
        n = int(round(scene_len(i) * FPS))
        for j in range(n):
            p = os.path.join(tmp, f"s{i:02d}", f"f{j:05d}.png")
            if not os.path.exists(p):
                jobs.append((i, j, p))
    print(len(jobs), "frames to render in", tmp, flush=True)
    with Pool(os.cpu_count()) as pool:
        for k, _ in enumerate(pool.imap_unordered(render_frame, jobs, chunksize=8)):
            if k % 400 == 0:
                print(k, flush=True)
    if only:
        return tmp
    # audio: every narration placed at its scene start
    sr = 22050
    buf = np.zeros(int((total + 1) * sr), np.float32)
    for i, (key, *_r) in enumerate(SCENES):
        w = wave.open(os.path.join(AUD, f"{key}.wav"))
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        k0 = int((starts[i] + LEAD) * sr)
        buf[k0:k0 + len(a)] += a
    wav = os.path.join(tmp, "narration.wav")
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(buf, -1, 1) * 32767).astype(np.int16).tobytes())
    # video: cross-dissolve where two scenes overlap
    from PIL import Image
    nF = int(round(total * FPS))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{WPX}x{HPX}", "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-pix_fmt",
                           "yuv420p", "-crf", "19", "-preset", "medium", "-c:a", "aac", "-b:a", "128k", "-shortest",
                           OUT], stdin=subprocess.PIPE)

    def frame(i, T):
        j = min(int(round((T - starts[i]) * FPS)), int(round(scene_len(i) * FPS)) - 1)
        return np.asarray(Image.open(os.path.join(tmp, f"s{i:02d}", f"f{j:05d}.png")).convert("RGB"), np.float32)
    for k in range(nF):
        T = k / FPS
        act = [i for i in range(len(SCENES)) if starts[i] <= T < starts[i] + scene_len(i)]
        if len(act) == 1:
            img = frame(act[0], T)
        else:
            a, b = act[0], act[-1]
            w = clamp((T - starts[b]) / XF)
            img = (1 - w) * frame(a, T) + w * frame(b, T)
        fade = min(1.0, T / 0.6, (total - T) / 0.8)
        img = img * fade + np.array([11, 17, 24], np.float32) * (1 - fade)
        ff.stdin.write(img.astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", OUT, os.path.getsize(OUT), "bytes,", round(total, 1), "s")
    return tmp


if __name__ == "__main__":
    main(sys.argv[1:] or None)
