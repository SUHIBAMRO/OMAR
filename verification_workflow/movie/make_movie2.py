"""Explainer movie (first version, 18 Dec 2026): simulations, verification, the problem platform, neural operators,
stresses, the optimised FEM solver, break-even, KINN and the agent's memory, with offline narration (Piper TTS)
and subtitles. Numbers from the scored result files; simulation frames from prep_data.py.

    python verification_workflow/movie/make_movie2.py
"""
import json
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
VA = os.path.join(ROOT, "Practical_Examples", "omar_pfem", "verification_agent")
DATA, AUD = os.path.join(HERE, "data"), os.path.join(HERE, "audio")
OUT = os.path.join(HERE, "explainer_v1_2026-12-18.mp4")
FPS, W, H = 24, 12.8, 7.2
BG, FG, MUTED, ACC, ACC2, GRID = "#0b1118", "#f3f5f7", "#8f9caa", "#4cc3ff", "#ffb347", "#26313d"
plt.rcParams.update({"font.size": 17, "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})
NARR = dict(json.load(open(os.path.join(HERE, "narration.json"))))
DUR = json.load(open(os.path.join(AUD, "durations.json")))
PAD = 0.9


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def new_fig():
    f = plt.figure(figsize=(W, H), dpi=100)
    f.patch.set_facecolor(BG)
    return f


def heading(f, text, a=1.0):
    f.text(0.05, 0.93, text, fontsize=25, weight="bold", va="top", alpha=a)


def subtitle(f, key, t, d):
    txt = NARR[key]
    words = txt.split()
    # show the sentence being spoken: split the narration into two halves by time
    half = len(words) // 2
    part = " ".join(words[:half]) if t < d * 0.5 else " ".join(words[half:])
    import textwrap
    f.text(0.5, 0.045, "\n".join(textwrap.wrap(part, 95)), ha="center", va="bottom", fontsize=13.5, color=FG,
           bbox=dict(boxstyle="round,pad=0.45", fc="#000000", ec="none", alpha=0.55))


def axes(f, rect, grid=True):
    ax = f.add_axes(rect)
    ax.set_facecolor(BG)
    if grid:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax


def p2_tri(x, e):
    """Linear sub-triangulation of P2 triangles (vertices 0-2, midsides 3: 01, 4: 12, 5: 02)."""
    t = np.vstack([e[:, [0, 3, 5]], e[:, [3, 1, 4]], e[:, [5, 4, 2]], e[:, [3, 4, 5]]])
    return mtri.Triangulation(x[:, 0], x[:, 1], t)


# ------------------------------------------------------------------ scenes ------------------------------
def s_title(f, t, d):
    a = ease(t / 1.2)
    f.text(0.5, 0.60, "When is a neural operator really", ha="center", fontsize=38, weight="bold", alpha=a)
    f.text(0.5, 0.50, "faster than a finite element solver?", ha="center", fontsize=38, weight="bold", alpha=a,
           color=ACC)
    f.text(0.5, 0.37, "An autonomous verification agent for nonlinear elasticity", ha="center", fontsize=19,
           color=MUTED, alpha=ease((t - 1) / 1.2))


LR = np.load(os.path.join(DATA, "load_ramp.npz"))


def s_load(f, t, d):
    heading(f, "Solving a hyperelastic plate with the finite element method")
    x, e, U = LR["nodes"], LR["elements"], LR["u"]
    k = int(min(len(U) - 1, ease(t / (d * 0.85)) * (len(U) - 1)))
    u = U[k]
    ax = f.add_axes([0.08, 0.13, 0.62, 0.72])
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")
    mag_max = np.abs(U[-1]).max() * 1.0
    vm = np.tile(LR["vm"][k], 4)
    vmax = np.percentile(LR["vm"][-1], 99)
    for sx in (1, -1):
        for sy in (1, -1):
            xs = np.c_[sx * (x[:, 0] + u[:, 0]), sy * (x[:, 1] + u[:, 1])]
            tri = p2_tri(xs, e)
            ax.tripcolor(tri, facecolors=vm, cmap="inferno", vmin=0, vmax=vmax)
            ax.triplot(mtri.Triangulation(xs[:, 0], xs[:, 1], e[:, :3]), color="#ffffff", lw=0.15, alpha=0.25)
    lim = 10 + mag_max * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.85, lim * 0.85)
    frac = (k + 1) / len(U)
    f.text(0.75, 0.70, "load", fontsize=18, color=MUTED)
    f.text(0.75, 0.63, f"{100 * frac:.0f} %", fontsize=34, weight="bold", color=ACC2)
    f.text(0.75, 0.52, "neo-Hookean, plane strain\nquadratic triangles\nNewton's method", fontsize=15, color=MUTED,
           va="top", linespacing=1.6)
    f.text(0.75, 0.30, "colour: von Mises stress\n(full plate by symmetry,\ndeformation to scale)", fontsize=13,
           color=MUTED, va="top", linespacing=1.5)


RF = np.load(os.path.join(DATA, "refinement.npz"))


def s_mesh(f, t, d):
    heading(f, "Graded meshes and verified reference solutions")
    lv = list(RF["levels"])
    k = min(len(lv) - 1, int(t / (d / len(lv))))
    n = lv[k]
    x, e = RF[f"nodes_{n}"], RF[f"elements_{n}"]
    ax = f.add_axes([0.05, 0.15, 0.6, 0.7])
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.triplot(mtri.Triangulation(x[:, 0], x[:, 1], e), color=ACC, lw=0.5 if n < 8 else 0.25)
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-0.5, 10.5)
    f.text(0.70, 0.72, f"level {n}", fontsize=32, weight="bold")
    f.text(0.70, 0.64, f"{len(e)} elements", fontsize=17, color=MUTED)
    err = RF["err"][k]
    f.text(0.70, 0.54, "mean error vs reference" if np.isfinite(err) else "reference level", fontsize=15, color=MUTED)
    f.text(0.70, 0.47, f"{err:.1e}" if np.isfinite(err) else "verified to 1e-4", fontsize=24, color=ACC2, weight="bold")
    f.text(0.70, 0.34, "elements shrink toward the\nre-entrant corner of the step,\nwhere the stress is singular",
           fontsize=14, color=MUTED, va="top", linespacing=1.5)


GAL = json.load(open(os.path.join(DATA, "gallery.json")))


def draw_shape(ax, s, color):
    o = np.array(s["outer"], float)
    ax.add_patch(Polygon(o, closed=True, fc=color, ec="none", alpha=0.9))
    for h in s["holes"]:
        if "circle" in h:
            cx, cy, r = h["circle"]
            ax.add_patch(Circle((cx, cy), r, fc=BG, ec="none"))
        else:
            ax.add_patch(Polygon(np.array(h["polygon"]), closed=True, fc=BG, ec="none"))
    for bc in s["bcs"]:
        (x0, y0), (x1, y1) = bc["segment"]
        ax.plot([x0, x1], [y0, y1], color=ACC2 if bc["type"] == "traction" else "#ff6b6b", lw=2.5)
    ax.set_xlim(o[:, 0].min() - 1, o[:, 0].max() + 1)
    ax.set_ylim(o[:, 1].min() - 1, o[:, 1].max() + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def s_platform(f, t, d):
    heading(f, "A platform of verified problem classes")
    for i, s in enumerate(GAL[:16]):
        if t < 0.35 + i * (d * 0.55 / 16):
            continue
        r, c = divmod(i, 4)
        ax = f.add_axes([0.04 + c * 0.235, 0.63 - r * 0.165, 0.21, 0.14])
        draw_shape(ax, s, ACC if i < 8 else "#7bd88f")
    f.text(0.97, 0.88, "8 hand-made", color=ACC, ha="right", fontsize=15)
    f.text(0.97, 0.84, "8 of 16 generated", color="#7bd88f", ha="right", fontsize=15)
    f.text(0.97, 0.80, "red: support   orange: load", color=MUTED, ha="right", fontsize=12)


def s_operators(f, t, d):
    heading(f, "Seven neural operators, equal tuning")
    Z = json.load(open(os.path.join(VA, "no_zoo_score.json")))
    tab = Z["table_mean_l2"]
    archs = ["deeponet", "deeponet_ff", "transolver", "transolver_film", "gnot", "mgn"]
    names = ["DeepONet", "DeepONet\nFourier", "Transolver", "Transolver\nFiLM", "GNOT", "MeshGraph\nNet"]
    gm = np.array([np.exp(np.mean([np.log(tab[c][a]["rel_L2"]) for c in tab])) for a in archs]) * 1e3
    ax = axes(f, [0.09, 0.2, 0.86, 0.6])
    g = ease(t / 2.5)
    ax.bar(range(6), gm * g, color=[ACC if a == "transolver_film" else MUTED for a in archs])
    ax.set_xticks(range(6), names, fontsize=13)
    ax.set_ylabel("displacement error (x 1e-3)\ngeometric mean, 8 classes", fontsize=13)
    if t > d * 0.55:
        ax.annotate("parameters modulate\nevery block", (3, gm[3]), (3, gm[3] + 2.5), ha="center", color=ACC,
                    fontsize=14, arrowprops=dict(arrowstyle="->", color=ACC))


SF = np.load(os.path.join(DATA, "stress_fields.npz")) if os.path.exists(os.path.join(DATA, "stress_fields.npz")) else None


def s_stress(f, t, d):
    heading(f, "Stresses: displacements are not enough")
    if SF is None:
        return
    x, e = SF["nodes"], SF["elements"]
    tri = mtri.Triangulation(x[:, 0], x[:, 1], e[:, :3])
    ref = SF["ref"]
    vmax = np.nanpercentile(ref, 95)
    panels = [("reference (FEM)", ref), ("operator trained on L2", SF["l2"]), ("trained on L2 + H1", SF["l2h1"])]
    for i, (lab, v) in enumerate(panels):
        if t < 0.3 + i * d * 0.25:
            continue
        ax = f.add_axes([0.02 + i * 0.33, 0.24, 0.31, 0.56])
        ax.set_facecolor(BG)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.tripcolor(tri, facecolors=np.clip(np.nan_to_num(v, nan=vmax * 3), 0, vmax), cmap="inferno", vmin=0, vmax=vmax)
        ax.set_title(lab, color=FG if i == 0 else (ACC2 if i == 1 else ACC), fontsize=15)
    f.text(0.5, 0.20, "von Mises stress, stepped plate (same colour scale); illustration from a small CPU training",
           ha="center", fontsize=12, color=MUTED)


def bars(f, t, labels, lo, hi, cols, ylab, ylim):
    ax = axes(f, [0.1, 0.2, 0.85, 0.6])
    mid = np.sqrt(np.array(lo) * np.array(hi))
    g = ease(t / 2.5)
    ax.bar(range(len(labels)), mid ** g * ylim[0] ** (1 - g), color=cols)
    ax.errorbar(range(len(labels)), mid, yerr=[mid - np.array(lo), np.array(hi) - mid], fmt="none", ecolor=FG,
                capsize=6, alpha=g)
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(labels)), labels, fontsize=13)
    ax.set_ylabel(ylab, fontsize=14)
    return ax


def s_fem(f, t, d):
    heading(f, "An optimised GPU-native FEM solver")
    bars(f, t, ["scikit-fem\n(CPU reference)", "torch-fem\n(GPU)", "TensorMesh\n(GPU)", "optimised\n(CPU)", "optimised\n(GPU)"],
         [0.15, 0.62, 0.22, 0.012, 0.023], [1.30, 0.93, 0.42, 0.087, 0.046], [MUTED, MUTED, MUTED, ACC, ACC],
         "seconds per sample", (0.005, 3))
    f.text(0.95, 0.86, "same solutions to 1e-10", ha="right", fontsize=14, color=ACC)


def s_breakeven(f, t, d):
    heading(f, "When does a neural operator pay off?")
    F = json.load(open(os.path.join(VA, "fem_fast_score.json")))
    rows = F["F6_breakeven"]["rows"]
    rc = list(rows)
    old = np.array([rows[c]["break_even_old"] for c in rc])
    new = np.array([rows[c]["break_even_new"] for c in rc])
    ax = axes(f, [0.1, 0.2, 0.85, 0.6])
    x = np.arange(len(rc))
    g = ease(t / 3)
    ax.bar(x - 0.2, old, 0.38, color=MUTED, label="against earlier FEM")
    ax.bar(x + 0.2, new ** g * old ** (1 - g), 0.38, color=ACC, label="against optimised FEM")
    ax.set_yscale("log")
    ax.set_xticks(x, list("ABCDEFGH"))
    ax.set_xlabel("problem class", fontsize=14)
    ax.set_ylabel("queries to break even", fontsize=14)
    ax.legend(frameon=False, loc="upper left", fontsize=13)


def s_kinn(f, t, d):
    heading(f, "Physics-informed networks: KINN")
    K = json.load(open(os.path.join(VA, "kinn_accel_score.json")))["K6_fem"]["fastest"]["plate_nh/0.001"]
    ax = axes(f, [0.1, 0.2, 0.85, 0.6])
    vals = [K["baseline_seconds"], K["kinn"][0], K["fem_seconds"]]
    labs = ["KINN\npaper setting", "KINN\naccelerated", "FEM\nsame GPU"]
    g = ease(t / 2.5)
    ax.bar(range(3), np.array(vals) ** g * 0.01 ** (1 - g), color=[MUTED, ACC, ACC2])
    ax.set_yscale("log")
    ax.set_ylim(0.01, 3000)
    ax.set_xticks(range(3), labs, fontsize=14)
    ax.set_ylabel("seconds to an error of 1e-3", fontsize=14)
    for i, v in enumerate(vals):
        if t > 2.5:
            ax.text(i, v * 1.4, f"{v:.3g} s", ha="center", fontsize=15)


def s_memory(f, t, d):
    heading(f, "The agent's memory")
    ax = f.add_axes([0, 0.1, 1, 0.75])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    src = ["FEM measurements", "neural-operator results", "KINN runs", "refuted predictions", "implementation lessons"]
    for i, s in enumerate(src):
        if t < 0.3 + i * 0.9:
            continue
        y = 7.8 - i * 1.7
        ax.add_patch(FancyBboxPatch((0.6, y - 0.45), 4.6, 0.9, boxstyle="round,pad=0.1", fc="#1a2530", ec=MUTED))
        ax.text(2.9, y, s, ha="center", va="center", fontsize=14, color=ACC2 if "refuted" in s else FG)
        ax.add_patch(FancyArrowPatch((5.3, y), (7.0, 4.5), arrowstyle="->", mutation_scale=15, color=MUTED))
    ax.add_patch(FancyBboxPatch((7.1, 3.6), 3.2, 1.8, boxstyle="round,pad=0.15", fc="#12324a", ec=ACC, lw=2))
    ax.text(8.7, 4.5, "memory", ha="center", va="center", fontsize=20, weight="bold", color=ACC)
    if t > d * 0.6:
        ax.add_patch(FancyArrowPatch((10.5, 4.5), (12.0, 4.5), arrowstyle="->", mutation_scale=18, color=ACC))
        ax.add_patch(FancyBboxPatch((12.1, 3.6), 3.4, 1.8, boxstyle="round,pad=0.15", fc="#1a2530", ec="#7bd88f"))
        ax.text(13.8, 4.5, "decision on a\nnew problem", ha="center", va="center", fontsize=15, color="#7bd88f")


def s_end(f, t, d):
    a = ease(t / 1.0)
    f.text(0.5, 0.60, "Fast. Verified. Honest about what failed.", ha="center", fontsize=32, weight="bold", alpha=a)
    f.text(0.5, 0.47, "20 pre-registered predictions: 10 confirmed, 10 refuted", ha="center", fontsize=18, color=ACC,
           alpha=a)
    f.text(0.5, 0.25, "Omar Amro  |  Chair of Computational Mechanics, Bauhaus-Universitaet Weimar", ha="center",
           fontsize=14, color=MUTED, alpha=a)


SCENES = [("title", s_title), ("load", s_load), ("mesh", s_mesh), ("platform", s_platform), ("operators", s_operators),
          ("stress", s_stress), ("fem", s_fem), ("breakeven", s_breakeven), ("kinn", s_kinn), ("memory", s_memory),
          ("end", s_end)]


def main():
    tmp = tempfile.mkdtemp()
    k = 0
    wavs = []
    for key, draw in SCENES:
        d = DUR[key] + PAD
        n = int(round(d * FPS))
        for i in range(n):
            f = new_fig()
            t = i / FPS
            draw(f, t, d)
            if key not in ("title", "end"):
                subtitle(f, key, t, d)
            fade = min(1, i / 5, (n - 1 - i) / 5)
            if fade < 1:
                f.add_artist(plt.Rectangle((0, 0), 1, 1, transform=f.transFigure, color=BG, alpha=1 - fade, zorder=100))
            f.savefig(os.path.join(tmp, f"f{k:05d}.png"), facecolor=BG)
            plt.close(f)
            k += 1
        # narration padded to the exact scene length
        w = os.path.join(tmp, f"a_{key}.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(AUD, f"{key}.wav"), "-af",
                        f"adelay=300|300,apad", "-t", f"{n / FPS:.3f}", "-ar", "22050", "-ac", "1", w], check=True)
        wavs.append(w)
    lst = os.path.join(tmp, "list.txt")
    open(lst, "w").write("".join(f"file '{w}'\n" for w in wavs))
    audio = os.path.join(tmp, "narration.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, audio], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%05d.png"),
                    "-i", audio, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", OUT], check=True)
    print("wrote", OUT, os.path.getsize(OUT), "bytes,", k, "frames,", round(k / FPS, 1), "s")


if __name__ == "__main__":
    main()
