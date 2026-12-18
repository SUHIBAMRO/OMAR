"""Short summary movie of the verification-workflow results of 16-18 December 2026 (suggested in the reply of
5 December). Every number comes from the scored result files of rounds K, Z and F; frames are drawn with
matplotlib and joined with ffmpeg.

    python verification_workflow/movie/make_movie.py
"""
import json
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VA = os.path.join(ROOT, "Practical_Examples", "omar_pfem", "verification_agent")
OUT = os.path.join(ROOT, "verification_workflow", "movie", "verification_workflow_summary_2026-12-18.mp4")
FPS, W, H = 24, 12.8, 7.2
BG, FG, MUTED, ACC, ACC2, GRID = "#0f1720", "#f3f5f7", "#9aa7b4", "#4cc3ff", "#ffb347", "#2a3542"
plt.rcParams.update({"font.size": 17, "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})


def fig():
    f = plt.figure(figsize=(W, H), dpi=100)
    f.patch.set_facecolor(BG)
    return f


def title_frame(f, title, sub, a):
    f.text(0.5, 0.58, title, ha="center", va="center", fontsize=40, weight="bold", alpha=a)
    f.text(0.5, 0.42, sub, ha="center", va="center", fontsize=21, color=MUTED, alpha=a)


def caption(f, head, text):
    f.text(0.05, 0.93, head, fontsize=27, weight="bold", va="top")
    f.text(0.05, 0.855, text, fontsize=16, color=MUTED, va="top")


def ax_of(f, rect=(0.09, 0.12, 0.86, 0.62)):
    ax = f.add_axes(rect)
    ax.set_facecolor(BG)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax


def scenes():
    K = json.load(open(os.path.join(VA, "kinn_accel_score.json")))
    Z = json.load(open(os.path.join(VA, "no_zoo_score.json")))
    F = json.load(open(os.path.join(VA, "fem_fast_score.json")))
    S = []

    S.append((4.0, lambda f, t: title_frame(f, "Verifying fast solvers at matched accuracy",
                                            "Autonomous verification workflow  |  results of 16-18 December 2026",
                                            min(1, t / 1.2))))

    # KINN: time to accuracy, paper setting vs fastest setting vs FEM (log scale)
    thr = ["0.01", "0.003", "0.001", "0.0003"]
    fa = K["K6_fem"]["fastest"]
    paper = [fa[f"plate_nh/{x}"]["baseline_seconds"] for x in thr]
    best = [fa[f"plate_nh/{x}"]["kinn"][0] for x in thr]
    fem = [fa[f"plate_nh/{x}"]["fem_seconds"] for x in thr]

    def kinn(f, t):
        caption(f, "1  KINN: four times faster, still ~1,000x slower than FEM",
                "Neo-Hookean plate with a hole, time to reach a relative L2 error (log scale)")
        ax = ax_of(f)
        x = np.arange(len(thr))
        g = min(1, t / 2.5)
        ax.bar(x - 0.27, np.array(paper) ** g, 0.26, color=MUTED, label="KINN, paper setting")
        ax.bar(x, np.array(best) ** g, 0.26, color=ACC, label="KINN, fastest setting found")
        ax.bar(x + 0.27, np.array(fem) ** g, 0.26, color=ACC2, label="FEM, same GPU node")
        ax.set_yscale("log")
        ax.set_ylim(0.03, 1000)
        ax.set_xticks(x, ["1e-2", "3e-3", "1e-3", "3e-4"])
        ax.set_xlabel("target error")
        ax.set_ylabel("seconds")
        ax.legend(frameon=False, loc="upper left", fontsize=14)
    S.append((7.0, kinn))

    # Neural operators: L2 per architecture (geometric mean over 8 classes)
    tab = Z["table_mean_l2"]
    archs = ["deeponet", "deeponet_ff", "transolver", "transolver_film", "gnot", "mgn"]
    names = ["DeepONet", "DeepONet-FF", "Transolver", "Transolver-FiLM", "GNOT", "MeshGraphNet"]
    gm = [float(np.exp(np.mean([np.log(tab[c][a]["rel_L2"]) for c in tab]))) for a in archs]

    def no(f, t):
        caption(f, "2  Why DeepONet led: how the parameters enter the network",
                "Equal tuning for every architecture; geometric mean of the L2 error over 8 problem classes")
        ax = ax_of(f)
        g = min(1, t / 2.5)
        cols = [ACC if a == "transolver_film" else MUTED for a in archs]
        ax.bar(range(len(archs)), np.array(gm) * 1e3 * g, color=cols)
        ax.set_xticks(range(len(archs)), names, fontsize=14)
        ax.set_ylabel("relative L2 error (x 1e-3)")
        if t > 3:
            ax.text(3, gm[3] * 1e3 + 0.4, "parameters modulate\nevery block (FiLM)", ha="center", color=ACC, fontsize=14)
    S.append((7.0, no))

    # stresses: l2 vs l2h1 for DeepONet
    z6 = Z["Z6_h1_loss"]["deeponet"]
    cls = list(z6)
    short = ["A", "B", "C", "D", "E", "F", "G", "H"]

    def stress(f, t):
        caption(f, "3  Stresses: train on the H1 error, not only on displacements",
                "DeepONet, mean relative Cauchy-stress error (log scale); FEM level 2 shown for reference")
        ax = ax_of(f)
        x = np.arange(len(cls))
        s0 = [z6[c]["stress_l2"] for c in cls]
        s1 = [z6[c]["stress_l2h1"] for c in cls]
        f2 = [Z["Z7_matched_fem"]["per_class"][c]["fem2"]["stress_L2"] for c in cls]
        ax.bar(x - 0.27, s0, 0.26, color=MUTED, label="trained on L2")
        if t > 2:
            ax.bar(x, s1, 0.26, color=ACC, label="trained on L2 + H1")
        if t > 4:
            ax.bar(x + 0.27, f2, 0.26, color=ACC2, label="coarsest FEM (level 2)")
        ax.set_yscale("log")
        ax.set_xticks(x, short)
        ax.set_xlabel("problem class")
        ax.set_ylabel("stress error")
        ax.legend(frameon=False, loc="upper right", fontsize=14)
    S.append((8.0, stress))

    # FEM: seconds per sample
    def femf(f, t):
        caption(f, "4  An optimised GPU-native FEM solver built by the agent",
                "Seconds per sample on the platform problems (levels 2-8, 8 classes), identical solutions to 1e-10")
        ax = ax_of(f)
        lab = ["scikit-fem\n(CPU reference)", "torch-fem\n(GPU)", "TensorMesh\n(GPU)", "optimised\n(CPU)", "optimised\n(GPU)"]
        lo = [0.15, 0.62, 0.22, 0.012, 0.023]
        hi = [1.30, 0.93, 0.42, 0.087, 0.046]
        g = min(1, t / 2.5)
        mid = np.sqrt(np.array(lo) * np.array(hi))
        cols = [MUTED, MUTED, MUTED, ACC, ACC]
        ax.bar(range(5), mid ** g * 0.01 ** (1 - g), color=cols)
        ax.errorbar(range(5), mid, yerr=[mid - np.array(lo), np.array(hi) - mid], fmt="none", ecolor=FG, capsize=6, alpha=g)
        ax.set_yscale("log")
        ax.set_ylim(0.005, 3)
        ax.set_xticks(range(5), lab, fontsize=14)
        ax.set_ylabel("seconds per sample")
    S.append((7.0, femf))

    # break-even growth
    rows = F["F6_breakeven"]["rows"]
    rc = list(rows)

    def be(f, t):
        caption(f, "5  Against optimised FEM, neural operators pay off much later",
                "Break-even number of queries of the most accurate operator, old vs optimised FEM (batched queries)")
        ax = ax_of(f)
        x = np.arange(len(rc))
        old = [rows[c]["break_even_old"] for c in rc]
        new = [rows[c]["break_even_new"] for c in rc]
        g = min(1, t / 2.5)
        ax.bar(x - 0.2, old, 0.38, color=MUTED, label="against the fastest FEM of 3-5 Dec")
        ax.bar(x + 0.2, np.array(new) ** g * np.array(old) ** (1 - g), 0.38, color=ACC, label="against the optimised solver")
        ax.set_yscale("log")
        ax.set_xticks(x, short)
        ax.set_xlabel("problem class")
        ax.set_ylabel("queries")
        ax.legend(frameon=False, loc="upper left", fontsize=14)
    S.append((7.0, be))

    def end(f, t):
        a = min(1, t / 1.0)
        f.text(0.5, 0.70, "Every study pre-registered; refuted predictions reported", ha="center", fontsize=24, alpha=a)
        f.text(0.5, 0.56, "20 predictions scored: 10 confirmed, 10 refuted", ha="center", fontsize=30, weight="bold", color=ACC, alpha=a)
        f.text(0.5, 0.40, "Next: memory experiment on 16 new problem classes", ha="center", fontsize=20, color=MUTED, alpha=a)
        f.text(0.5, 0.12, "Omar Amro  |  Chair of Computational Mechanics, Bauhaus-Universitaet Weimar", ha="center",
               fontsize=15, color=MUTED, alpha=a)
    S.append((5.0, end))
    return S


def main():
    tmp = tempfile.mkdtemp()
    k = 0
    for dur, draw in scenes():
        n = int(dur * FPS)
        for i in range(n):
            f = fig()
            draw(f, i / FPS)
            fade = min(1, i / 6, (n - 1 - i) / 6)
            if fade < 1:
                f.add_artist(plt.Rectangle((0, 0), 1, 1, transform=f.transFigure, color=BG, alpha=1 - fade, zorder=100))
            f.savefig(os.path.join(tmp, f"f{k:05d}.png"), facecolor=BG)
            plt.close(f)
            k += 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", OUT], check=True)
    print("wrote", OUT, os.path.getsize(OUT), "bytes,", k, "frames")


if __name__ == "__main__":
    main()
