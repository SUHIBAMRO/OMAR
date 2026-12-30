"""Figures of round LS, pilot (30 Dec 2026), from the stored results only (ls_runs/pilot/<body>/level_<n>.json,
surface_<n>.npz, display.npz, nvidia_smi_<i>.csv); written to figures/ls/ as PNG and PDF.

    python -m omar_pfem.verification_agent.round_figures ls

  ls_geometry_mesh       boundary mesh of every body at level 8 (the display level), graded edges visible
  ls_deformed_vm         deformed boundary (true scale) coloured by the element-mean von Mises stress, at the finest
                         stored level with at most 150,000 boundary triangles
  ls_error_overview      |u_8 - u_finest| / max|u_finest| on the display surface, every body
  ls_error_<body>        the same for every level coarser than the finest, one panel per level
  ls_convergence         d(n/2, n) and d(previous, n) against unknowns, with the criterion 1e-4
  ls_time                CPU (Newton-AMG) and GPU (cuDSS) solve time against unknowns, fitted exponent
  ls_time_per_newton     the same per Newton iteration (load-step counts differ between CPU and GPU)
  ls_memory              peak host memory (CPU) and peak GPU memory against unknowns
  ls_speedup             CPU / GPU time against unknowns
  ls_cg                  largest CG iteration count of a Newton step against unknowns
  ls_gpu_<i>             GPU utilisation and memory over the job, GPU solve windows shaded
"""
import datetime
import glob
import json
import os

import numpy as np

from omar_pfem.verification_agent.round_figures import _plt, _save

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "ls_runs", "pilot")
RND = "ls"
SHORT = {"T1_plate_hole_tension": "T1 plate with hole", "C2_cube_spherical_cavity": "C2 cube, spherical cavity",
         "C3_twisted_cuboid": "C3 twisted cuboid", "C4_hollow_sphere_pressure": "C4 hollow sphere",
         "C5_grooved_shaft": "C5 grooved shaft", "C6_L_bracket_bolt": "C6 L-bracket"}
ORDER = list(SHORT)
COL = dict(zip(ORDER, ["#1f6fb4", "#d1492e", "#2a9d5c", "#8a5cc2", "#e39b1b", "#555555"]))
MAX_PLOT_TRI = 150000


def rows(body):
    from omar_pfem.verification_agent.round_ls import refined_levels          # amendment 2: no copies of a coarser mesh
    R = [json.load(open(f)) for f in glob.glob(os.path.join(RUN, body, "level_*.json"))]
    return refined_levels(sorted([r for r in R if not r.get("cpu", {}).get("failed")], key=lambda r: r["level"]), [])


def bodies():
    return [b for b in ORDER if os.path.isdir(os.path.join(RUN, b)) and rows(b)]


def _surface_axes(fig, pos, xyz, tri, color=None, values=None, cmap="viridis", norm=None, edges=False, title=""):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax = fig.add_subplot(*pos, projection="3d")
    P = xyz[tri]
    pc = Poly3DCollection(P, linewidths=0.08 if edges else 0.0, edgecolors="k" if edges else "none")
    if values is not None:
        import matplotlib
        pc.set_facecolor(matplotlib.colormaps[cmap](norm(values)))
    else:
        pc.set_facecolor(color or "#c9d6e3")
    ax.add_collection3d(pc)
    lo, hi = xyz.min(0), xyz.max(0)
    c, r = 0.5 * (lo + hi), 0.5 * (hi - lo).max()
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    ax.set_title(title, fontsize=8)
    return ax


def geometry_mesh(B):
    plt = _plt()
    fig = plt.figure(figsize=(10, 6.6))
    for k, b in enumerate(B):
        f = os.path.join(RUN, b, "surface_8.npz")
        if not os.path.exists(f):
            continue
        s = np.load(f)
        r = [x for x in rows(b) if x["level"] == 8][0]
        _surface_axes(fig, (2, 3, k + 1), s["xyz"], s["tri"], edges=True,
                      title=f"{SHORT[b]}\nlevel 8: {r['n_dof']:,} unknowns, {r['elements']:,} elements"
                            + (", graded" if r.get("grading") else ""))
    fig.suptitle("Round LS pilot: boundary meshes at level 8 (P2 tetrahedra)", fontsize=10)
    _save(fig, RND, "ls_geometry_mesh")
    plt.close(fig)


def deformed_vm(B):
    plt = _plt()
    import matplotlib.colors as mc
    fig = plt.figure(figsize=(10.5, 6.8))
    for k, b in enumerate(B):
        cand = []
        for r in rows(b):
            f = os.path.join(RUN, b, f"surface_{r['level']}.npz")
            if os.path.exists(f) and r.get("surface_triangles", 0) <= MAX_PLOT_TRI:
                cand.append((r, f))
        if not cand:
            continue
        r, f = cand[-1]
        s = np.load(f)
        vm = s["vm"]
        norm = mc.Normalize(vmin=0.0, vmax=float(np.percentile(vm, 99.5)))
        ax = _surface_axes(fig, (2, 3, k + 1), s["xyz"] + s["u"], s["tri"], values=vm, cmap="inferno", norm=norm,
                           title=f"{SHORT[b]}, level {r['level']} ({r['n_dof']:,} unknowns)")
        sm = plt.cm.ScalarMappable(norm=norm, cmap="inferno")
        cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.0)
        cb.set_label("von Mises stress", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    fig.suptitle("Deformed shape (true scale), element-mean von Mises Cauchy stress (units of E = 50); colour range to "
                 "the 99.5th percentile", fontsize=9)
    _save(fig, RND, "ls_deformed_vm")
    plt.close(fig)


def _err(b):
    f = os.path.join(RUN, b, "display.npz")
    if not os.path.exists(f):
        return None
    z = dict(np.load(f))
    lv = sorted(int(k[2:]) for k in z if k.startswith("u_"))
    if len(lv) < 2:
        return None
    uf = z[f"u_{lv[-1]}"].astype(float)
    umax = float(np.linalg.norm(uf, axis=1).max())
    E = {m: np.linalg.norm(z[f"u_{m}"] - uf, axis=1) / umax for m in lv[:-1]}
    return z["xyz"], z["tri"], E, lv[-1]


def error_maps(B):
    plt = _plt()
    import matplotlib.colors as mc
    norm = mc.LogNorm(vmin=1e-6, vmax=1e-1)
    fig = plt.figure(figsize=(10.5, 6.8))
    for k, b in enumerate(B):
        e = _err(b)
        if e is None or 8 not in e[2]:
            continue
        xyz, tri, E, nf = e
        ax = _surface_axes(fig, (2, 3, k + 1), xyz, tri, values=np.maximum(E[8][tri].mean(1), 1e-12), cmap="magma",
                           norm=norm, title=f"{SHORT[b]}: level 8 against level {nf}")
    sm = plt.cm.ScalarMappable(norm=norm, cmap="magma")
    cax = fig.add_axes([0.92, 0.25, 0.012, 0.5])
    fig.colorbar(sm, cax=cax).set_label("|u_8 - u_finest| / max |u_finest|")
    fig.suptitle("Error of level 8 against the finest level of the pilot, on the level-8 boundary", fontsize=10)
    _save(fig, RND, "ls_error_overview")
    plt.close(fig)
    for b in B:
        e = _err(b)
        if e is None:
            continue
        xyz, tri, E, nf = e
        lv = sorted(E)
        nc = min(len(lv), 4)
        nr = int(np.ceil(len(lv) / nc))
        fig = plt.figure(figsize=(2.7 * nc + 0.8, 2.7 * nr + 0.4))
        for i, m in enumerate(lv):
            _surface_axes(fig, (nr, nc, i + 1), xyz, tri, values=np.maximum(E[m][tri].mean(1), 1e-12), cmap="magma",
                          norm=norm, title=f"level {m}: max {E[m].max():.1e}")
        sm = plt.cm.ScalarMappable(norm=norm, cmap="magma")
        cax = fig.add_axes([0.93, 0.2, 0.015, 0.6])
        fig.colorbar(sm, cax=cax).set_label("|u_m - u_finest| / max |u_finest|")
        fig.suptitle(f"{SHORT[b]}: error of every level against level {nf}", fontsize=10)
        _save(fig, RND, f"ls_error_{b}")
        plt.close(fig)


def _logx(ax):
    """Log x axis with the same tick rule as _loglog."""
    from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=False))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _loglog(ax):
    """Log-log axes; majors at 1, 2 and 5 times powers of ten, minor ticks unlabelled (a short x range had crowded
    minor labels in the dry run)."""
    from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter
    ax.set_xscale("log"); ax.set_yscale("log")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        a.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=False))
        a.set_minor_formatter(NullFormatter())


def convergence(B):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for b in B:
        R = rows(b)
        x = [r["n_dof"] for r in R if "criterion_n2_n" in r]
        y = [r["criterion_n2_n"]["value"] for r in R if "criterion_n2_n" in r]
        if x:
            axs[0].plot(x, y, "o-", color=COL[b], label=SHORT[b], ms=4)
        x2, y2 = [], []
        for i, r in enumerate(R[1:]):
            p = str(R[i]["level"])
            if p in r.get("diff", {}):
                x2.append(r["n_dof"]); y2.append(r["diff"][p]["rel_L2"])
        if x2:
            axs[1].plot(x2, y2, "o-", color=COL[b], label=SHORT[b], ms=4)
    c4 = {r["level"]: r for r in rows("C4_hollow_sphere_pressure")} if "C4_hollow_sphere_pressure" in B else {}
    ex = [(r["n_dof"], r["exact_rel_L2"]) for n, r in sorted(c4.items()) if r.get("exact_rel_L2")]
    est = [(c4[n // 2]["n_dof"], r["criterion_n2_n"]["value"]) for n, r in sorted(c4.items())
           if "criterion_n2_n" in r and n // 2 in c4]
    if ex:
        axs[2].plot(*zip(*ex), "o-", color=COL["C4_hollow_sphere_pressure"], ms=4, label="exact error e(n)")
    if est:
        axs[2].plot(*zip(*est), "s--", color="k", ms=4, mfc="white", label="estimate d(n, 2n)")
    for ax, t in zip(axs, ("d(n/2, n): the platform's reference criterion", "d(previous level, n)",
                           "C4: the estimate d(n, 2n) and the exact error of level n")):
        _loglog(ax)
        ax.axhline(1e-4, color="k", ls="--", lw=0.8)
        lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, 5e-5), hi)                    # the criterion line is always shown
        ax.text(0.98, 1.15e-4, "criterion 1e-4", fontsize=7, ha="right", va="bottom", transform=ax.get_yaxis_transform())
        ax.set_xlabel("unknowns of level n" if ax is axs[2] else "unknowns of the finer level n")
        ax.set_ylabel("relative L2 error" if ax is axs[2] else "relative L2 difference"); ax.set_title(t, fontsize=9)
    h, l = axs[0].get_legend_handles_labels()                                  # body legend below the panels: never on a curve
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=max(len(l), 1), fontsize=8, frameon=False)
    axs[2].legend(fontsize=7, loc="upper right")
    _save(fig, RND, "ls_convergence")
    plt.close(fig)


def _fit(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    k = xs >= 1e5
    if k.sum() < 2 or len(set(xs[k])) < 2:
        return None
    return float(np.polyfit(np.log(xs[k]), np.log(ys[k]), 1)[0])


def time_memory(B):
    plt = _plt()
    allx, ally = [], []
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.4))
    for b in B:
        R = rows(b)
        x = [r["n_dof"] for r in R]
        tc = [r["cpu"]["newton_s"] for r in R]
        nc = [sum(r["cpu"]["newton_iters"]) for r in R]
        allx += x; ally += tc
        ax.plot(x, tc, "o-", color=COL[b], ms=4, label=f"{SHORT[b]} CPU")
        ax2.plot(x, np.array(tc) / np.maximum(nc, 1), "o-", color=COL[b], ms=4, label=f"{SHORT[b]} CPU")
        g = [(r["n_dof"], r["gpu"]["newton_s"], sum(max(i, 0) for i in r["gpu"].get("newton_iters", [])))
             for r in R if r.get("gpu", {}).get("newton_s") is not None and r["gpu"].get("agree")]
        if g:
            ax.plot([a for a, _, _ in g], [s for _, s, _ in g], "s--", color=COL[b], ms=4, mfc="white", label=f"{SHORT[b]} GPU")
            gi = [(a, s / i) for a, s, i in g if i > 0]
            if gi:
                ax2.plot([a for a, _ in gi], [s for _, s in gi], "s--", color=COL[b], ms=4, mfc="white", label=f"{SHORT[b]} GPU")
    a = _fit(allx, ally)
    for A, t in ((ax, "solve time (Newton, all load steps)"), (ax2, "time per Newton iteration")):
        _loglog(A)
        A.set_xlabel("unknowns"); A.set_ylabel("seconds"); A.set_title(t, fontsize=9)
    if a is not None:
        ax.text(0.97, 0.03, f"CPU: t ~ N^{a:.2f} (fit over levels >= 100,000 unknowns)", transform=ax.transAxes, fontsize=8,
                ha="right", va="bottom")
    for A in (ax, ax2):                                                         # legend below the axes: never on a curve
        A.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    _save(fig, RND, "ls_time")
    _save(fig2, RND, "ls_time_per_newton")
    plt.close(fig); plt.close(fig2)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for b in B:
        R = rows(b)
        axs[0].plot([r["n_dof"] for r in R], [r["peak_rss_GB"] for r in R], "o-", color=COL[b], ms=4, label=SHORT[b])
        g = [(r["n_dof"], r["gpu"]["peak_reserved_GB"]) for r in R if r.get("gpu", {}).get("peak_reserved_GB") is not None]
        if g:
            axs[1].plot(*zip(*g), "s--", color=COL[b], ms=4, mfc="white", label=SHORT[b])
    for A, t in zip(axs, ("peak host memory of the job (CPU solve)", "peak GPU memory reserved (cuDSS solve)")):
        _loglog(A); A.set_xlabel("unknowns"); A.set_ylabel("GB"); A.set_title(t, fontsize=9)
    axs[0].legend(fontsize=7)
    _save(fig, RND, "ls_memory")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for b in B:
        R = rows(b)
        sp = [(r["n_dof"], r["cpu"]["newton_s"] / r["gpu"]["newton_s"]) for r in R
              if r.get("gpu", {}).get("newton_s") and r["gpu"].get("agree")]
        if sp:
            axs[0].plot(*zip(*sp), "o-", color=COL[b], ms=4, label=SHORT[b])
        axs[1].plot([r["n_dof"] for r in R], [max(r["cpu"]["krylov_iters"]) for r in R], "o-", color=COL[b], ms=4, label=SHORT[b])
    _logx(axs[0]); axs[0].axhline(1, color="k", lw=0.8)
    axs[0].set_xlabel("unknowns"); axs[0].set_ylabel("CPU time / GPU time"); axs[0].set_title("GPU speed-up (whole solve)", fontsize=9)
    _logx(axs[1]); axs[1].set_xlabel("unknowns"); axs[1].set_ylabel("CG iterations")
    axs[1].set_title("largest CG iteration count of a Newton step (AMG)", fontsize=9)
    axs[1].legend(fontsize=7, loc="best")
    _save(fig, RND, "ls_speedup_cg")
    plt.close(fig)


def gpu_logs(B):
    plt = _plt()
    for f in sorted(glob.glob(os.path.join(RUN, "nvidia_smi_*.csv"))):
        i = int(os.path.basename(f).split("_")[-1].split(".")[0])
        body = ORDER[i - 1]
        cvd, recs = None, []
        for line in open(f):
            if line.startswith("# CUDA_VISIBLE_DEVICES="):
                v = line.split("=", 1)[1].split()                # "<devices> host=<h> job=<id>" (ls_job.sh)
                cvd = v[0].split(",")[0] if v and "=" not in v[0] else None
                continue
            p = [x.strip() for x in line.split(",")]
            if len(p) < 4 or not p[1].replace(".", "").isdigit():
                continue
            ts = datetime.datetime.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S")
            recs.append((ts, float(p[1]), float(p[2]) / 1024))
        if not recs:
            continue
        # one line per GPU of the node per instant: the slot of the job's GPU (CUDA_VISIBLE_DEVICES), else slot 0
        t0 = recs[0][0]
        inst = {}
        for ts, u, m in recs:
            inst.setdefault(ts, []).append((u, m))
        k = max(len(v) for v in inst.values())
        slot = int(cvd) if (cvd is not None and cvd.isdigit() and int(cvd) < k) else 0
        T = sorted(t for t, v in inst.items() if len(v) == k)
        x = [(t - t0).total_seconds() / 3600 for t in T]
        fig, axs = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
        axs[0].plot(x, [inst[t][slot][0] for t in T], lw=0.8, color="#1f6fb4")
        axs[1].plot(x, [inst[t][slot][1] for t in T], lw=0.8, color="#d1492e")
        for r in rows(body):
            g = r.get("gpu", {})
            if "t_start_local" in g and "t_end_local" in g:
                a = (datetime.datetime.strptime(g["t_start_local"], "%Y/%m/%d %H:%M:%S") - t0).total_seconds() / 3600
                e = (datetime.datetime.strptime(g["t_end_local"], "%Y/%m/%d %H:%M:%S") - t0).total_seconds() / 3600
                for ax in axs:
                    ax.axvspan(a, e, color="#e39b1b", alpha=0.25, lw=0)
                axs[0].text(a, 102, str(r["level"]), fontsize=6)
        axs[0].set_ylabel("GPU utilisation (%)"); axs[0].set_ylim(0, 110)
        axs[1].set_ylabel("GPU memory used (GiB)"); axs[1].set_xlabel("hours since job start")
        fig.suptitle(f"{SHORT[body]}: GPU of the job (slot {slot} of {k}); shaded: cuDSS solves, labelled by level", fontsize=9)
        _save(fig, RND, f"ls_gpu_{i}")
        plt.close(fig)


def main():
    B = bodies()
    if not B:
        print("round LS figures: no results in", RUN)
        return
    geometry_mesh(B)
    deformed_vm(B)
    error_maps(B)
    convergence(B)
    time_memory(B)
    gpu_logs(B)
