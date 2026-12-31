"""Figures of round LSD (LS phase 2, data at the verified level; 31 Dec 2026), from the stored results only
(ls_runs/data/<body>/<split>_<k>.json, surface_<split>_<k>.npz; ls_runs/spot/<body>/test_<k>.json, .npz); written to
figures/lsd/ as PNG and PDF.

    python -m omar_pfem.verification_agent.round_figures lsd

  lsd_overview       samples per body: ok, failed, skipped, not ok (a check failed), missing (not stored yet)
  lsd_samples        per body the first ok test sample (else training sample) with a stored surface; the row title
                     says which: boundary mesh, deformed shape (true scale) coloured by the element-mean von Mises
                     stress, and the error map: |u_n - u_2n| of the sample's spot check (T1, C2, C3) or |u_n - u_exact|
                     (C4), relative to the largest displacement (vector norm), on the level-n surface; "no ok sample
                     yet" where a body has none
  lsd_time_memory    wall time and peak memory of every ok sample against its unknowns; the pilot corner (star); open
                     markers: the kernel's peak counter could not be reset (job's cumulative peak)
  lsd_c4_exact       C4: relative L2 error against the exact solution of every ok sample, against the outer radius,
                     with the criterion 1e-4
  lsd_spot           d(n, 2n) of the spot checks with the criterion 1e-4 (a failing bar is hatched, black-edged and
                     labelled FAIL); failed, not started and not yet run spot checks are listed in the figure
  lsd_slowdown       CPU Krylov time per iteration and unknown of every ok sample, by host (the pilot's early CPU
                     slow-down, examined exploratively)
  lsd_params         parameter coverage: the first two parameters of every sample, by status
"""
import glob
import json
import os

import numpy as np

from omar_pfem.verification_agent.round_figures import _plt, _save

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "ls_runs", "data")
SPOT = os.path.join(HERE, "ls_runs", "spot")
RND = "lsd"
SHORT = {"T1_plate_hole_tension": "T1 plate with hole", "C2_cube_spherical_cavity": "C2 cube, spherical cavity",
         "C3_twisted_cuboid": "C3 twisted cuboid", "C4_hollow_sphere_pressure": "C4 hollow sphere"}
ORDER = list(SHORT)
COL = dict(zip(ORDER, ["#1f6fb4", "#d1492e", "#2a9d5c", "#8a5cc2"]))
STATUS = (("ok", "#2a9d5c"), ("failed", "#d1492e"), ("skipped", "#e39b1b"), ("not ok", "#8a5cc2"),
          ("missing", "#cccccc"))
MAX_PLOT_TRI = 150000
KIB_GB = 1.024        # round_ls._rss_gb divides ru_maxrss (KiB on Linux) by 1e6: its "GB" are 1.024e9 bytes; SI here


def _json(f):
    with open(f) as fh:
        return json.load(fh)


def _plan():
    from omar_pfem.verification_agent import round_lsd as L
    return L.plan()


def rows(body):
    return [_json(f) for f in sorted(glob.glob(os.path.join(RUN, body, "test_*.json")))
            + sorted(glob.glob(os.path.join(RUN, body, "train_*.json")))]


def spots(body):
    return [_json(f) for f in sorted(glob.glob(os.path.join(SPOT, body, "test_*.json")))]


def status(r):
    if r.get("failed"):
        return "failed"
    if r.get("skipped"):
        return "skipped"
    return "ok" if r.get("ok") else "not ok"


def bodies():
    return [b for b in ORDER if rows(b)]


def overview(B, P):
    plt = _plt()
    total = sum(n for _, n, _ in P["splits"])
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, b in enumerate(B):
        R = rows(b)
        cnt = {s: sum(status(r) == s for r in R) for s, _ in STATUS[:4]}
        cnt["missing"] = total - len(R)
        left = 0
        for s, c in STATUS:
            if cnt[s]:
                ax.barh(i, cnt[s], left=left, color=c, label=s if i == 0 or s not in ax.get_legend_handles_labels()[1] else None)
                ax.text(left + cnt[s] / 2, i, str(cnt[s]), ha="center", va="center", fontsize=7,
                        color="white" if s != "missing" else "k")
                left += cnt[s]
    ax.set_yticks(range(len(B)))
    ax.set_yticklabels([f"{SHORT[b]}\nlevel {P['levels'][b]}" for b in B], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, total)
    ax.set_xlabel(f"samples (of {total}: {', '.join(f'{n} {s}' for s, n, _ in P['splits'])})", fontsize=8)
    h, lab = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, lab):
        if ll and ll not in seen:
            seen[ll] = hh
    ax.legend(seen.values(), seen.keys(), fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.set_title("Round LSD: samples stored per body", fontsize=9, pad=22)
    _save(fig, RND, "lsd_overview")
    plt.close(fig)


def _surface_axes(fig, pos, xyz, tri, values=None, cmap="viridis", norm=None, edges=False, title=""):
    from omar_pfem.verification_agent.round_ls_figures import _surface_axes as S
    return S(fig, pos, xyz, tri, values=values, cmap=cmap, norm=norm, edges=edges, title=title)


def _err_map(b, r):
    """(xyz, tri, relative error at the surface vertices, label) of the row's sample, or None: C4 against the exact
    solution, the others from the sample's spot check (test samples 0, 1, 2 only)."""
    name = f"{r['split']}_{r['k']:03d}"
    if b == "C4_hollow_sphere_pressure":
        f = os.path.join(RUN, b, f"surface_{name}.npz")
        if not os.path.exists(f) or "mu" not in r:
            return None
        from omar_pfem.verification_agent import round_lsd as L
        s = np.load(f)
        p = r["params"]
        ue = L.c4_exact_at(p[0], p[2], r["mu"], r["lam"])(s["xyz"].astype(float))
        e = np.linalg.norm(s["u"] - ue, axis=1) / np.linalg.norm(ue, axis=1).max()
        return s["xyz"], s["tri"], e, "|u_n - u_exact| / max|u_exact|"
    f = os.path.join(SPOT, b, f"{name}.npz")
    if r["split"] != "test" or not os.path.exists(f):
        return None
    s = np.load(f)
    e = (np.linalg.norm(s["u_n"].astype(float) - s["u_2n"], axis=1)
         / np.linalg.norm(s["u_2n"].astype(float), axis=1).max())
    return s["xyz"], s["tri"], e, "|u_n - u_2n| / max|u_2n|"


def _first_ok(b):
    """The first ok test sample (else training sample) of a body whose surface file is stored, or None."""
    for split in ("test", "train"):
        for r in rows(b):
            if (r.get("split") == split and status(r) == "ok"
                    and os.path.exists(os.path.join(RUN, b, f"surface_{split}_{r['k']:03d}.npz"))):
                return r
    return None


def _note(fig, pos, text):
    ax = fig.add_subplot(*pos)
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=8, transform=ax.transAxes)


def samples(B, P):
    plt = _plt()
    import matplotlib.colors as mc
    H = 3.1 * len(B) + (0.8 if len(B) < 3 else 0.0)     # 1-2 bodies: room for the suptitle above the two-line titles
    fig = plt.figure(figsize=(10.5, H))
    fig.subplots_adjust(top=min(0.88, 1.0 - 1.0 / H))     # 3-4 bodies: matplotlib default 0.88 (layout unchanged)
    for i, b in enumerate(B):
        r = _first_ok(b)
        if r is None:
            _note(fig, (len(B), 3, 3 * i + 2), f"{SHORT[b]}: no ok sample yet (with a stored surface)")
            continue
        s = np.load(os.path.join(RUN, b, f"surface_{r['split']}_{r['k']:03d}.npz"))
        if len(s["tri"]) > MAX_PLOT_TRI:
            _note(fig, (len(B), 3, 3 * i + 2), f"{SHORT[b]}, {r['split']} sample {r['k']}: surface of "
                  f"{len(s['tri']):,} triangles (> {MAX_PLOT_TRI:,}) not drawn")
            continue
        first = "first ok test sample" if r["split"] == "test" else "no ok test sample: first ok training sample"
        _surface_axes(fig, (len(B), 3, 3 * i + 1), s["xyz"], s["tri"], edges=True,
                      title=f"{SHORT[b]}, {r['split']} sample {r['k']} ({first})\nlevel {r['level']}: "
                            f"{r['n_dof']:,} unknowns, {r['elements']:,} elements")
        vm = s["vm"]
        norm = mc.Normalize(vmin=0.0, vmax=float(np.percentile(vm, 99.5)))
        ax = _surface_axes(fig, (len(B), 3, 3 * i + 2), s["xyz"] + s["u"], s["tri"], values=vm, cmap="inferno",
                           norm=norm, title="deformed (true scale), von Mises stress")
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="inferno"), ax=ax, shrink=0.6, pad=0.0)
        cb.set_label("von Mises stress (units of E = 50)", fontsize=7)          # as round_ls_figures (E of no_zoo3d)
        cb.ax.tick_params(labelsize=6)
        em = _err_map(b, r)
        if em is None:
            _note(fig, (len(B), 3, 3 * i + 3), "no error map:\nno finished spot check of this sample")
        else:
            xyz, tri, e, lab = em
            ev = e[tri].mean(1)
            top = max(float(ev.max()), 1e-14)
            pos = ev[ev > 0]
            lo = max(float(np.percentile(pos, 5)) if len(pos) else top * 1e-4, top * 1e-4)   # 4 decades at most:
            en = mc.LogNorm(vmin=min(lo, top / 10), vmax=top)                    # Dirichlet faces (error 0) at the floor
            ax = _surface_axes(fig, (len(B), 3, 3 * i + 3), xyz, tri, values=np.clip(ev, en.vmin, None), cmap="viridis",
                               norm=en, title=lab)
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=en, cmap="viridis"), ax=ax, shrink=0.6, pad=0.0)
            cb.ax.tick_params(labelsize=6)
    fig.suptitle("Round LSD: one ok sample of every body: boundary mesh, deformed shape, error map", fontsize=10)
    _save(fig, RND, "lsd_samples")
    plt.close(fig)


def time_memory(B, P):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for b in B:
        ok = [r for r in rows(b) if status(r) == "ok"]
        if not ok:
            continue
        N = [r["n_dof"] for r in ok]
        axs[0].scatter(N, [r["wall_s"] for r in ok], s=10, color=COL[b], alpha=0.75, label=SHORT[b])
        for reset in (True, False):
            R = [r for r in ok if (r.get("peak_reset") is True) == reset]
            if R:
                nr = sum(r.get("peak_reset") is not True for r in R)
                axs[1].scatter([r["n_dof"] for r in R], [KIB_GB * (r.get("peak_sample_GB") or r["peak_rss_GB"])
                                                         for r in R], s=10 if reset else 18, alpha=0.75,
                               color=COL[b] if reset else "none", edgecolor=COL[b],
                               label=SHORT[b] if reset else f"{SHORT[b]}: {nr} not reset")
        pc = P["pilot"].get(b, {})
        if "n_dof" in pc and "wall_s" in pc:
            axs[0].scatter([pc["n_dof"]], [pc["wall_s"]], marker="*", s=90, color=COL[b], edgecolor="k", linewidth=0.5)
        if "n_dof" in pc and "peak_GB" in pc:
            axs[1].scatter([pc["n_dof"]], [KIB_GB * pc["peak_GB"]], marker="*", s=90, color=COL[b], edgecolor="k",
                           linewidth=0.5)
    for ax, yl in zip(axs, ("wall time per sample (s)", "peak memory of the sample (GB, SI)")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("unknowns", fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.grid(alpha=0.3, which="both")
        ax.tick_params(labelsize=7)
    axs[0].legend(fontsize=7)
    n_not = sum(r.get("peak_reset") is not True for b in B for r in rows(b) if status(r) == "ok")
    axs[1].set_title("the sample's own peak (kernel counter reset before each sample)"
                     + (f";\nNOT reset for {n_not} samples: open markers = the job's cumulative peak" if n_not else "")
                     + ";\nstar: the pilot's corner at the same level (peak of the whole pilot job,\ncoarser levels "
                       "and comparisons included)", fontsize=7)
    if n_not:
        axs[1].legend(fontsize=6)
    axs[0].set_title("wall time: setup, Newton (failed load-step attempts included),\nchecks, files; star: the pilot's "
                     "corner at the same level (setup + Newton\nof the successful attempt, + exact error for C4)",
                     fontsize=7)
    _save(fig, RND, "lsd_time_memory")
    plt.close(fig)


def c4_exact(B, P):
    b = "C4_hollow_sphere_pressure"
    if b not in B:
        return
    ok = [r for r in rows(b) if status(r) == "ok" and "exact_rel_L2" in r]
    if not ok:
        return
    plt = _plt()
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    hs = []                                                 # legend markers in grey: the colour is the pressure
    for split, m in (("test", "o"), ("train", ".")):
        R = [r for r in ok if r["split"] == split]
        if R:
            sc = ax.scatter([r["params"][0] for r in R], [r["exact_rel_L2"] for r in R], c=[r["params"][2] for r in R],
                            cmap="viridis", marker=m, s=28 if m == "o" else 40, label=f"{split} ({len(R)})")
            hs.append(Line2D([], [], ls="none", marker=m, color="0.4", ms=5 if m == "o" else 8,
                             label=f"{split} ({len(R)})"))
    ax.axhline(P["criterion"], color="k", ls="--", lw=0.8)
    ax.text(ax.get_xlim()[0], P["criterion"] * 1.08, " criterion 1e-4", fontsize=7, va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("outer radius Ra (inner radius 1)", fontsize=8)
    ax.set_ylabel("relative L2 error against the exact solution", fontsize=8)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("internal pressure p", fontsize=7)
    ax.legend(handles=hs, fontsize=7)
    ax.grid(alpha=0.3, which="both")
    ax.set_title(f"C4 hollow sphere at level {P['levels'][b]}: every ok sample against the exact solution",
                 fontsize=8)
    _save(fig, RND, "lsd_c4_exact")
    plt.close(fig)


def spot_fig(B, P):
    S, other = [], []                                       # bars; failed / not started / not run yet (text)
    for b, ks in P["spot_samples"].items():
        for k in ks:
            f = os.path.join(SPOT, b, f"test_{int(k):03d}.json")
            if os.path.exists(f):
                s = _json(f)
                if s.get("d_n_2n") is not None:
                    S.append((b, s))
                else:
                    other.append(f"{b[:2]} test {k}: FAILED ({str(s.get('failed'))[:90]})")
            elif os.path.exists(os.path.join(SPOT, b, f"stop_test_{int(k):03d}.json")):
                st = _json(os.path.join(SPOT, b, f"stop_test_{int(k):03d}.json"))
                other.append(f"{b[:2]} test {k}: NOT STARTED ({str(st.get('not_started'))[:90]})")
            else:
                other.append(f"{b[:2]} test {k}: not run yet")
    if not S and all(o.endswith("not run yet") for o in other):
        return
    plt = _plt()
    h_txt = 0.11 * (len(other) + 1) if other else 0.0          # inches of the text list below the axis
    fig, ax = plt.subplots(figsize=(6.4, 3.4 + h_txt))
    lab, x = [], 0
    for b, s in S:
        ok = bool(s["pass"])
        ax.bar(x, s["d_n_2n"], color=COL[b], edgecolor="k", linewidth=0.6 if ok else 1.6, hatch=None if ok else "///")
        if not ok:
            ax.text(x, s["d_n_2n"] * 1.15, "FAIL", ha="center", va="bottom", fontsize=7, fontweight="bold")
        lab.append(f"{b[:2]} test {s['k']}\n{s['level']} vs {s['fine_level']}")
        x += 1
    ax.axhline(P["criterion"], color="k", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(lab)))
    ax.set_xticklabels(lab, fontsize=7)
    if not S:
        ax.set_xlim(-0.5, 0.5)
    ax.set_ylabel("d(n, 2n), relative L2", fontsize=8)
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.set_title("Spot checks: level n against level 2n (dashed: criterion 1e-4; hatched, FAIL: above it)", fontsize=8)
    if other:
        fig.text(0.02, 0.06 / (3.4 + h_txt), "without a value:\n" + "\n".join(other), fontsize=6.5, va="bottom",
                 ha="left")
        fig.subplots_adjust(bottom=(0.62 + h_txt) / (3.4 + h_txt))
    _save(fig, RND, "lsd_spot")
    plt.close(fig)


def slowdown(B, P):
    plt = _plt()
    ok = [r for b in B for r in rows(b) if status(r) == "ok"]
    if not ok:
        return
    hosts = sorted({r["host"].split(".")[0] for r in ok})
    fig, ax = plt.subplots(figsize=(max(5.5, 0.55 * len(hosts) + 2), 3.4))
    rng = np.random.default_rng(0)
    for b in B:
        R = [r for r in rows(b) if status(r) == "ok"]
        if R:
            xi = [hosts.index(r["host"].split(".")[0]) + rng.uniform(-0.25, 0.25) for r in R]
            ax.scatter(xi, [r["krylov_rate_us"] for r in R], s=10, color=COL[b], alpha=0.75, label=SHORT[b])
    ax.set_xticks(range(len(hosts)))
    ax.set_xticklabels(hosts, fontsize=7, rotation=45, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Krylov time per iteration and unknown (us)", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    ax.set_title("CPU solve rate by host (exploratory: the pilot's early slow-down)", fontsize=8)
    _save(fig, RND, "lsd_slowdown")
    plt.close(fig)


def params_fig(B, P):
    plt = _plt()
    fig, axs = plt.subplots(1, len(B), figsize=(3.0 * len(B), 2.9), squeeze=False)
    cols = dict(STATUS)
    for ax, b in zip(axs[0], B):
        R = rows(b)
        nm = next((r["names"] for r in R if r.get("names")), ["p0", "p1"])
        for s, c in STATUS[:4]:
            X = [r for r in R if status(r) == s]
            if X:
                ax.scatter([r["params"][0] for r in X], [r["params"][1] for r in X], s=12, color=cols[s],
                           marker="o" if s == "ok" else "x", label=f"{s} ({len(X)})")
        ax.set_xlabel(nm[0], fontsize=8)
        ax.set_ylabel(nm[1], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(SHORT[b], fontsize=8)
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)  # outside: hides no point
    fig.suptitle("Parameter coverage of the stored samples (first two parameters)", fontsize=9, y=1.0)
    fig.subplots_adjust(wspace=0.42, top=0.84)
    _save(fig, RND, "lsd_params")
    plt.close(fig)


def main():
    B = bodies()
    if not B:
        print("round LSD figures: no results in", RUN)
        return
    P = _plan()
    overview(B, P)
    samples(B, P)
    time_memory(B, P)
    c4_exact(B, P)
    spot_fig(B, P)
    slowdown(B, P)
    params_fig(B, P)


if __name__ == "__main__":
    main()
