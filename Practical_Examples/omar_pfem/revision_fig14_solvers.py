"""Figure 14 of the revised manuscript (Professor Rabczuk, 14 Dec 2026, point 1): the three GPU-native solvers of
Section 6.4 on B1 x Neo-Hookean at N = 401-1401, all at matched precision (FP64, tolerance 1e-8), on an A100 80 GB.

Sources (no new run):
  * torch-fem, matched precision: torchfem_convergence_vs_fine_reference_full.json (wall-clock, peak memory in 1e6 B)
  * matrix-free solver, multigrid-preconditioned CG: same file, 'ours_wall_clock_s' (the non-resumed mgv solves)
  * assembled direct cuDSS solver with analysis reuse and symmetric storage: Table 16 of the manuscript
    (assembled-direct, '+Reuse+symmetric' column and peak memory column, MB = 1e6 B)
The previous version of this figure plotted an older torch-fem run that was not at matched precision.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "torchfem_convergence_vs_fine_reference_full.json")))
rows = {r["N"]: r for r in d["rows"]}
N = [401, 701, 1001, 1401]
tf_t = [rows[n]["torchfem_wall_clock_s"] for n in N]
tf_m = [rows[n]["torchfem_peak_mem_mb"] / 1000 for n in N]
mf_t = [rows[n]["ours_wall_clock_s"] for n in N]
cu_t = [2.32, 5.35, 11.61, 23.68]
cu_m = [1511.7 / 1000, 4303.1 / 1000, 8753.8 / 1000, 17140.7 / 1000]
dof = [rows[n].get("n_dof", 2 * n * n) for n in N]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = range(len(N)); w = 0.27
cols = {"cu": "#1f6f8b", "tf": "#e07b39", "mf": "#9aa5b1"}
for k, (vals, lab, c, off) in enumerate([(cu_t, "Assembled direct (cuDSS, ours)", cols["cu"], -w),
                                         (tf_t, "torch-fem", cols["tf"], 0.0),
                                         (mf_t, "Matrix-free, multigrid CG (ours)", cols["mf"], w)]):
    b = ax[0].bar([i + off for i in x], vals, w, label=lab, color=c)
    for i, v in enumerate(vals):
        ax[0].text(i + off, v * 1.15, f"{v:,.0f}" if v >= 1000 else f"{v:.2f}", ha="center", va="bottom", fontsize=7)
ax[0].set_yscale("log"); ax[0].set_ylim(1, 2e5)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels([f"N={n}" for n in N])
ax[0].set_ylabel("Wall-clock time (s)"); ax[0].set_title("Solve time (log scale)")
ax[0].legend(fontsize=7.5, loc="upper left", frameon=False)
for k, (vals, lab, c, off) in enumerate([(cu_m, "Assembled direct (cuDSS, ours)", cols["cu"], -w / 2),
                                         (tf_m, "torch-fem", cols["tf"], w / 2)]):
    ax[1].bar([i + off for i in x], vals, w, label=lab, color=c)
    for i, v in enumerate(vals):
        ax[1].text(i + off, v + 1, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
ax[1].set_xticks(list(x)); ax[1].set_xticklabels([f"N={n}" for n in N])
ax[1].set_ylabel("Peak GPU memory (GB)"); ax[1].set_title("Peak GPU memory"); ax[1].set_ylim(0, 85)
ax[1].legend(fontsize=7.5, loc="upper left", frameon=False)
for a in ax:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.suptitle("GPU-native solvers vs. torch-fem at matched precision (B1, Neo-Hookean, A100 80 GB)", fontsize=10)
fig.tight_layout()
out = os.path.join(HERE, "..", "..", "paper", "figures", "fig14_gpu_solvers_matched.png")
fig.savefig(out, dpi=200)
json.dump({"N": N, "dof": dof, "torchfem_s": tf_t, "torchfem_mem_GB": tf_m, "matrixfree_mgv_s": mf_t,
           "cudss_reuse_sym_s": cu_t, "cudss_mem_GB": cu_m},
          open(os.path.join(HERE, "revision_results", "fig14_gpu_solvers_matched.json"), "w"), indent=1)
print("written", os.path.abspath(out))
for n, a, b, c, m1, m2 in zip(N, cu_t, tf_t, mf_t, cu_m, tf_m):
    print(n, a, b, round(c, 1), round(m1, 2), round(m2, 2), "tf/cu", round(b / a, 2), "mf/tf", round(c / b, 1), "mem tf/cu", round(m2 / m1, 2))
