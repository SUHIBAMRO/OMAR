"""Redraws the torch-fem phase-breakdown figure of Section 6.4 from torchfem_timing_breakdown.json (no new run):
same data as before, neutral title, memory in GB = 1e9 bytes (the json stores MB = 1e6 bytes)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "torchfem_timing_breakdown.json")))["rows"]
cg = {r["N"]: r for r in rows if r["method"] == "cg"}
lu = {r["N"]: r for r in rows if r["method"] == "direct"}
N = sorted(cg)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
x = range(len(N))
a = [cg[n]["assembly_time_s"] for n in N]; s = [cg[n]["solve_time_s"] + cg[n]["other_time_s"] for n in N]
ax[0].bar(x, a, 0.55, label="Assembly", color="#1f6f8b"); ax[0].bar(x, s, 0.55, bottom=a, label="Solve (CG) and other", color="#e07b39")
for i, n in enumerate(N):
    ax[0].text(i, cg[n]["total_time_s"] + 2, f"{cg[n]['total_time_s']:.2f} s", ha="center", fontsize=7)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels([f"N={n}" for n in N]); ax[0].set_ylabel("Time (s)")
ax[0].set_title("Assembly vs. solve time (CG)", fontsize=10); ax[0].legend(fontsize=7.5, frameon=False)
Nd = sorted(lu); xd = range(len(Nd)); w = 0.35
ax[1].bar([i - w / 2 for i in xd], [cg[n]["total_time_s"] for n in Nd], w, label="CG (Jacobi)", color="#1f6f8b")
ax[1].bar([i + w / 2 for i in xd], [lu[n]["total_time_s"] for n in Nd], w, label="Direct (LU)", color="#e07b39")
for i, n in enumerate(Nd):
    ax[1].text(i - w / 2, cg[n]["total_time_s"] + 10, f"{cg[n]['total_time_s']:.2f} s", ha="center", fontsize=7)
    ax[1].text(i + w / 2, lu[n]["total_time_s"] + 10, f"{lu[n]['total_time_s']:.2f} s", ha="center", fontsize=7)
ax[1].set_xticks(list(xd)); ax[1].set_xticklabels([f"N={n}" for n in Nd]); ax[1].set_ylabel("Total time (s)")
ax[1].set_title("CG vs. direct solve (up to N=701)", fontsize=10); ax[1].legend(fontsize=7.5, frameon=False)
m = [cg[n]["peak_mem_mb"] / 1000 for n in N]
ax[2].bar(x, m, 0.55, color="#e07b39")
for i, v in enumerate(m):
    ax[2].text(i, v + 1, f"{v:.2f}", ha="center", fontsize=7)
ax[2].set_xticks(list(x)); ax[2].set_xticklabels([f"N={n}" for n in N]); ax[2].set_ylabel("Peak GPU memory (GB)")
ax[2].set_title("Peak GPU memory (CG)", fontsize=10); ax[2].set_ylim(0, 80)
for q in ax:
    q.spines["top"].set_visible(False); q.spines["right"].set_visible(False)
fig.suptitle("torch-fem timing breakdown by phase (B1, Neo-Hookean, A100 80 GB)", fontsize=10)
fig.tight_layout()
out = os.path.join(HERE, "..", "..", "paper", "figures", "fig_torchfem_breakdown.png")
fig.savefig(out, dpi=200); print("written", os.path.abspath(out))
print("assembly share", [round(cg[n]["assembly_time_s"] / cg[n]["total_time_s"] * 100, 1) for n in N], "mem GB", [round(v, 2) for v in m])
