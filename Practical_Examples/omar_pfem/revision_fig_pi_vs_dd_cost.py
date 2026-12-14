"""Redraws the physics-informed vs data-driven figure of Section 6.8 (B1 x Neo-Hookean). Left: validation errors
of Table 26 (unchanged). Right: total cost before the first inference, with the 800 data-driven labels costed with
the fastest finite-element solver of this study at N=21 (efficient CPU, 16 solves in parallel, 18.0 ms per sample,
job 3676762) instead of the slow CPU reference solver of the original figure. No new run."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
opt = ["Adam", "AdamW+OneCycleLR"]
err_pi, err_dd = [9.59, 12.47], [13.07, 8.26]
train_pi, train_dd = [2873.8, 3108.9], [1458.3, 1463.0]
labels = 800 * 0.0180
tot_dd = [t + labels for t in train_dd]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
x = range(2); w = 0.35
ax[0].bar([i - w / 2 for i in x], err_pi, w, label="Physics-informed", color="#1f6f8b")
ax[0].bar([i + w / 2 for i in x], err_dd, w, label="Data-driven", color="#e07b39")
for i in x:
    ax[0].text(i - w / 2, err_pi[i] + 0.3, f"{err_pi[i]:.2f}%", ha="center", fontsize=8)
    ax[0].text(i + w / 2, err_dd[i] + 0.3, f"{err_dd[i]:.2f}%", ha="center", fontsize=8)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(opt); ax[0].set_ylabel("Held-out relative $L^2$ error (%)")
ax[0].set_title("Validation error (B1 × NH)", fontsize=10); ax[0].set_ylim(0, 16); ax[0].legend(fontsize=8, frameon=False)
ax[1].bar([i - w / 2 for i in x], train_pi, w, label="Physics-informed (training)", color="#1f6f8b")
ax[1].bar([i + w / 2 for i in x], train_dd, w, label="Data-driven training", color="#e07b39")
ax[1].bar([i + w / 2 for i in x], [labels] * 2, w, bottom=train_dd, label="Data-driven labels (800 FEM solves)", color="#f2b58c")
for i in x:
    ax[1].text(i - w / 2, train_pi[i] + 40, f"{train_pi[i]:,.1f} s", ha="center", fontsize=8)
    ax[1].text(i + w / 2, tot_dd[i] + 40, f"{tot_dd[i]:,.1f} s", ha="center", fontsize=8)
ax[1].set_xticks(list(x)); ax[1].set_xticklabels(opt); ax[1].set_ylabel("Total cost before first inference (s)")
ax[1].set_title("Total cost before first inference", fontsize=10); ax[1].set_ylim(0, 4600); ax[1].legend(fontsize=7.5, frameon=False, loc="upper left")
for a in ax:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout()
out = os.path.join(HERE, "..", "..", "paper", "figures", "fig_pi_vs_dd_cost.png")
fig.savefig(out, dpi=200); print("written", os.path.abspath(out), [round(t, 1) for t in tot_dd])
