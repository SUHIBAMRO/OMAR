"""Illustration for the platform paper (not a scored result): DeepONet with the H1 loss on class G (stepped plate),
the round-Z configuration, 100 training samples, 400 epochs, CPU; predictions on the stored test samples are saved
for the field figures (reference, prediction, pointwise error)."""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/OMAR/Practical_Examples")
import numpy as np
from omar_pfem.verification_agent import no_zoo as Z
from omar_pfem.verification_agent import round_ng as NG
OUT = os.path.dirname(os.path.abspath(__file__))
cls = sys.argv[1] if len(sys.argv) > 1 else "G_nh_stepped_plate"
arch = sys.argv[2] if len(sys.argv) > 2 else "deeponet"
D = Z.ClassData(cls, extra_tests=False)
r = Z.train_eval(D, arch, NG.CFG[arch], np.arange(len(D.samples["train"])), "test", range(len(D.samples["test"])),
                 400, 0, "cpu", loss="l2h1", save_pred=os.path.join(OUT, f"{cls}_{arch}_pred.npz"))
json.dump({k: r[k] for k in ("mean_rel_L2", "mean_rel_H1", "train_seconds", "rows")}, open(os.path.join(OUT, f"{cls}_{arch}.json"), "w"), default=float)
print(cls, arch, r["mean_rel_L2"], r["mean_rel_H1"], r["train_seconds"])
