"""Small CPU training of DeepONet on class G with the L2 and the L2+H1 loss, for the movie's illustration only
(not a result of the study: 100 samples, 80 epochs)."""
import os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Practical_Examples"))
from omar_pfem.verification_agent import no_zoo as Z
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
D = Z.ClassData("G_nh_stepped_plate", extra_tests=False)
cfg = {"lr": 3e-3, "wd": 0.0, "batch": 4, "width": 64, "depth": 6}
for loss in ("l2", "l2h1"):
    r = Z.train_eval(D, "deeponet", cfg, np.arange(len(D.samples["train"])), "test", range(4), 80, 0, "cpu", loss=loss,
                     log=lambda *a: None, save_pred=os.path.join(OUT, f"G_deeponet_{loss}_pred.npz"))
    print(loss, r["mean_rel_L2"], r["mean_rel_H1"], round(r["train_seconds"]))
