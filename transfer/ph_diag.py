"""Read-only diagnostic for round PH ('rebuilt mesh differs from the stored sample' on B and D).
Run on the cluster from ~/OMAR_z/Practical_Examples:   ~/miniconda3/envs/omar/bin/python ~/ph_diag.py
Prints md5 of the code and data the mesh depends on, library versions, and for the first training samples of
B, D (failed) and F (passed): node counts, max coordinate difference, and whether the nodes agree as a set."""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
V = "omar_pfem/verification_agent"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()[:10] if os.path.exists(p) else "missing"


for f in ("geometry2d.py", "gpu_fem_assessment.py", "dataset_platform.py", "pipeline2d.py", "no_zoo.py", "round_phys.py",
          "no_runs/B_nh_cook/pilot.json", "no_runs/B_nh_cook/train.npz", "no_runs/D_nh_two_holes/pilot.json",
          "no_runs/D_nh_two_holes/train.npz", "no_runs/F_nh_notched_bar/train.npz"):
    print("md5", f, md5(os.path.join(V, f)))
import scipy
import skfem
print("versions numpy", np.__version__, "scipy", scipy.__version__, "skfem", skfem.__version__)
from omar_pfem.verification_agent import dataset_platform as P
from omar_pfem.verification_agent import geometry2d as G2
from omar_pfem.verification_agent import gpu_fem_assessment as GA

for cls in ("B_nh_cook", "D_nh_two_holes", "F_nh_notched_bar"):
    ref = json.load(open(os.path.join(V, "no_runs", cls, "pilot.json")))["reference"]
    z = np.load(os.path.join(V, "no_runs", cls, "train.npz"))
    print(cls, "reference", ref, "train samples", len(z["params"]))
    for i in range(3):
        x = z[f"nodes_{i}"]
        prob = G2.make(P.CLASSES[cls]["description"](list(z["params"][i])))
        straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
        L = GA.level(prob, ref["level"], P.grading_plan(prob) if ref["mesh"] == "graded" else None,
                     straight=straight and ref["mesh"] == "graded")
        y = L["nodes"]
        if y.shape == x.shape:
            d = float(np.abs(y - x).max())
            ds = float(np.abs(np.array(sorted(map(tuple, np.round(y, 9)))) - np.array(sorted(map(tuple, np.round(x, 9))))).max())
            print(f"  sample {i}: nodes {len(x)} rebuilt {len(y)} max diff {d:.2e} as a set {ds:.2e}")
        else:
            print(f"  sample {i}: nodes {len(x)} rebuilt {len(y)} (different count)")
