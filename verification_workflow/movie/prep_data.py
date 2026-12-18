"""Simulation data for the explainer movie: a load ramp of the plate with a hole, a mesh-refinement sequence
of the stepped plate, the geometries of the problem classes, and element-wise von Mises fields of an
illustrative DeepONet (train_illustration.py) against the reference."""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Practical_Examples"))
from omar_pfem.verification_agent import dataset_platform as P          # noqa: E402
from omar_pfem.verification_agent import fem_fast as FF                 # noqa: E402
from omar_pfem.verification_agent import geometry2d as G2               # noqa: E402
from omar_pfem.verification_agent import gpu_fem_assessment as GA       # noqa: E402
from omar_pfem.verification_agent import no_qoi as Q                    # noqa: E402
from omar_pfem.verification_agent.no_zoo import fe_ops                  # noqa: E402

OUT = os.path.join(HERE, "data")


def element_vm(prob, nodes, elems, u, o=None):
    o = o or fe_ops(nodes, elems)
    G = np.array([[o["Gx"] @ u[:, c], o["Gy"] @ u[:, c]] for c in (0, 1)])
    _, vm = Q.cauchy(prob, G)
    nq = len(o["w"]) // len(elems)
    return np.nan_to_num(vm, nan=np.nan).reshape(len(elems), nq).mean(1)


def load_ramp(n_frames=40, level=12):
    import scipy.sparse as sp
    import pypardiso
    import torch
    p = [2.2, 0.35, 3.5, 1.0]                                              # r, nu, tx, ty of class A
    prob = G2.make(P.CLASSES["A_nh_plate_hole"]["description"](p))
    L = GA.level(prob, level)
    D = FF.Discretisation(prob, L, "cpu")
    u = torch.zeros(D.m, dtype=torch.float64)
    frames = []
    for k in range(1, n_frames + 1):
        sc = k / n_frames
        for _ in range(30):
            R = D.residual(u, sc)
            if float(R.norm()) < 1e-10:
                break
            K = sp.coo_matrix((D.tangent_values(u).numpy(), (D.row.numpy(), D.col.numpy())), shape=(D.m, D.m)).tocsr()
            u = u + torch.tensor(pypardiso.spsolve(K, -R.numpy()))
        U = D.full(u).numpy().reshape(-1, 2)
        frames.append(U.copy())
    o = fe_ops(L["nodes"], L["elements"])
    vm = np.array([element_vm(prob, L["nodes"], L["elements"], U, o) for U in frames])
    np.savez_compressed(os.path.join(OUT, "load_ramp.npz"), nodes=L["nodes"], elements=L["elements"],
                        u=np.array(frames), vm=vm, params=np.array(p))
    print("load ramp", len(L["nodes"]), "nodes")


def refinement():
    Z = np.load(os.path.join(HERE, "..", "..", "Practical_Examples", "omar_pfem", "verification_agent", "no_runs",
                             "G_nh_stepped_plate", "test.npz"))
    p = Z["params"][0]
    prob = G2.make(P.CLASSES["G_nh_stepped_plate"]["description"](p))
    plan = P.grading_plan(prob)
    out = {}
    for n in (2, 3, 4, 6, 8, 16):
        L = GA.level(prob, n, plan, straight=True)
        out[f"nodes_{n}"], out[f"elements_{n}"] = L["nodes"], L["elements"][:, :3]
    rows = json.load(open(os.path.join(HERE, "..", "..", "Practical_Examples", "omar_pfem", "verification_agent",
                                       "no_runs", "G_nh_stepped_plate", "qoi_fem_coarse.json")))["rows"]
    err = {n: float(np.mean([r["rel_L2"] for r in rows if r["n"] == n])) for n in (2, 3, 4, 6, 8)}
    np.savez_compressed(os.path.join(OUT, "refinement.npz"), **out, levels=np.array([2, 3, 4, 6, 8, 16]),
                        err=np.array([err[n] for n in (2, 3, 4, 6, 8)] + [np.nan]))
    print("refinement done")


def gallery():
    from omar_pfem.verification_agent import class_generator as CG
    shapes = []
    names = ["A_nh_plate_hole", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole",
             "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole"]
    gen = [s["name"] for s in json.load(open(CG.SPEC))][:8]
    for nm in names + gen:
        C = P.CLASSES[nm]
        d = C["description"]([np.mean(C["box"][k]) for k in C["names"]])
        shapes.append({"name": nm, "outer": d["domain"]["outer"], "holes": d["domain"].get("holes", []),
                       "bcs": d["bcs"]})
    json.dump(shapes, open(os.path.join(OUT, "gallery.json"), "w"))
    print("gallery", len(shapes))


def stress_fields():
    Zt = np.load(os.path.join(HERE, "..", "..", "Practical_Examples", "omar_pfem", "verification_agent", "no_runs",
                              "G_nh_stepped_plate", "test.npz"))
    i = 0
    prob = G2.make(P.CLASSES["G_nh_stepped_plate"]["description"](Zt["params"][i]))
    x, e, u = Zt[f"nodes_{i}"], Zt[f"elements_{i}"], Zt[f"u_{i}"]
    out = {"nodes": x, "elements": e, "ref": element_vm(prob, x, e, u)}
    for loss in ("l2", "l2h1"):
        f = os.path.join(OUT, f"G_deeponet_{loss}_pred.npz")
        if os.path.exists(f):
            out[loss] = element_vm(prob, x, e, np.load(f)[f"pred_{i}"])
    np.savez_compressed(os.path.join(OUT, "stress_fields.npz"), **out)
    print("stress fields", [k for k in out])


if __name__ == "__main__":
    for step in sys.argv[1:] or ["load_ramp", "refinement", "gallery", "stress_fields"]:
        globals()[step]()
