"""Training and inference meshes other than the reference mesh (16 Dec 2026; reply of 5 Dec, point 2:
zero-shot resolution transfer, independence from the particular training and inference meshes, the
coarsest resolution that still captures the relevant physics).

  train_L<n>.npz  the training parameters solved by FEM at level n (P2, same mesh type and solver as
                  the reference data): cheaper, less accurate training data
  test_M<n>.npz   the test parameters on a level-n mesh, with the reference solution interpolated
                  onto its nodes (exact P2 evaluation of the reference field; the reference itself is
                  converged to 1e-4 in L2): inference meshes coarser or finer than the reference mesh,
                  no new solve needed

    python -m omar_pfem.verification_agent.no_meshvar train <class> <n>
    python -m omar_pfem.verification_agent.no_meshvar test  <class> <n>
"""
import argparse
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _key(cls):
    return {"class_A": "A_nh_plate_hole"}.get(cls, cls)


def _meshtype(Z):
    return str(Z["mesh"]) if "mesh" in Z else "uniform"


def train(cls, n, log=print):
    from omar_pfem.verification_agent import dataset_platform as P
    src = np.load(os.path.join(HERE, "no_runs", cls, "train.npz"))
    mesh = _meshtype(src)
    out = {"params": src["params"], "level": n, "mesh": mesh}
    sec, steps = [], []
    for i, p in enumerate(src["params"]):
        s = P.solve(_key(cls), p, n, mesh)
        lev = s["level"]
        out[f"nodes_{i}"], out[f"elements_{i}"] = lev["nodes"], lev["elements"]
        out[f"u_{i}"] = s["u"][lev["vmap"]]
        sec.append(s["seconds"])
        steps.append(s["load_steps"])
        if i % 20 == 0:
            log(f"{cls} train level {n}: sample {i}, {s['seconds']:.2f} s")
    out["seconds"], out["load_steps"] = np.array(sec), np.array(steps)
    np.savez_compressed(os.path.join(HERE, "no_runs", cls, f"train_L{n}.npz"), **out)
    log(f"{cls} train level {n}: mean {np.mean(sec):.3f} s per sample (reference level {int(src['level'])}: "
        f"{float(src['seconds'].mean()):.3f} s)")


def test(cls, n, log=print):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent import kinn as K
    from omar_pfem.verification_agent import no_qoi as Q
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    mesh = _meshtype(Z)
    out = {"params": Z["params"], "level": n, "mesh": mesh, "seconds": np.zeros(len(Z["params"]))}
    for i in range(len(Z["params"])):
        prob, lev, U, p = Q.reference(cls, "test", i, Z)
        straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
        lm = GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None,
                      straight=straight and mesh == "graded")
        out[f"nodes_{i}"], out[f"elements_{i}"] = lm["nodes"], lm["elements"]
        out[f"u_{i}"] = K._probe_vec(lev["bv"], U, lm["nodes"])
    np.savez_compressed(os.path.join(HERE, "no_runs", cls, f"test_M{n}.npz"), **out)
    log(f"{cls} test mesh level {n}: {np.mean([len(out[f'nodes_{i}']) for i in range(len(Z['params']))]):.0f} nodes")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cls")
    ap.add_argument("n", type=int)
    a = ap.parse_args()
    t0 = time.time()
    (train if a.cmd == "train" else test)(a.cls, a.n)
    print(f"done in {time.time() - t0:.0f} s")
