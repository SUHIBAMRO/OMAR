"""Branch check of the stored platform data: re-solve test samples with a different number of load steps and
compare with the stored reference fields (same mesh, same nodes). A different equilibrium shows as a large
difference; the same equilibrium agrees to solver tolerance."""
import json, os, sys, time, warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

HERE = "/home/user/OMAR/Practical_Examples/omar_pfem/verification_agent"


def one(args):
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import dataset_platform as P, geometry2d as G2, gpu_fem_assessment as GA
    from omar_pfem.verification_agent import no_data as D
    cls, i, steps = args
    z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    p, n, mesh = z["params"][i], int(z["level"]), (str(z["mesh"]) if "mesh" in z.files else "uniform")
    prob = G2.make(P.CLASSES[cls]["description"](p))
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    lev = GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None, straight=straight and mesh == "graded")
    out = {"cls": cls, "i": i, "steps": steps, "stored_steps": int(z["load_steps"][i])}
    try:
        t0 = time.perf_counter()
        u, _ = GA.solve_skfem_pardiso(prob, lev, nsteps=steps)
        x, e, un = D.nodal({"level": lev, "u": u})
        us = z[f"u_{i}"]
        if un.shape != us.shape or not np.allclose(x, z[f"nodes_{i}"]):
            out["error"] = "mesh mismatch"
        else:
            out["rel_diff"] = float(np.linalg.norm(un - us) / np.linalg.norm(us))
            out["sec"] = time.perf_counter() - t0
            out["energy_stored"] = float(z["strain_energy"][i]) if "strain_energy" in z.files else None
            out["energy_new"] = float(GA.qois(prob, lev, u).get("strain_energy", np.nan))
    except Exception as ex:                                   # noqa: BLE001
        out["error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
    return out


if __name__ == "__main__":
    classes = sys.argv[1].split(",")
    steps = int(sys.argv[2])
    nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    jobs = [(c, i, steps) for c in classes for i in range(min(nmax, len(np.load(os.path.join(HERE, "no_runs", c, "test.npz"))["params"])))]
    res = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(one, jobs):
            res.append(r)
            print(json.dumps(r), flush=True)
    json.dump(res, open(sys.argv[4] if len(sys.argv) > 4 else f"branch_{steps}.json", "w"), indent=0)
