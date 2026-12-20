"""Round MA (20 Dec 2026): does the material of a Mooney-Rivlin / Arruda-Boyce class matter? For test samples of a
generated class, the class's own solution and the neo-Hookean solution of the same sample (same parameters, same
reference mesh, same load) are computed and compared (relative l2 norm of the nodal displacement difference, and
the strain-energy ratio). Written to no_runs/<class>/material_effect.json; pre-registration
knowledge_ma_preregistration.json (MA5).

    python -m omar_pfem.verification_agent.materials_effect <first>-<last>       (e.g. 117-121)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _solve(prob, lev, P, GA):
    err = None
    for steps in P.STEPS:
        try:
            u, _ = GA.solve_skfem_pardiso(prob, lev, nsteps=steps)
            if np.all(np.isfinite(u)):
                return u, steps
        except Exception as e:                       # noqa: BLE001
            err = e
    raise RuntimeError(f"no convergence: {err}")


def material_effect(cls, idx=(0, 1)):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    d = os.path.join(HERE, "no_runs", cls)
    out_path = os.path.join(d, "material_effect.json")
    if os.path.exists(out_path) or not os.path.exists(os.path.join(d, "test.npz")):
        return None
    pil = json.load(open(os.path.join(d, "pilot.json")))["reference"]
    Z = np.load(os.path.join(d, "test.npz"))
    C = P.CLASSES[cls]
    rows = []
    for i in idx:
        if i >= len(Z["params"]):
            break
        desc = C["description"](Z["params"][i])
        res = {}
        for mat in (desc["material"], "neo_hookean"):
            prob = G2.make(dict(desc, material=mat))
            straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
            lev = GA.level(prob, pil["level"], P.grading_plan(prob) if pil["mesh"] == "graded" else None,
                           straight=straight and pil["mesh"] == "graded")
            try:
                u, steps = _solve(prob, lev, P, GA)
                res[mat] = (u, GA.qois(prob, lev, u)["strain_energy"], steps)
            except RuntimeError as e:
                res[mat] = (None, None, str(e)[:120])
        (um, wm, sm), (un, wn, sn) = res[desc["material"]], res["neo_hookean"]
        rows.append({"sample": i, "material": desc["material"],
                     "rel_l2_displacement_difference": (float(np.linalg.norm(um - un) / np.linalg.norm(un))
                                                        if um is not None and un is not None else None),
                     "energy_ratio": float(wm / wn) if wm and wn else None, "load_steps": [sm, sn]})
    out = {"class": cls, "reference": pil, "rows": rows}
    json.dump(out, open(out_path, "w"), indent=1)
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    a, b = (int(x) for x in sys.argv[1].split("-"))
    for k in range(a, b + 1):
        r = material_effect(f"X{k:03d}_generated")
        if r:
            print(r["class"], [(x["material"], x["rel_l2_displacement_difference"]) for x in r["rows"]], flush=True)
