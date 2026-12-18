"""Finite element data of the original benchmarks for the movie (version 3).

B1 (square, bottom fixed, random traction on top) and B2 (quarter ring under random internal pressure) are solved
with the original data generators (omar_pfem/data/data_generate_B1/B2.py, neo-Hookean, 21 x 21 Q4 elements, the
training resolution) at several load fractions, so the movie can show the real load ramp. Element-wise Cauchy
von Mises stress (plane strain) is computed at the element centroids. B3 maps come from revision_results/maps.npz.

    python verification_workflow/movie/prep_cases.py
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Practical_Examples"))
from omar_pfem.data import data_generate_B1 as B1   # noqa: E402
from omar_pfem.data import data_generate_B2 as B2   # noqa: E402

OUT = os.path.join(HERE, "data")
FRACS = tuple(k / 10 for k in range(1, 11))          # the 10 load steps of the original solver


def scaled(f, a):
    return lambda X: a * f(X)


def element_vm(nodes, elems, u, E, nu):
    """Neo-Hookean Cauchy von Mises (plane strain) at the Q4 centroid; E, nu at the centroid."""
    dN = 0.25 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)       # dN/dxi at xi = eta = 0
    X, U = nodes[elems], u[elems]                                          # (ne, 4, 2)
    J0 = np.einsum("eai,aj->eij", X, dN)                                   # dX/dxi
    dNdX = np.einsum("aj,ejk->eak", dN, np.linalg.inv(J0))
    F = np.eye(2) + np.einsum("eai,eaj->eij", U, dNdX)
    Xc = X.mean(1)
    Ec, nuc = E(Xc), nu(Xc)
    mu, lam = Ec / (2 * (1 + nuc)), Ec * nuc / ((1 + nuc) * (1 - 2 * nuc))
    J = np.linalg.det(F)
    b = np.einsum("eij,ekj->eik", F, F)
    s = (mu / J)[:, None, None] * (b - np.eye(2)) + (lam * np.log(J) / J)[:, None, None] * np.eye(2)
    szz = lam * np.log(J) / J
    sxx, syy, sxy = s[:, 0, 0], s[:, 1, 1], s[:, 0, 1]
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)


def b1(seed=7):
    nodes, el = B1.generate_grid_Q4(1.0, 1.0, 21, 21)
    E, nu, ty, Ef, nuf, tyf = B1.generate_random_sample_spatial(1.0, 1.0, 21, 21, seed=seed)
    us, vms = [], []
    for a in FRACS:
        u = B1.solve_hyperelastic_TL_spatial(nodes, el, E, nu, scaled(ty, a), 1.0, nsteps=max(1, int(round(10 * a))),
                                             newton_max=30, tol=1e-7)
        us.append(u)
        vms.append(element_vm(nodes, el, u, E, nu))
    top = np.where(np.abs(nodes[:, 1] - 1.0) < 1e-12)[0]
    top = top[np.argsort(nodes[top, 0])]
    np.savez_compressed(os.path.join(OUT, "case_B1.npz"), nodes=nodes, elements=el, u=np.array(us), vm=np.array(vms),
                        fracs=np.array(FRACS), E_nodes=E(nodes), top_x=nodes[top, 0], top_t=ty(nodes[top]))
    print("B1", np.abs(us[-1]).max(), vms[-1].max())


def b2(seed=7):
    nodes, el = B2.generate_grid_Q4_ring(1.0, 2.0, 21, 21)
    E, nu, p, Ef, nuf, pf = B2.generate_random_sample_ring(1.0, 2.0, 21, 21, seed=seed)

    def polar(f):
        return lambda X: f(np.c_[np.arctan2(X[:, 1], X[:, 0]), np.linalg.norm(X, axis=1)])
    us, vms = [], []
    for a in FRACS:
        u = B2.solve_hyperelastic_TL_ring(nodes, el, E, nu, scaled(p, a), 1.0, nsteps=max(1, int(round(10 * a))),
                                          newton_max=30, tol=1e-7)
        us.append(u)
        vms.append(element_vm(nodes, el, u, polar(E), polar(nu)))
    r = np.linalg.norm(nodes, axis=1)
    inner = np.where(np.abs(r - 1.0) < 1e-9)[0]
    th = np.arctan2(nodes[inner, 1], nodes[inner, 0])
    inner = inner[np.argsort(th)]
    th = np.sort(th)
    np.savez_compressed(os.path.join(OUT, "case_B2.npz"), nodes=nodes, elements=el, u=np.array(us),
                        vm=np.array(vms), fracs=np.array(FRACS), E_nodes=polar(E)(nodes), inner_th=th,
                        inner_p=p(np.c_[th, np.ones_like(th)]))
    print("B2", np.abs(us[-1]).max(), vms[-1].max())



def gallery_all():
    """Outlines of the 8 hand-made and all 16 generated problem classes."""
    import json
    from omar_pfem.verification_agent import class_generator as CG
    from omar_pfem.verification_agent import dataset_platform as P
    names = ["A_nh_plate_hole", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole",
             "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole"]
    shapes = []
    for nm in names + [s["name"] for s in json.load(open(CG.SPEC))]:
        C = P.CLASSES[nm]
        d = C["description"]([np.mean(C["box"][k]) for k in C["names"]])
        shapes.append({"name": nm, "outer": d["domain"]["outer"], "holes": d["domain"].get("holes", []),
                       "bcs": d["bcs"]})
    json.dump(shapes, open(os.path.join(OUT, "gallery_all.json"), "w"))
    print("gallery", len(shapes))


if __name__ == "__main__":
    for step in sys.argv[1:] or ["b1", "b2", "gallery_all"]:
        globals()[step]()
