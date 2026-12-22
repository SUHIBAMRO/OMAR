"""Independent checks of the paper figures against the stored data and the platform's own code
(run from the repository root:  python paper/platform_paper/check_figures.py [D], D = directory unpacked from go.sh figs).
1. von Mises of make_figures.von_mises against materials2d.Material.von_mises (the platform's stress code), same F.
2. Total strain energy from the stored displacement with the figure's P2 gradients (6-point degree-4 rule) against
   the strain_energy stored with every test sample by the data generator -> checks material constants, P2 node
   order, gradients and units.
3. Stored predictions: relative L2 error recomputed with P2 quadrature against the rel_L2 in the run's JSON -> checks
   that pred_i belongs to test sample i.
4. Ordering of the samples in samples_*.pdf by |load|.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0]] + sys.argv[1:]
import make_figures as M                                    # noqa: E402
from omar_pfem.verification_agent import materials2d as MAT  # noqa: E402

# 6-point degree-4 rule on the reference triangle (weights sum to 1/2)
QA, QB = 0.445948490915965, 0.091576213509771
QW1, QW2 = 0.223381589678011 / 2, 0.109951743655322 / 2
QP = np.array([[QA, QA], [1 - 2 * QA, QA], [QA, 1 - 2 * QA], [QB, QB], [1 - 2 * QB, QB], [QB, 1 - 2 * QB]])
QW = np.array([QW1] * 3 + [QW2] * 3)


def shape(s, t):
    """P2 shape functions and derivatives, node order: vertices, then edges 01, 12, 02."""
    l = 1 - s - t
    N = np.array([l * (2 * l - 1), s * (2 * s - 1), t * (2 * t - 1), 4 * l * s, 4 * s * t, 4 * l * t])
    dS = np.array([-(4 * l - 1), 4 * s - 1, 0.0, 4 * (l - s), 4 * t, -4 * t])
    dT = np.array([-(4 * l - 1), 0.0, 4 * t - 1, -4 * s, 4 * s, 4 * (l - t)])
    return N, dS, dT


def grad_at(x, e, u, s, t):
    N, dS, dT = shape(s, t)
    Xe, Ue = x[e], u[e]
    Jm = np.stack([np.einsum("eac,a->ec", Xe, dS), np.einsum("eac,a->ec", Xe, dT)], -1)
    G = np.stack([np.einsum("eac,a->ec", Ue, dS), np.einsum("eac,a->ec", Ue, dT)], -1) @ np.linalg.inv(Jm)
    return np.eye(2) + G, np.abs(np.linalg.det(Jm)), np.einsum("eac,a->ec", Ue, N)


def energy(x, e, u, mu, lam):
    E = 0.0
    for (s, t), w in zip(QP, QW):
        F, dJ, _ = grad_at(x, e, u, s, t)
        J = np.linalg.det(F)
        I1 = np.einsum("eij,eij->e", F, F) + 1.0
        E += np.sum(w * dJ * (0.5 * mu * (I1 - 3 - 2 * np.log(J)) + 0.5 * lam * np.log(J) ** 2))
    return E


def l2(x, e, v):
    S = 0.0
    for (s, t), w in zip(QP, QW):
        _, dJ, vq = grad_at(x, e, v, s, t)
        S += np.sum(w * dJ * np.sum(vq ** 2, 1))
    return np.sqrt(S)


def main(src=None):
    out = {"von_mises": {}, "energy": {}, "pred": {}, "order": {}}
    for k, cls in M.HAND:
        z = np.load(os.path.join(M.VA, "no_runs", cls, "test.npz"))
        n = len(z["params"])
        mu, lam = M._material(cls, z["params"][0])
        x, e, u = z["nodes_0"], z["elements_0"], z["u_0"]
        F, _, _ = grad_at(x, e, u, 1 / 3, 1 / 3)
        ref = MAT.Material("neo_hookean", mu, lam).von_mises(np.transpose(F, (1, 2, 0)))
        out["von_mises"][k] = float(np.max(np.abs(M.von_mises(x, e, u, mu, lam) - ref) / ref))
        rel = []
        for i in range(n):
            mu, lam = M._material(cls, z["params"][i])
            Es = float(np.atleast_1d(z["strain_energy"])[i])
            rel.append(abs(energy(z[f"nodes_{i}"], z[f"elements_{i}"], z[f"u_{i}"], mu, lam) - Es) / abs(Es))
        out["energy"][k] = float(max(rel))
        names = M._names(cls)
        lk = next(j for j, nm in enumerate(names) if nm in M.LOADKEY)
        o = np.argsort(np.abs(z["params"][:, lk]))
        pick = [int(o[int(round(q * (n - 1)))]) for q in np.linspace(0, 1, 4)]
        out["order"][k] = {"load": names[lk], "samples": pick, "values": [float(z["params"][i, lk]) for i in pick]}
        if src:
            for arch in ("transolver_film", "deeponet"):
                P = np.load(os.path.join(src, "no_zoo_runs", "final", cls, f"{arch}_l2h1_seed0_pred.npz"))
                R = {r["i"]: r["rel_L2"] for r in json.load(open(os.path.join(
                    M.VA, "no_zoo_runs", "final", cls, f"{arch}_l2h1_seed0.json")))["rows"]}
                d = [abs(l2(z[f"nodes_{i}"], z[f"elements_{i}"], P[f"pred_{i}"] - z[f"u_{i}"]) /
                         l2(z[f"nodes_{i}"], z[f"elements_{i}"], z[f"u_{i}"]) - R[i]) / R[i] for i in R]
                out["pred"][f"{k} {arch}"] = float(max(d))
        print(k, "vM", f"{out['von_mises'][k]:.1e}", "energy", f"{out['energy'][k]:.1e}",
              *(f"{a} {out['pred'][f'{k} {a}']:.1e}" for a in ("transolver_film", "deeponet") if f"{k} {a}" in out["pred"]))
    json.dump(out, open(os.path.join(HERE, "check_figures.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
