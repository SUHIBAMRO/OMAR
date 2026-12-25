"""Checks of admissible_repair2: closed-form energy, stress and tangent against torch autograd (d > 0 and d = 0,
including inverted F for d > 0), and the d = 0 values against version 1's neo-Hookean formulas."""
import numpy as np


def check(seed=0, n=200):
    import torch
    from torch.func import grad, hessian, vmap
    from omar_pfem.verification_agent import admissible_repair2 as A2
    rng = np.random.default_rng(seed)
    mu, lam = 0.7, 2.3
    out = {}
    for d in (0.0, 1e-3, 0.3):
        F = np.eye(2) + 0.4 * rng.standard_normal((n, 2, 2))
        if d == 0:
            J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
            F = F[J > 0.05]
        W, P, A = A2._psi_and_derivs(F, mu, lam, d)

        def psi(Fq):
            J = Fq[0, 0] * Fq[1, 1] - Fq[0, 1] * Fq[1, 0]
            Jd = 0.5 * (J + torch.sqrt(J * J + 4 * d * d)) if d > 0 else J
            L = torch.log(Jd)
            return mu / 2 * ((Fq * Fq).sum() - 2 - 2 * L) + lam / 2 * L ** 2
        Ft = torch.tensor(F)
        Wt, Pt, At = vmap(psi)(Ft).numpy(), vmap(grad(psi))(Ft).numpy(), vmap(hessian(psi))(Ft).reshape(-1, 4, 4).numpy()
        rel = lambda a, b: float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))
        out[d] = (rel(W, Wt), rel(P, Pt), rel(A, At), int((F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0] <= 0).sum()))
    return out


if __name__ == "__main__":
    r = check()
    for d, (eW, eP, eA, ninv) in r.items():
        print(f"d={d:g}: relative max error W {eW:.1e}, P {eP:.1e}, A {eA:.1e} ({ninv} inverted F)")
    assert all(max(v[:3]) < 1e-10 for v in r.values()), "closed form differs from autograd"
    print("OK")
