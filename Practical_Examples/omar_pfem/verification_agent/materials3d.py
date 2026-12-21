"""Mooney-Rivlin and Arruda-Boyce in 3D (21 Dec 2026; gap audit: "subsequently near-incompressibility and more
complex constitutive models" for the 3D capability, Professor Rabczuk 30 Nov).

The same three-dimensional compressible energies as materials2d (where they are used under plane strain), now with
the full deformation gradient F (3x3): P = dW/dF (9 entries) and A = dP/dF (81 entries), derived symbolically and
compiled once per material. The constants are those of materials2d (equal small-strain moduli mu, lam for all
materials), so a 3D class keeps its moduli when the material changes.

    python -m omar_pfem.verification_agent.materials3d check      # consistency checks -> materials3d_check.json
"""
import functools
import json
import os

import numpy as np
import sympy as sp

from omar_pfem.verification_agent import materials2d as M2

HERE = os.path.dirname(os.path.abspath(__file__))
MATERIALS = ("neo_hookean", "mooney_rivlin", "arruda_boyce")
_F = sp.symbols("F11 F12 F13 F21 F22 F23 F31 F32 F33", real=True)


def _energy3(name):
    F3 = sp.Matrix(3, 3, _F)
    C = F3.T * F3
    J = F3.det()
    I1 = C.trace()
    I2 = (I1 ** 2 - (C * C).trace()) / 2
    mu, lam = M2._MU, M2._LAM
    if name == "neo_hookean":
        return mu / 2 * (I1 - 3 - 2 * sp.log(J)) + lam / 2 * sp.log(J) ** 2
    _, sub = M2._constants(name)
    if name == "mooney_rivlin":
        c1, c2 = 3 * mu / 8, mu / 8
        d = 2 * c1 + 4 * c2
        c = sp.Symbol("c_mr", positive=True)
        return (c1 * (I1 - 3) + c2 * (I2 - 3) - d * sp.log(J) + c * (J - 1) ** 2).subs(sub)
    N = sp.Float(M2.AB_N)
    I1b = J ** sp.Rational(-2, 3) * I1
    mu_ab, kappa = sp.Symbol("mu_ab", positive=True), sp.Symbol("kappa_ab", positive=True)
    W = sum(mu_ab * a / N ** (k - 1) * (I1b ** k - 3 ** k) for k, a in enumerate(M2._AB_ALPHA, start=1))
    return (W + kappa / 2 * (J - 1) ** 2).subs(sub)


@functools.lru_cache(maxsize=None)
def compiled(name):
    W = _energy3(name)
    P = [sp.diff(W, f) for f in _F]
    A = [sp.diff(P[a], _F[b]) for a in range(9) for b in range(9)]
    args = list(_F) + [M2._MU, M2._LAM]
    return {"W": sp.lambdify(args, W, "numpy", cse=True), "P": sp.lambdify(args, P, "numpy", cse=True),
            "A": sp.lambdify(args, A, "numpy", cse=True)}


class Material3D:
    def __init__(self, name, mu, lam):
        self.name, self.mu, self.lam = name, float(mu), float(lam)
        self.f = compiled(name)

    def _args(self, F):
        return [F[i, j] for i in range(3) for j in range(3)] + [self.mu, self.lam]

    def W(self, F):
        return np.asarray(self.f["W"](*self._args(F)), float) * np.ones_like(F[0, 0])

    def P(self, F):
        v = self.f["P"](*self._args(F))
        return np.array([np.asarray(x, float) * np.ones_like(F[0, 0]) for x in v]).reshape((3, 3) + F.shape[2:])

    def A(self, F):
        v = self.f["A"](*self._args(F))
        return np.array([np.asarray(x, float) * np.ones_like(F[0, 0]) for x in v]).reshape((3, 3, 3, 3) + F.shape[2:])


def material_of(prob):
    return Material3D(getattr(prob, "material", "neo_hookean"), prob.mu, prob.lame)


class ManufacturedMat3D:
    """geometry3d_nh.ManufacturedNH3D with the material's own P and A (body force b_i = -A_ijkl d2u_k/dX_l dX_j)."""

    def __init__(self, prob, strain=0.10, mat_prob=None):
        from omar_pfem.verification_agent.geometry3d_nh import ManufacturedNH3D
        self.base = ManufacturedNH3D(prob, strain)
        self.amp, self.field = self.base.amp, self.base.field
        self.mat = material_of(mat_prob if mat_prob is not None else prob)

    def u(self, x, y, z, frac=1.0):
        return self.base.u(x, y, z, frac)

    def grad(self, x, y, z):
        return self.base.grad(x, y, z)

    def _F(self, x, y, z, aa):
        G = aa * self.base._grad(x, y, z)
        return G + np.eye(3).reshape((3, 3) + (1,) * (G.ndim - 2))

    def body(self, x, y, z, frac=1.0):
        aa = self.amp * frac
        F = self._F(x, y, z, aa)
        H = aa * np.array([[[self.base._v(f, x, y, z) for f in rl] for rl in rk] for rk in self.base._h])
        A = self.mat.A(F)
        return list(-np.einsum("ijkl...,klj...->i...", A, H))

    def traction(self, x, y, z, nx, ny, nz, frac=1.0):
        Pv = self.mat.P(self._F(x, y, z, self.amp * frac))
        return tuple(Pv[i, 0] * nx + Pv[i, 1] * ny + Pv[i, 2] * nz for i in range(3))


def check():
    """A(I) = lam d_ij d_kl + mu (d_ik d_jl + d_il d_jk) for every material; P(I) = 0; P against finite differences
    of W and A against finite differences of P at a random F; neo-Hookean equal to the closed form; frame
    indifference P(QF) = Q P(F)."""
    rng = np.random.default_rng(0)
    mu, lam = 19.2, 28.8
    I = np.eye(3)
    Alin = lam * np.einsum("ij,kl->ijkl", I, I) + mu * (np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I))
    F = (I + 0.15 * rng.standard_normal((3, 3)))[:, :, None]
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    Q *= np.sign(np.linalg.det(Q))
    out = {}
    for name in MATERIALS:
        m = Material3D(name, mu, lam)
        e = 1e-6
        Pfd = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                dF = np.zeros((3, 3, 1))
                dF[a, b] = e
                Pfd[a, b] = (m.W(F + dF) - m.W(F - dF))[0] / (2 * e)
        Afd = np.zeros((3, 3, 3, 3))
        for a in range(3):
            for b in range(3):
                dF = np.zeros((3, 3, 1))
                dF[a, b] = e
                Afd[:, :, a, b] = (m.P(F + dF) - m.P(F - dF))[..., 0] / (2 * e)
        r = {"P_at_I": float(np.abs(m.P(I[:, :, None])).max()),
             "A_at_I_vs_linear": float(np.abs(m.A(I[:, :, None])[..., 0] - Alin).max() / np.abs(Alin).max()),
             "P_vs_fd_W": float(np.abs(m.P(F)[..., 0] - Pfd).max() / np.abs(Pfd).max()),
             "A_vs_fd_P": float(np.abs(m.A(F)[..., 0] - Afd).max() / np.abs(Afd).max()),
             "frame_indifference": float(np.abs(m.P(np.einsum("ij,jk...->ik...", Q, F))[..., 0]
                                                - Q @ m.P(F)[..., 0]).max() / np.abs(m.P(F)).max())}
        if name == "neo_hookean":
            Fi = np.linalg.inv(F[..., 0]).T
            Pc = mu * (F[..., 0] - Fi) + lam * np.log(np.linalg.det(F[..., 0])) * Fi
            r["vs_closed_form"] = float(np.abs(m.P(F)[..., 0] - Pc).max() / np.abs(Pc).max())
        out[name] = r
    json.dump(out, open(os.path.join(HERE, "materials3d_check.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(check(), indent=1))
