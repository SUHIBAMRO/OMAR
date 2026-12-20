"""Hyperelastic materials for the 2D platform (20 Dec 2026): neo-Hookean, Mooney-Rivlin and Arruda-Boyce in plane
strain, from one strain-energy function each (reply of Professor Rabczuk: "more complex materials on the platform").

Every material is a THREE-dimensional compressible energy W(F3) evaluated under plane strain, F3 = diag(F, F33)
with F33 = 1. The first Piola-Kirchhoff stress P = dW/dF (2x2), its derivative A = dP/dF (2x2x2x2) and the
out-of-plane stress P33 = dW/dF33 at F33 = 1 are derived symbolically (sympy) and compiled once per material, so
the solver, the quantities of interest and the manufactured solutions use the same expressions.

  neo_hookean    W = mu/2 (I1 - 3 - 2 ln J) + lam/2 (ln J)^2                  (the platform's material so far)
  mooney_rivlin  W = c1 (I1 - 3) + c2 (I2 - 3) - d ln J + c (J - 1)^2,  d = 2 c1 + 4 c2 (stress-free at F = I),
                 c1 : c2 = 3 : 1 as in the paper; mu = 2 (c1 + c2), c from lam (below)
  arruda_boyce   W = mu_ab sum_k alpha_k / N^(k-1) (I1b^k - 3^k) + kappa/2 (J - 1)^2,  I1b = J^(-2/3) I1,
                 5-term 8-chain series, N = 5 (the paper's plane-strain form of the revision)

Calibration: the three materials have the same small-strain moduli (mu, lam from E, nu): A(I) = lam d_ij d_kl
+ mu (d_ik d_jl + d_il d_jk) is checked by check(). The materials therefore differ only at finite strain. (The
paper's own calibration of Mooney-Rivlin and Arruda-Boyce used different constants; for the platform, equal
small-strain moduli keep the classes comparable across materials.)
"""
import functools

import numpy as np
import sympy as sp

MATERIALS = ("neo_hookean", "mooney_rivlin", "arruda_boyce")
AB_N = 5.0
_AB_ALPHA = (sp.Rational(1, 2), sp.Rational(1, 20), sp.Rational(11, 1050), sp.Rational(19, 7000),
             sp.Rational(519, 673750))
_F = sp.symbols("F11 F12 F21 F22", real=True)
_F33 = sp.Symbol("F33", positive=True)
_MU, _LAM = sp.symbols("mu lam", positive=True)


def _energy(name):
    F11, F12, F21, F22 = _F
    F3 = sp.Matrix([[F11, F12, 0], [F21, F22, 0], [0, 0, _F33]])
    C = F3.T * F3
    J = F3.det()
    I1 = C.trace()
    I2 = (I1 ** 2 - (C * C).trace()) / 2
    mu, lam = _MU, _LAM
    if name == "neo_hookean":
        return mu / 2 * (I1 - 3 - 2 * sp.log(J)) + lam / 2 * sp.log(J) ** 2
    if name == "mooney_rivlin":
        # mu = 2 (c1 + c2), c1 = 3 c2; linearisation: lam = 4 c - (d - 2 c1 - 4 c2)... with d = 2 c1 + 4 c2 the
        # volumetric modulus of the linearised law is lam = 2 c + d - 2 c2 - ... -> solved symbolically below
        c1, c2 = 3 * mu / 8, mu / 8
        d = 2 * c1 + 4 * c2
        c = sp.Symbol("c_mr", positive=True)
        return c1 * (I1 - 3) + c2 * (I2 - 3) - d * sp.log(J) + c * (J - 1) ** 2
    if name == "arruda_boyce":
        N = sp.Float(AB_N)
        I1b = J ** sp.Rational(-2, 3) * I1
        mu_ab = sp.Symbol("mu_ab", positive=True)
        kappa = sp.Symbol("kappa_ab", positive=True)
        W = sum(mu_ab * a / N ** (k - 1) * (I1b ** k - 3 ** k) for k, a in enumerate(_AB_ALPHA, start=1))
        return W + kappa / 2 * (J - 1) ** 2
    raise ValueError(f"unknown material {name!r}; known: {MATERIALS}")


def _linearised(W, extra):
    """(shear, lam) of the linearised law at F = I as expressions in the material's constants."""
    P = [sp.diff(W, f) for f in _F]
    at_I = {_F[0]: 1, _F[1]: 0, _F[2]: 0, _F[3]: 1, _F33: 1}
    A1111 = sp.simplify(sp.diff(P[0], _F[0]).subs(at_I))       # lam + 2 mu
    A1122 = sp.simplify(sp.diff(P[0], _F[3]).subs(at_I))       # lam
    A1212 = sp.simplify(sp.diff(P[1], _F[1]).subs(at_I))       # mu
    return A1111, A1122, A1212


@functools.lru_cache(maxsize=None)
def _constants(name):
    """The material constants as functions of (mu, lam): equal small-strain moduli for every material."""
    W = _energy(name)
    if name == "neo_hookean":
        return W, {}
    if name == "mooney_rivlin":
        c = sp.Symbol("c_mr", positive=True)
        _, A1122, _ = _linearised(W, None)
        sol = sp.solve(sp.Eq(A1122, _LAM), c)
        return W, {c: sol[0]}
    mu_ab, kappa = sp.Symbol("mu_ab", positive=True), sp.Symbol("kappa_ab", positive=True)
    _, A1122, A1212 = _linearised(W, None)
    s = sp.solve([sp.Eq(A1212, _MU), sp.Eq(A1122, _LAM)], [mu_ab, kappa], dict=True)[0]
    return W, s


@functools.lru_cache(maxsize=None)
def symbolic(name):
    """(W, P (2x2 sympy), P33) in F11..F22, mu, lam, with F33 = 1."""
    W, sub = _constants(name)
    W = W.subs(sub)
    P = sp.Matrix(2, 2, [sp.diff(W, f) for f in _F]).subs(_F33, 1)
    P33 = sp.diff(W, _F33).subs(_F33, 1)
    return W.subs(_F33, 1), P, P33


@functools.lru_cache(maxsize=None)
def compiled(name):
    """numpy functions of (F11, F12, F21, F22, mu, lam): W, P (4 entries), A (16 entries), P33."""
    W, P, P33 = symbolic(name)
    args = list(_F) + [_MU, _LAM]
    Pl = [P[0, 0], P[0, 1], P[1, 0], P[1, 1]]
    A = [sp.diff(Pl[2 * i + j], _F[2 * k + l]) for i in range(2) for j in range(2) for k in range(2) for l in range(2)]
    return {"W": sp.lambdify(args, W, "numpy", cse=True),
            "P": sp.lambdify(args, Pl, "numpy", cse=True),
            "A": sp.lambdify(args, A, "numpy", cse=True),
            "P33": sp.lambdify(args, P33, "numpy", cse=True)}


def _bc(v, ref):
    return np.asarray(v, float) * np.ones_like(ref)


class Material:
    """Numerical W, P, A, Cauchy stress of one material with constants mu, lam (arrays F: (2, 2, ...))."""

    def __init__(self, name, mu, lam):
        if name not in MATERIALS:
            raise ValueError(f"unknown material {name!r}; known: {MATERIALS}")
        self.name, self.mu, self.lam = name, float(mu), float(lam)
        self.fn = compiled(name)

    def _args(self, F):
        return (F[0, 0], F[0, 1], F[1, 0], F[1, 1], self.mu, self.lam)

    def W(self, F):
        return _bc(self.fn["W"](*self._args(F)), F[0, 0])

    def P(self, F):
        p = self.fn["P"](*self._args(F))
        return np.array([[_bc(p[0], F[0, 0]), _bc(p[1], F[0, 0])], [_bc(p[2], F[0, 0]), _bc(p[3], F[0, 0])]])

    def A(self, F):
        a = self.fn["A"](*self._args(F))
        return np.array([_bc(x, F[0, 0]) for x in a]).reshape((2, 2, 2, 2) + F.shape[2:])

    def tangent(self, F, dF):
        """A[dF] (2, 2, ...)."""
        return np.einsum("ijkl...,kl...->ij...", self.A(F), dF)

    def cauchy(self, F):
        """(sigma (2, 2, ...), sigma33) under plane strain."""
        J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
        P = self.P(F)
        return np.einsum("ik...,jk...->ij...", P, F) / J, _bc(self.fn["P33"](*self._args(F)), J) / J

    def von_mises(self, F):
        s, s33 = self.cauchy(F)
        return np.sqrt(0.5 * ((s[0, 0] - s[1, 1]) ** 2 + (s[1, 1] - s33) ** 2 + (s33 - s[0, 0]) ** 2)
                       + 3 * s[0, 1] ** 2)


def material_of(prob):
    """The Material of a platform problem (desc['material'], default neo-Hookean)."""
    name = getattr(prob, "desc", {}).get("material", "neo_hookean")
    return Material(name, prob.mu, prob.lame)


def sympy_P(name, Fsym, mu, lam):
    """P (2x2 sympy) of a material for a symbolic F (manufactured solutions)."""
    _, P, _ = symbolic(name)
    sub = dict(zip(_F, [Fsym[0, 0], Fsym[0, 1], Fsym[1, 0], Fsym[1, 1]]))
    sub.update({_MU: mu, _LAM: lam})
    return P.subs(sub)


def check(seed=0, mu=17.86, lam=26.79):
    """Self-check: NH against the closed form, linearised moduli at F = I, P against finite differences of W,
    A against finite differences of P, frame indifference of W."""
    rng = np.random.default_rng(seed)
    F = np.eye(2)[:, :, None] + 0.25 * rng.standard_normal((2, 2, 50))
    F = F[:, :, (F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]) > 0.3]
    out = {}
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    Fit = np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J
    P_nh = mu * (F - Fit) + lam * np.log(J) * Fit
    out["nh_closed_form"] = float(np.abs(Material("neo_hookean", mu, lam).P(F) - P_nh).max() / np.abs(P_nh).max())
    I = np.eye(2)[:, :, None]
    target = np.zeros((2, 2, 2, 2))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    target[i, j, k, l] = lam * (i == j) * (k == l) + mu * ((i == k) * (j == l) + (i == l) * (j == k))
    R = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    for name in MATERIALS:
        m = Material(name, mu, lam)
        h = 1e-6
        P = m.P(F)
        fdP = np.zeros_like(P)
        fdA = np.zeros((2, 2) + P.shape)
        for k in range(2):
            for l in range(2):
                E = np.zeros((2, 2, 1))
                E[k, l] = h
                fdP[k, l] = (m.W(F + E) - m.W(F - E)) / (2 * h)
                fdA[:, :, k, l] = (m.P(F + E) - m.P(F - E)) / (2 * h)
        A = m.A(F)
        RF = np.einsum("ij,jk...->ik...", R, F)
        out[name] = {"P_at_I": float(np.abs(m.P(I)).max()),
                     "A_at_I_vs_linear": float(np.abs(m.A(I)[..., 0] - target).max() / (lam + 2 * mu)),
                     "P_vs_fd_W": float(np.abs(P - fdP).max() / np.abs(P).max()),
                     "A_vs_fd_P": float(np.abs(A - fdA).max() / np.abs(A).max()),
                     "frame_indifference": float(np.abs(m.W(RF) - m.W(F)).max() / np.abs(m.W(F)).max())}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(check(), indent=1))
