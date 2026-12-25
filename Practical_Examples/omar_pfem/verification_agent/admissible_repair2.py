"""Admissibility repair, version 2 (round AR2). admissible_repair.py (round AR) is unchanged.

Why a second version (25 Dec, round AR-PH2): predictions trained with the L2 loss or the energy alone invert
35-130 elements spread over the whole body, not only at corners. Version 1 builds one patch around all of them,
gives up when it exceeds a quarter of the mesh, and needs an admissible start (load steps from zero), which fails
when the patch boundary values are far from the patch solution.

Version 2 uses the standard tools for this problem:
  * untangling with a regularised determinant (Escobar et al., CMAME 192 (2003) 2775; Garanzha et al., ACM TOG 40
    (2021), "Foldover-free maps in 50 lines of code"): J is replaced by J_d = (J + sqrt(J^2 + 4 d^2)) / 2 > 0, so the
    neo-Hookean energy is finite for inverted elements and can be minimised starting from the prediction itself;
    d is lowered step by step until every element is admissible;
  * projected Newton (Teran et al., 2005): the 4x4 tangent of every quadrature point is made positive definite by
    clamping its eigenvalues, so every Newton step is a descent step of the regularised energy;
  * then the exact energy (d = 0) is minimised by Newton's method from that admissible state, as in version 1.
The patch is the inverted elements plus `rings` rings of neighbours (2, then 4, 8, ... up to the whole mesh) with
no size limit; the prediction is kept on the patch boundary, on supported and loaded edges and outside the patch.

  repair(nodes, elems, u_pred, prob) -> u, info      (same interface and record as version 1)
"""
import time

import numpy as np

from omar_pfem.verification_agent import admissible_repair as AR1

RINGS = (2, 4, 8, 16, 64, 10 ** 6)
NEWTON_IT, RTOL, UTOL = 25, 1e-10, 1e-12
UNTANGLE_IT = 200


def _psi_and_derivs(F, mu, lam, d, need_hess=True):
    """Neo-Hookean energy density (plane strain, F33 = 1) with the regularised determinant
    J_d = (J + s) / 2, s = sqrt(J^2 + 4 d^2) (d = 0: J_d = J), its first Piola stress and its 4x4 tangent per
    quadrature point, in closed form (checked against torch autograd in test_admissible_repair2):
      psi = mu/2 (|F|^2 - 2 - 2 ln J_d) + lam/2 (ln J_d)^2,   dJ_d/dJ = J_d / s,   L = ln J_d
      psi_J = (lam L - mu) / s,   psi_JJ = lam / s^2 - (lam L - mu) J / s^3
      P = mu F + psi_J cof(F),   A = mu I + psi_JJ cof(F) x cof(F) + psi_J E,   E_iJkL = e_ik e_JL.
    F: (q, 2, 2) numpy array."""
    J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
    s = np.sqrt(J * J + 4 * d * d) if d > 0 else J
    Jd = 0.5 * (J + s) if d > 0 else J
    L = np.log(Jd)
    W = mu / 2 * ((F * F).sum((1, 2)) - 2 - 2 * L) + lam / 2 * L ** 2
    cof = np.stack([np.stack([F[:, 1, 1], -F[:, 1, 0]], -1), np.stack([-F[:, 0, 1], F[:, 0, 0]], -1)], 1)
    pJ = (lam * L - mu) / s
    P = mu * F + pJ[:, None, None] * cof
    if not need_hess:
        return W, P, None
    pJJ = lam / s ** 2 - (lam * L - mu) * J / s ** 3
    c = cof.reshape(-1, 4)
    A = mu * np.eye(4)[None] + pJJ[:, None, None] * np.einsum("qa,qb->qab", c, c)
    E = np.zeros((4, 4))
    E[0, 3] = E[3, 0] = 1.0                               # d2J/dF00 dF11
    E[1, 2] = E[2, 1] = -1.0                              # d2J/dF01 dF10
    A = A + pJ[:, None, None] * E[None]
    return W, P, A


class Patch2:
    def __init__(self, nodes, elems, sel, mu, lam):
        from omar_pfem.verification_agent.no_zoo import fe_ops
        self.el = elems[sel]
        self.pn = np.unique(self.el)
        loc = -np.ones(len(nodes), int)
        loc[self.pn] = np.arange(len(self.pn))
        o = fe_ops(nodes[self.pn], loc[self.el])
        self.Gx, self.Gy, self.w = o["Gx"].tocsr(), o["Gy"].tocsr(), o["w"]
        self.mu, self.lam = mu, lam

    def F(self, u):
        G = np.array([[self.Gx @ u[:, c], self.Gy @ u[:, c]] for c in (0, 1)])       # (2, 2, q)
        return np.moveaxis(G, -1, 0) + np.eye(2)                                     # (q, 2, 2)

    def J(self, u):
        F = self.F(u)
        return F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]

    def energy(self, u, d):
        F = self.F(u)
        if d == 0 and (F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0] <= 0).any():
            return np.inf
        W, _, _ = _psi_and_derivs(F, self.mu, self.lam, d, need_hess=False)
        return float((W * self.w).sum())

    def grad_hess(self, u, d, project):
        import scipy.sparse as sp
        F = self.F(u)
        _, P, A = _psi_and_derivs(F, self.mu, self.lam, d)
        if project:                                       # projected Newton: clamp the eigenvalues per point
            lam_, V = np.linalg.eigh(0.5 * (A + A.transpose(0, 2, 1)))
            lam_ = np.maximum(lam_, 1e-8 * self.mu)
            A = np.einsum("qij,qj,qkj->qik", V, lam_, V)
        A = A.reshape(-1, 2, 2, 2, 2)                     # (q, i, J, k, L), F index (i, J) = 2 i + J
        D = (self.Gx, self.Gy)
        w = self.w
        g = np.stack([D[0].T @ (w * P[:, i, 0]) + D[1].T @ (w * P[:, i, 1]) for i in (0, 1)], 1)
        n = len(self.pn)
        blocks = [[None, None], [None, None]]
        for i in (0, 1):
            for k in (0, 1):
                Kik = sp.csr_matrix((n, n))
                for Jd in (0, 1):
                    for Ld in (0, 1):
                        Kik = Kik + D[Jd].T @ sp.diags(w * A[:, i, Jd, k, Ld]) @ D[Ld]
                blocks[i][k] = Kik
        return np.concatenate([g[:, 0], g[:, 1]]), sp.bmat(blocks, format="csr")


def _minimise(pt, u0, free2, d, project, tol, max_it):
    """Newton with backtracking (Armijo) on the regularised (d > 0) or exact (d = 0) patch energy."""
    import scipy.sparse.linalg as spla
    n = len(pt.pn)
    u = u0.copy()
    E = pt.energy(u, d)
    if not np.isfinite(E):
        return u, False, 0
    g0 = None
    for it in range(1, max_it + 1):
        g, K = pt.grad_hess(u, d, project)
        gf = g[free2]
        ng = np.linalg.norm(gf)
        g0 = ng if g0 is None else g0
        if ng <= tol * max(g0, 1e-300) or ng == 0:
            return u, True, it - 1
        try:
            dd = spla.spsolve(K[free2][:, free2].tocsc(), -gf)
        except Exception:
            return u, False, it
        if not np.all(np.isfinite(dd)) or dd @ gf >= 0:
            dd = -gf
        full = np.zeros(2 * n)
        full[free2] = dd
        step = np.stack([full[:n], full[n:]], 1)
        a = 1.0
        while a > 1e-10:
            un = u + a * step
            En = pt.energy(un, d)
            if np.isfinite(En) and En <= E + 1e-4 * a * (dd @ gf):
                break
            a *= 0.5
        else:
            return u, False, it
        u, E = un, En
        if a * np.linalg.norm(step) <= UTOL * max(np.linalg.norm(u), 1e-300):
            return u, True, it
    return u, False, max_it


def _untangle(pt, u0, free, log=None):
    """Lower d until every quadrature point of the patch has J > 0 (regularised, projected Newton)."""
    free2 = np.concatenate([free, free])
    u = u0.copy()
    Jmin = pt.J(u).min()
    d = max(1e-3, 2 * abs(min(Jmin, 0.0)))
    its = 0
    for _ in range(40):
        u, _, it = _minimise(pt, u, free2, d, True, 1e-6, 30)
        its += it
        Jmin = pt.J(u).min()
        if Jmin > 0:
            return u, True, its, d
        d *= 0.5 if Jmin < -d else 0.25
        if d < 1e-12:
            break
    return u, pt.J(u).min() > 0, its, d


def repair(nodes, elems, u_pred, prob, log=None):
    from omar_pfem.verification_agent.no_zoo import fe_ops
    import scipy.sparse as sp
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":
        raise ValueError("repair: neo-Hookean only")
    t0 = time.perf_counter()
    ne = len(elems)
    ops = fe_ops(nodes, elems)
    bad = AR1.inverted_elements(ops, u_pred, ne)
    info = {"n_inverted_elements": int(bad.sum()), "n_elements": ne, "version": 2}
    if not bad.any():
        return u_pred.copy(), info | {"repaired": False, "success": True, "seconds": time.perf_counter() - t0}
    bcn = AR1._bc_nodes(prob, nodes)
    A = sp.csr_matrix((np.ones(elems.size), (np.repeat(np.arange(ne), elems.shape[1]), elems.ravel())), shape=(ne, len(nodes)))
    sel, done = bad.copy(), 0
    for rings in RINGS:
        prev = sel.sum()
        for _ in range(min(rings, 10 ** 4) - done):
            nodes_in = np.asarray(A[sel].sum(0)).ravel() > 0
            sel = np.asarray(A[:, nodes_in].sum(1)).ravel() > 0
            if sel.all():
                break
        done = rings
        if sel.sum() == prev and rings > RINGS[0]:
            continue
        pt = Patch2(nodes, elems, sel, prob.mu, prob.lame)
        outside = np.asarray(A[~sel].sum(0)).ravel() > 0
        free = ~(outside[pt.pn] | bcn[pt.pn])
        if not free.any():
            continue
        u0 = u_pred[pt.pn].astype(np.float64)
        uu, ok, its_u, d_end = _untangle(pt, u0, free)
        if not ok:
            if sel.all():
                break
            continue
        up, conv, its_n = _minimise(pt, uu, np.concatenate([free, free]), 0.0, False, RTOL, NEWTON_IT)
        if not conv:                                     # projected Newton on the exact energy, then plain Newton
            up, conv, its2 = _minimise(pt, uu, np.concatenate([free, free]), 0.0, True, 1e-6, 100)
            if conv:
                up, conv, its3 = _minimise(pt, up, np.concatenate([free, free]), 0.0, False, RTOL, NEWTON_IT)
        u = u_pred.copy()
        u[pt.pn] = up
        if not conv or AR1.inverted_elements(ops, u, ne).any():
            if sel.all():
                break
            continue
        return u, info | {"repaired": True, "success": True, "rings": rings if not sel.all() else "all",
                          "patch_elements": int(sel.sum()), "patch_free_nodes": int(free.sum()),
                          "untangle_iterations": its_u, "newton_iterations": its_n, "d_end": d_end,
                          "seconds": time.perf_counter() - t0}
    return u_pred.copy(), info | {"repaired": True, "success": False, "patch_elements": int(sel.sum()),
                                  "seconds": time.perf_counter() - t0}
