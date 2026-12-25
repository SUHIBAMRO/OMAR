"""Admissibility repair of neural-operator predictions (round AR, pre-registered in ar_preregistration.json).

Diagnosis (25 Dec, exploratory, stored final predictions of the hand-made classes): the inverted elements
(det F <= 0 at a quadrature point) of DeepONet and Transolver-FiLM predictions are 1-10 of 2,000-7,000 elements,
about 1,000 times smaller than the median element (the graded elements at corners), with a reference det F of
0.4-1.06 there. A nodal displacement error of 0.1-1% of the maximum displacement is enough to invert an element
of that size. Training penalties cannot remove this reliably (round PH2), so the prediction is repaired after
inference: the finite-element problem is solved on a small patch of elements around the inverted ones, with the
prediction kept on the patch boundary, on loaded and supported edges and everywhere outside the patch.

  repair(nodes, elems, u_pred, prob) -> u, info
    1. inverted elements: det F <= 0 at any of the 12 quadrature points (scikit-fem order 6, as in fe_ops);
       none -> the prediction is returned unchanged.
    2. patch = inverted elements + `rings` rings of node neighbours; unknowns = patch nodes that are on no
       element outside the patch and on no supported or loaded edge (free surfaces stay free: natural condition).
    3. neo-Hookean energy of the patch minimised by Newton's method with a backtracking line search that keeps
       det F > 0 and lowers the energy; the patch-boundary values are applied in load steps t = 1/n, ..., 1
       from the undeformed state (admissible), n = 1, 2, 4, ..., 64, as the reference solver does (round K).
       Convergence: ||g|| <= 1e-10 ||g_0|| or an update below 1e-12 of the solution norm, within 25 iterations.
    4. success = converged and det F > 0 at every quadrature point of the whole mesh; otherwise the rings are
       doubled (2, 4, ..., 64) as long as the patch holds at most a quarter of the elements.
  harmonic=True (25 Dec, round WS only; off by default, so round AR is unchanged): when both load-step predictors
  invert, the predictor is t times the harmonic extension of the patch-boundary values.
  The repaired field equals the prediction outside the patch; inside it is the discrete equilibrium for the
  predicted boundary values, so it is admissible by construction when the repair succeeds.
"""
import time

import numpy as np

RINGS = (2, 4, 8, 16, 32, 64)
STEPS = (1, 2, 4, 8, 16, 32, 64)
MAX_FRAC = 0.25
NEWTON_IT, RTOL, UTOL = 25, 1e-10, 1e-12


def kinematics(ops, u):
    G = np.array([[ops["Gx"] @ u[:, c], ops["Gy"] @ u[:, c]] for c in (0, 1)])       # (2, 2, q)
    F = G + np.eye(2)[:, :, None]
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    return F, J


def inverted_elements(ops, u, ne):
    _, J = kinematics(ops, u)
    return J.reshape(ne, -1).min(1) <= 0


def _bc_nodes(prob, nodes):
    """Nodes on a supported (clamped, symmetry) or loaded (traction, pressure) boundary part."""
    from omar_pfem.verification_agent import pipeline2d as P2
    L = prob.a
    tol = 1e-7 * L
    m = np.zeros(len(nodes), bool)
    for b in prob.desc["bcs"]:
        if "segment" in b:
            A, B = (np.asarray(q, float) for q in b["segment"])
            d = B - A
            tt = np.clip(((nodes - A) @ d) / (d @ d), 0, 1)
            m |= np.hypot(*(nodes - A - tt[:, None] * d).T) < max(tol, 1e-6 * L)
        elif "hole" in b:
            h = prob.desc["domain"]["holes"][int(b["hole"])]
            if "circle" in h:
                cx, cy, r = h["circle"]
                m |= np.abs(np.hypot(nodes[:, 0] - cx, nodes[:, 1] - cy) - r) < 1e-6 * L
            else:
                hp = h["polygon"]
                for i in range(len(hp)):
                    m |= np.array([P2._on_seg(x, y, [hp[i], hp[(i + 1) % len(hp)]], 1e-6 * L) for x, y in nodes])
    return m


class Patch:
    """Energy, gradient and tangent of the neo-Hookean (plane strain) energy on a set of elements."""

    def __init__(self, nodes, elems, sel, mu, lam):
        from omar_pfem.verification_agent.no_zoo import fe_ops
        self.el = elems[sel]
        self.pn = np.unique(self.el)                                   # patch nodes (global numbers)
        loc = -np.ones(len(nodes), int)
        loc[self.pn] = np.arange(len(self.pn))
        self.ops = fe_ops(nodes[self.pn], loc[self.el])
        self.loc, self.mu, self.lam = loc, mu, lam
        self.nq = len(self.ops["w"])

    def energy(self, u):
        F, J = kinematics(self.ops, u)
        if (J <= 0).any():
            return np.inf, J
        trC = (F ** 2).sum((0, 1))
        lnJ = np.log(J)
        W = self.mu / 2 * (trC - 2 - 2 * lnJ) + self.lam / 2 * lnJ ** 2           # plane strain, F33 = 1
        return float((W * self.ops["w"]).sum()), J

    def grad_hess(self, u):
        import scipy.sparse as sp
        o, w, mu, lam = self.ops, self.ops["w"], self.mu, self.lam
        F, J = kinematics(o, u)
        Fit = np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J              # F^-T
        lnJ = np.log(J)
        P = mu * (F - Fit) + lam * lnJ * Fit
        D = (o["Gx"], o["Gy"])
        g = np.stack([D[0].T @ (w * P[i, 0]) + D[1].T @ (w * P[i, 1]) for i in (0, 1)], 1)   # (n, 2)
        n = len(self.pn)
        blocks = [[None, None], [None, None]]
        for i in (0, 1):
            for k in (0, 1):
                Kik = sp.csr_matrix((n, n))
                for Jd in (0, 1):
                    for Ld in (0, 1):
                        A = (mu * (i == k) * (Jd == Ld) + mu * Fit[i, Ld] * Fit[k, Jd] + lam * Fit[i, Jd] * Fit[k, Ld]
                             - lam * lnJ * Fit[i, Ld] * Fit[k, Jd])
                        Kik = Kik + D[Jd].T @ sp.diags(w * A) @ D[Ld]
                blocks[i][k] = Kik
        K = sp.bmat(blocks, format="csr")                                   # unknown order: all x, then all y
        return np.concatenate([g[:, 0], g[:, 1]]), K


def _newton(pt, u0, free2, log=None):
    """Minimise the patch energy over the free components (boolean mask of length 2n, x block then y block)."""
    import scipy.sparse.linalg as spla
    n = len(pt.pn)
    u = u0.copy()
    E, _ = pt.energy(u)
    if not np.isfinite(E):
        return u, False, 0
    g0 = None
    for it in range(1, NEWTON_IT + 1):
        g, K = pt.grad_hess(u)
        gf = g[free2]
        ng = np.linalg.norm(gf)
        g0 = ng if g0 is None else g0
        if ng <= RTOL * max(g0, 1e-300) or ng == 0:
            return u, True, it - 1
        Kf = K[free2][:, free2]
        try:
            d = spla.spsolve(Kf.tocsc(), -gf)
        except Exception:
            return u, False, it
        if not np.all(np.isfinite(d)) or d @ gf >= 0:                 # not a descent direction: gradient step
            d = -gf / max(np.abs(Kf.diagonal()).max(), 1e-300)
        full = np.zeros(2 * n)
        full[free2] = d
        step = np.stack([full[:n], full[n:]], 1)
        a = 1.0
        while a > 1e-8:
            un = u + a * step
            En, _ = pt.energy(un)
            if np.isfinite(En) and En <= E + 1e-4 * a * (d @ gf):
                break
            a *= 0.5
        else:
            return u, False, it
        u, E = un, En
        if a * np.linalg.norm(step) <= UTOL * max(np.linalg.norm(u), 1e-300):
            return u, True, it
    g, _ = pt.grad_hess(u)
    return u, bool(np.linalg.norm(g[free2]) <= RTOL * max(g0, 1e-300)), NEWTON_IT


def _harmonic(pt, u_target, free):
    """Harmonic extension of the patch-boundary values into the free nodes (P2 Laplacian of the patch)."""
    import scipy.sparse.linalg as spla
    o = pt.ops
    import scipy.sparse as sp
    Lp = (o["Gx"].T @ sp.diags(o["w"]) @ o["Gx"] + o["Gy"].T @ sp.diags(o["w"]) @ o["Gy"]).tocsr()
    Lff = Lp[free][:, free].tocsc()
    Lfb = Lp[free][:, ~free]
    h = u_target.copy()
    for c in (0, 1):
        h[free, c] = spla.spsolve(Lff, -(Lfb @ u_target[~free, c]))
    return h


def _solve_patch(pt, u_target, free, log=None, harmonic=False):
    """Load steps from the undeformed state: at t the patch-boundary values are t * u_target; the predictor is
    the previous solution plus the increment of t * u_target (the prediction), or, if that inverts, the previous
    solution with the new boundary values."""
    n = len(pt.pn)
    free2 = np.concatenate([free, free])
    hext = None
    for ns in STEPS:
        u = np.zeros((n, 2))
        ok, its = True, 0
        for s in range(1, ns + 1):
            dt = 1.0 / ns
            u_try = u + dt * u_target
            if not np.isfinite(pt.energy(u_try)[0]):
                u_try = u.copy()
                u_try[~free] = (s / ns) * u_target[~free]
                if not np.isfinite(pt.energy(u_try)[0]) and harmonic:     # 25 Dec, round WS only (default off)
                    hext = _harmonic(pt, u_target, free) if hext is None else hext
                    u_try = (s / ns) * hext
                if not np.isfinite(pt.energy(u_try)[0]):
                    ok = False
                    break
            u, conv, it = _newton(pt, u_try, free2)
            its += it
            if not conv:
                ok = False
                break
        if ok:
            return u, True, ns, its
    return None, False, None, None


def repair(nodes, elems, u_pred, prob, log=None, harmonic=False):
    """Repaired nodal displacement and a record of what was done (see the module docstring)."""
    from omar_pfem.verification_agent.no_zoo import fe_ops
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":
        raise ValueError("repair: neo-Hookean only")
    t0 = time.perf_counter()
    ne = len(elems)
    ops = fe_ops(nodes, elems)
    bad = inverted_elements(ops, u_pred, ne)
    info = {"n_inverted_elements": int(bad.sum()), "n_elements": ne}
    if not bad.any():
        return u_pred.copy(), info | {"repaired": False, "success": True, "seconds": time.perf_counter() - t0}
    bcn = _bc_nodes(prob, nodes)
    # node -> elements adjacency (for the rings)
    import scipy.sparse as sp
    A = sp.csr_matrix((np.ones(elems.size), (np.repeat(np.arange(ne), elems.shape[1]), elems.ravel())),
                      shape=(ne, len(nodes)))
    sel = bad.copy()
    done_rings = 0
    for rings in RINGS:
        for _ in range(rings - done_rings):
            nodes_in = np.asarray(A[sel].sum(0)).ravel() > 0
            sel = np.asarray(A[:, nodes_in].sum(1)).ravel() > 0
        done_rings = rings
        if sel.sum() > MAX_FRAC * ne:
            break
        pt = Patch(nodes, elems, sel, prob.mu, prob.lame)
        outside = np.asarray(A[~sel].sum(0)).ravel() > 0                  # nodes on an element outside the patch
        free = ~(outside[pt.pn] | bcn[pt.pn])
        if not free.any():
            continue
        up, ok, ns, its = _solve_patch(pt, u_pred[pt.pn], free, harmonic=harmonic)
        if not ok:
            continue
        u = u_pred.copy()
        u[pt.pn] = up
        if inverted_elements(ops, u, ne).any():
            continue
        return u, info | {"repaired": True, "success": True, "rings": rings, "patch_elements": int(sel.sum()),
                          "patch_free_nodes": int(free.sum()), "load_steps": ns, "newton_iterations": its,
                          "seconds": time.perf_counter() - t0}
    return u_pred.copy(), info | {"repaired": True, "success": False, "patch_elements": int(sel.sum()),
                                  "seconds": time.perf_counter() - t0}
