"""Round LS (30 Dec 2026): difference of two 3D P2 solutions on different meshes of the same body, for the reference
criterion of the 2D platform carried to 3D: the relative L2 difference of the solutions at levels n and 2n,
evaluated with the quadrature of the FINER mesh,

    d = ( sum_q w_q |u_c(x_q) - u_f(x_q)|^2 / sum_q w_q |u_f(x_q)|^2 )^(1/2).

u_c(x_q) needs the coarse element containing x_q and the reference coordinates of x_q in that curved (isoparametric
10-node) element: candidates from the elements around the nearest geometry nodes (k-d tree), barycentric coordinates of the straight
tetrahedron as the start, then Newton on x(xi) = sum_a N_a(xi) X_a (the coarse mesh's own geometry nodes, i.e. the
element DOFs of a scalar P2 basis on it). A point is accepted in the candidate whose reference barycentric
coordinates are all >= -1e-8; points of the fine mesh outside every coarse element (curved boundaries of the two
meshes differ by O(h^3)) take the candidate with the least negative coordinate and are evaluated by extrapolation
within it; their number and largest violation are reported.

No skfem probes (Basis.probes ran out of memory on 15 GB at a level-6 fine mesh). Memory: chunks of points.

    python -m omar_pfem.verification_agent.ls_compare check
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def p2_shape(xi):
    """Shape functions of the 10-node tetrahedron in skfem's ElementTetP2 order (vertices 0-3, then edges
    (0,1), (1,2), (0,2), (0,3), (1,3), (2,3)) and their derivatives; xi (m, 3) -> N (m, 10), dN (m, 10, 3)."""
    x, y, z = xi[:, 0], xi[:, 1], xi[:, 2]
    l0, l1, l2, l3 = 1 - x - y - z, x, y, z
    L = [l0, l1, l2, l3]
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
    N = [Li * (2 * Li - 1) for Li in L] + [4 * L[a] * L[b] for a, b in edges]
    dN = [(4 * L[i] - 1)[:, None] * dL[i][None] for i in range(4)]
    dN += [4 * (L[b][:, None] * dL[a][None] + L[a][:, None] * dL[b][None]) for a, b in edges]
    return np.stack(N, 1), np.stack(dN, 1)


def _check_order(basis):
    """The P2 element DOF order of the basis must be the one of p2_shape: compare the shape functions at the
    reference nodes (identity matrix)."""
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, 0, 0], [.5, .5, 0], [0, .5, 0], [0, 0, .5],
                    [.5, 0, .5], [0, .5, .5]], float)
    N, _ = p2_shape(ref)
    assert np.allclose(N, np.eye(10)), "p2_shape node order"
    # the geometry nodes of element 0 must coincide with the basis DOF locations in that order
    e = basis.element_dofs[:, 0]
    X = basis.doflocs[:, e].T
    Xv = basis.mesh.p[:, basis.mesh.t[:, 0]].T
    assert np.allclose(X[:4], Xv), "vertex DOFs first"
    for k, (a, b) in enumerate([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]):
        assert np.linalg.norm(X[4 + k] - 0.5 * (Xv[a] + Xv[b])) <= 0.25 * np.linalg.norm(Xv[a] - Xv[b]), \
            f"edge DOF {k} is not near the midpoint of edge {(a, b)}"


class Locator:
    """Point location in a P2 tetrahedral mesh (scalar P2 basis on it gives the geometry nodes). Candidates of a
    point: every element that has one of the point's kn nearest geometry nodes (30 Dec: the nearest element
    CENTROIDS missed the containing element on graded meshes, rank up to 136); unresolved points are retried with
    4 and 16 times more nodes."""

    def __init__(self, basis, kn=8):
        import scipy.sparse as sp
        from scipy.spatial import cKDTree
        _check_order(basis)
        self.ed = basis.element_dofs.T.copy()                          # (ne, 10)
        self.X = basis.doflocs.T[self.ed]                              # (ne, 10, 3)
        self.V = self.X[:, :4]                                         # straight tetrahedra
        ne = len(self.ed)
        self.node_tree = cKDTree(basis.doflocs.T)
        rows = self.ed.ravel()
        cols = np.repeat(np.arange(ne), 10)
        self.n2e = sp.csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(basis.doflocs.shape[1], ne))
        self.kn = kn
        A = np.stack([self.V[:, 1] - self.V[:, 0], self.V[:, 2] - self.V[:, 0], self.V[:, 3] - self.V[:, 0]], -1)
        self.Ainv = np.linalg.inv(A)                                   # (ne, 3, 3)

    def _pairs(self, pts, kn):
        _, nn = self.node_tree.query(pts, k=min(kn, self.node_tree.n))
        nn = nn.reshape(len(pts), -1)
        m = len(pts)
        # point-node incidence times node-element incidence -> point-element candidates
        import scipy.sparse as sp
        PN = sp.csr_matrix((np.ones(nn.size, bool), (np.repeat(np.arange(m), nn.shape[1]), nn.ravel())),
                           shape=(m, self.n2e.shape[0]))
        PE = (PN @ self.n2e).tocoo()
        return PE.row, PE.col

    def _newton(self, e, P, newton):
        xi = np.einsum("mij,mj->mi", self.Ainv[e], P - self.V[e, 0])
        for _ in range(newton):
            N, dN = p2_shape(xi)
            x = np.einsum("ma,mai->mi", N, self.X[e])
            Jm = np.einsum("mai,maj->mij", self.X[e], dN)               # dx/dxi
            det = np.linalg.det(Jm)
            ok = np.abs(det) > 1e-300
            step = np.zeros_like(xi)
            step[ok] = np.linalg.solve(Jm[ok], (x - P)[ok][..., None])[..., 0]
            xi = xi - step
        N, _ = p2_shape(xi)
        miss = np.linalg.norm(np.einsum("ma,mai->mi", N, self.X[e]) - P, axis=1)
        size = np.linalg.norm(self.V[e, 1] - self.V[e, 0], axis=1)
        lam = np.concatenate([1 - xi.sum(1, keepdims=True), xi], 1).min(1)
        lam[~np.isfinite(lam) | ~(miss <= 1e-9 * size)] = -np.inf          # Newton not converged: not this element
        return xi, lam

    PREFILTER = -0.25

    def _prefilter(self, e, P):
        """Smallest barycentric coordinate of P in the STRAIGHT tetrahedron of each candidate: Newton is run only where
        it is >= PREFILTER (a curved P2 element differs from its straight one by far less than a quarter of its size
        on these meshes), so the far candidates cost one 3x3 product, not six Newton iterations."""
        xi0 = np.einsum("mij,mj->mi", self.Ainv[e], P - self.V[e, 0])
        return np.minimum(1 - xi0.sum(1), xi0.min(1)) >= self.PREFILTER

    def locate(self, pts, newton=6, prefilter=True):
        """pts (m, 3) -> element (m,), reference coordinates (m, 3), smallest barycentric coordinate (m,).
        prefilter (30 Dec, speed): candidates far outside their straight tetrahedron skip Newton; a point that is still
        unresolved after the last round is located again without the filter, as before."""
        m = len(pts)
        best_e = np.zeros(m, int)
        best_xi = np.zeros((m, 3))
        best_min = np.full(m, -np.inf)
        rounds = [(self.kn, prefilter), (4 * self.kn, prefilter), (16 * self.kn, prefilter)]
        if prefilter:
            rounds.append((16 * self.kn, False))
        for kn, filt in rounds:
            todo = np.where(best_min < -1e-8)[0]
            if not filt:
                todo = todo[~np.isfinite(best_min[todo])]       # only points with no accepted candidate at all
            if len(todo) == 0:
                continue
            pi, e = self._pairs(pts[todo], kn)
            if filt:
                k = self._prefilter(e, pts[todo][pi])
                pi, e = pi[k], e[k]
                if len(pi) == 0:
                    continue
            xi, lam = self._newton(e, pts[todo][pi], newton)
            order = np.lexsort((-lam, pi))                             # per point, the largest lam first
            first = np.r_[True, pi[order][1:] != pi[order][:-1]]
            sel = order[first]
            gp = todo[pi[sel]]
            better = lam[sel] > best_min[gp]
            gp, sel = gp[better], sel[better]
            best_e[gp], best_xi[gp], best_min[gp] = e[sel], xi[sel], lam[sel]
        return best_e, best_xi, best_min

    def evaluate(self, u_nodal, pts, chunk=20000):
        """Values (m, c) at pts of a P2 field given per geometry node (n_dof_nodes, c); also the location stats."""
        out = np.zeros((len(pts), u_nodal.shape[1]))
        worst, outside = 0.0, 0
        for s in range(0, len(pts), chunk):
            e, xi, lam = self.locate(pts[s:s + chunk])
            N, _ = p2_shape(xi)
            out[s:s + chunk] = np.einsum("ma,mac->mc", N, u_nodal[self.ed[e]])
            outside += int((lam < -1e-8).sum())
            worst = min(worst, float(lam.min()))
        return out, {"points": int(len(pts)), "outside": outside, "smallest_barycentric": worst}


def nodal3(S, u):
    """(n_nodes, 3) field of a full DOF vector of the 3D solver (node i, component c at 3 i + c) and the scalar P2
    basis of its mesh."""
    import skfem as fem
    b = S["b"]
    sb = fem.Basis(S["msh"], b.elem.elem, quadrature=b.quadrature)
    return np.asarray(u).reshape(-1, 3), sb


def rel_l2_difference(Sc, uc, Sf, uf):
    """d of the module docstring; Sc, Sf the 3D solver setups (fem_fast3d.setup_of), uc, uf full DOF vectors."""
    Uc, sbc = nodal3(Sc, uc)
    Uf, sbf = nodal3(Sf, uf)
    xq = sbf.global_coordinates().value                                # (3, ne, nq)
    w = sbf.dx                                                         # (ne, nq)
    vf = np.stack([sbf.interpolate(Uf[:, c]).value for c in range(3)], -1)   # (ne, nq, 3)
    pts = np.transpose(xq, (1, 2, 0)).reshape(-1, 3)
    vc, stat = Locator(sbc).evaluate(Uc, pts)
    vc = vc.reshape(vf.shape)
    num = float(np.sum(w * np.sum((vc - vf) ** 2, -1)))
    den = float(np.sum(w * np.sum(vf ** 2, -1)))
    stat["rel_L2"] = (num / den) ** 0.5
    return stat


def check(log=print):
    """(1) identical meshes: difference 0; (2) a smooth field interpolated on levels 3, 4, 6 against itself on a
    finer mesh: differences fall at about the P2 interpolation order (h^3); (3) location on the coarse mesh's own
    quadrature points equals skfem's interpolation."""
    import warnings
    import skfem as fem
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_zoo3d as Z
    C = Z.CLASSES3D["C5_grooved_shaft"]
    prob = Z.make(C["description"]([np.mean(C["box"][k]) for k in C["names"]]))
    f = lambda x: np.stack([np.sin(x[0]) * np.cos(0.5 * x[1]), 0.1 * x[2] ** 2, x[0] * x[1] * 0.3], -1)  # noqa: E731
    out = {}
    mf, el = prob.build_mesh(8)
    sbf = fem.Basis(mf, el, intorder=4)
    xq = np.transpose(sbf.global_coordinates().value, (1, 2, 0)).reshape(-1, 3)
    w = sbf.dx.reshape(-1)
    ex = f(xq.T)
    rows = []
    for n in (3, 4, 6):
        mc, _ = prob.build_mesh(n)
        sbc = fem.Basis(mc, el, intorder=4)
        Uc = f(sbc.doflocs)                                            # nodal interpolant on the coarse mesh
        loc = Locator(sbc)
        v, st = loc.evaluate(Uc, xq)
        d = float(np.sqrt(np.sum(w * np.sum((v - ex) ** 2, 1)) / np.sum(w * np.sum(ex ** 2, 1))))
        rows.append({"level": n, "rel_L2_interp_error": d, **st})
        if n == 3:      # (3) own quadrature points
            q = np.transpose(sbc.global_coordinates().value, (1, 2, 0)).reshape(-1, 3)
            v3, _ = loc.evaluate(Uc, q)
            ref = np.stack([sbc.interpolate(Uc[:, c]).value.reshape(-1) for c in range(3)], -1)
            out["own_quadrature_max_abs_diff"] = float(np.abs(v3 - ref).max())
        log(rows[-1])
    out["interpolation_rows"] = rows
    h = [prob.a / r["level"] for r in rows]
    out["orders"] = [float(np.log(rows[i]["rel_L2_interp_error"] / rows[i + 1]["rel_L2_interp_error"]) / np.log(h[i] / h[i + 1]))
                     for i in range(len(rows) - 1)]
    U8 = f(sbf.doflocs)                                                # (1) identical meshes
    v8, st8 = Locator(sbf).evaluate(U8, xq)
    ref8 = np.stack([sbf.interpolate(U8[:, c]).value.reshape(-1) for c in range(3)], -1)
    out["identical_mesh_max_abs_diff"] = float(np.abs(v8 - ref8).max())
    out["pass"] = bool(out["identical_mesh_max_abs_diff"] < 1e-10 and out["own_quadrature_max_abs_diff"] < 1e-10
                       and min(out["orders"]) > 2.0)
    log({k: v for k, v in out.items() if k != "interpolation_rows"})
    json.dump(out, open(os.path.join(HERE, "ls_compare_check.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["check"]:
        check()
