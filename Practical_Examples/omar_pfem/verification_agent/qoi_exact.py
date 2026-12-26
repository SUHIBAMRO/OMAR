"""Exact evaluation of a coarse P2 FEM solution at arbitrary points (26 Dec 2026, round QA).

no_qoi.evaluate_fem takes the values of a coarse solution at the reference quadrature points from kinn._probe_vec
and the gradients by central differences with step DELTA * a = 1e-6 a. Near a singular corner of a graded reference
mesh the innermost reference elements are smaller than 1e-6 a, so a difference point x +- d can leave the coarse
domain (into a notch) or land in a cell whose polynomial is not the one of the cell containing x; _probe_vec then
extrapolates the nearest-centroid cell. Found in round ST (X2240_generated, first test sample, level 48 against 64):
10 quadrature points at the notch corner carried 97% of the squared stress error, the difference gradient was off by
up to 0.87 where the exact one is about 0.3, and stress_L2 fell from 3.24% to 0.56% with exact gradients at the 12
worst points.

Here every point is located in the cell whose curved (isoparametric P2) map contains it, by Newton's method on that
map, and the gradient is the exact one of the P2 field there: grad_x N = J^-T grad_xi N. A point that no cell
contains (between a reference arc and the coarse arc) is evaluated in the cell it is least outside of, and counted.
Nothing in no_qoi or kinn is changed.
"""
import numpy as np

TOL = 1e-10            # barycentric tolerance for "inside"


def _N(xi, et):
    l = 1 - xi - et
    return np.stack([l * (2 * l - 1), xi * (2 * xi - 1), et * (2 * et - 1), 4 * xi * l, 4 * xi * et, 4 * et * l])


def _dN(xi, et):
    l = 1 - xi - et
    return (np.stack([-(4 * l - 1), 4 * xi - 1, 0 * xi, 4 * (l - xi), 4 * et, -4 * et]),
            np.stack([-(4 * l - 1), 0 * xi, 4 * et - 1, -4 * xi, 4 * xi, 4 * (l - et)]))


def _newton(Xc, xq, xi=None, et=None, iters=30):
    """Local coordinates of points xq (2, M) in cells with node coordinates Xc (2, 6, M)."""
    if xi is None:
        A, B, r = Xc[:, 1] - Xc[:, 0], Xc[:, 2] - Xc[:, 0], xq - Xc[:, 0]
        dt = A[0] * B[1] - A[1] * B[0]
        xi = (r[0] * B[1] - r[1] * B[0]) / dt
        et = (A[0] * r[1] - A[1] * r[0]) / dt
    scale = np.abs(xq).max() + 1.0
    for _ in range(iters):
        x = np.einsum("dkm,km->dm", Xc, _N(xi, et))
        a, b = _dN(xi, et)
        J = np.stack([np.einsum("dkm,km->dm", Xc, a), np.einsum("dkm,km->dm", Xc, b)], 1)   # (2, 2, M)
        res = xq - x
        dJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        dxi = (J[1, 1] * res[0] - J[0, 1] * res[1]) / dJ
        det = (-J[1, 0] * res[0] + J[0, 0] * res[1]) / dJ
        xi, et = xi + dxi, et + det
        if np.abs(res).max() < 1e-14 * scale:
            break
    return xi, et


class Locator:
    """Point location and exact P2 evaluation on the mesh of a vector basis b (scikit-fem ElementVector(P2))."""

    def __init__(self, b):
        import matplotlib.tri as mtri
        import skfem as fem
        from scipy.spatial import cKDTree
        msh = b.mesh
        self.b = b
        bs = fem.Basis(msh, fem.ElementTriP2())
        self.ed = bs.element_dofs                                   # (6, nt) scalar dofs
        self.Xn = bs.doflocs                                        # (2, ndof)
        vmap = np.zeros((bs.N, 2), int)
        for i in range(6):
            vmap[bs.element_dofs[i], 0] = b.element_dofs[2 * i]
            vmap[bs.element_dofs[i], 1] = b.element_dofs[2 * i + 1]
        self.vmap = vmap
        self.finder = mtri.Triangulation(msh.p[0], msh.p[1], msh.t.T).get_trifinder()
        self.vtree = cKDTree(msh.p.T)
        nt = msh.t.shape[1]
        # vertex -> cells
        order = np.argsort(msh.t.ravel(), kind="stable")
        self.v2c_cells = (order % nt)
        self.v2c_ptr = np.searchsorted(msh.t.ravel()[order], np.arange(msh.p.shape[1] + 1))
        self.t = msh.t

    def _cells_near(self, x, k=4):
        _, vs = self.vtree.query(x, k=k)
        out = set()
        for v in np.atleast_1d(vs):
            out.update(self.v2c_cells[self.v2c_ptr[v]:self.v2c_ptr[v + 1]].tolist())
        # one ring further: cells touching any vertex of those cells
        more = set()
        for c in out:
            for v in self.t[:, c]:
                more.update(self.v2c_cells[self.v2c_ptr[v]:self.v2c_ptr[v + 1]].tolist())
        return np.array(sorted(out | more))

    def locate(self, xq):
        """xq (M, 2) -> cell (M,), local coordinates xi, et (M,), outside (M,) = -min barycentric (<= TOL inside)."""
        M = len(xq)
        cells = self.finder(xq[:, 0], xq[:, 1]).astype(int)
        miss = cells < 0
        if miss.any():
            from scipy.spatial import cKDTree
            cen = self.Xn[:, self.ed[:3]].mean(1).T
            cells[miss] = cKDTree(cen).query(xq[miss])[1]
        Xc = self.Xn[:, self.ed[:, cells]]
        xi, et = _newton(Xc, xq.T)
        outside = -np.minimum(np.minimum(xi, et), 1 - xi - et)
        bad = np.where(~(outside <= TOL) | ~np.isfinite(outside))[0]
        for i in bad:                                               # search the neighbourhood, keep the best cell
            cand = self._cells_near(xq[i])
            Xc = self.Xn[:, self.ed[:, cand]]
            x2 = np.repeat(xq[i][:, None], len(cand), 1)
            a, e = _newton(Xc, x2)
            o = -np.minimum(np.minimum(a, e), 1 - a - e)
            o = np.where(np.isfinite(o), o, np.inf)
            j = int(np.argmin(o))
            if o[j] < outside[i] or not np.isfinite(outside[i]):
                cells[i], xi[i], et[i], outside[i] = cand[j], a[j], e[j], o[j]
        return cells, xi, et, outside

    def evaluate(self, u, xq):
        """Values (2, M) and exact gradients (2, 2, M) [component, direction] of the P2 field u at xq (M, 2),
        and the location record."""
        cells, xi, et, outside = self.locate(xq)
        ed = self.ed[:, cells]                                      # (6, M)
        Xc = self.Xn[:, ed]                                         # (2, 6, M)
        U = np.stack([u[self.vmap[:, 0]], u[self.vmap[:, 1]]])[:, ed]   # (2, 6, M)
        Nv = _N(xi, et)
        a, b = _dN(xi, et)
        J = np.stack([np.einsum("dkm,km->dm", Xc, a), np.einsum("dkm,km->dm", Xc, b)], 1)  # J[d, k] = dx_d/dxi_k
        dJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        # grad_x N = J^-T grad_xi N
        Nx = (J[1, 1] * a - J[1, 0] * b) / dJ
        Ny = (-J[0, 1] * a + J[0, 0] * b) / dJ
        val = np.einsum("ckm,km->cm", U, Nv)
        G = np.stack([np.einsum("ckm,km->cm", U, Nx), np.einsum("ckm,km->cm", U, Ny)], 1)
        return val, G, {"cells": cells, "outside": outside}


def evaluate_fem_exact(ref, prob, lev_c, Uc):
    """no_qoi.evaluate_fem with exact values and gradients (same reference quantities, same compare())."""
    from omar_pfem.verification_agent import no_qoi as Q
    b = lev_c["bv"]
    X = ref.X.reshape(2, -1).T
    val, G, loc = Locator(b).evaluate(Uc, X)
    shp = ref.X.shape[1:]
    Ucf = b.interpolate(Uc)
    out = Q.compare(ref, val.reshape((2,) + shp), G.reshape((2, 2) + shp), Q.energy(prob, Ucf.grad, b.dx),
                    Q.reaction(prob, lev_c, Uc), prob.point_values(Uc, b, lev_c["msh"]))
    out["outside_fraction"] = float(np.mean(loc["outside"] > TOL))
    out["outside_max"] = float(np.max(loc["outside"]))
    return out
