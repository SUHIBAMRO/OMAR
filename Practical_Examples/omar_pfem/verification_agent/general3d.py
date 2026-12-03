"""General 3D geometry and meshing (3 Dec 2026; reply of 30 Nov, point b: "robust general 3D geometry
and meshing ... compressible neo-Hookean elasticity"). Pre-registration general3d_preregistration.json.

A body is built by constructive solid geometry with gmsh's OpenCASCADE kernel and meshed with
quadratic tetrahedra (10 nodes):

  {"name", "dim": 3, "material": "neo_hookean" | "linear_elastic", "E", "nu",
   "geometry": [{"op": "add" | "cut" | "intersect",
                 "shape": {"box": [x, y, z, dx, dy, dz]}
                        | {"cylinder": [x, y, z, ax, ay, az, r]}       (base centre, axis vector)
                        | {"sphere": [x, y, z, r]}}, ...],
   "bcs": [{"select": {"plane": ["x" | "y" | "z", value]}
                    | {"cylinder": [x, y, z, ax, ay, az, r]} | {"sphere": [x, y, z, r]},
            "type": "clamped" | "symmetry" | "traction", "t": [tx, ty, tz]}],   (symmetry: planes only)
   "points": {"name": [x, y, z, "x" | "y" | "z"]}}                        (mesh vertices)

A boundary facet belongs to a selector when all its vertices lie on the surface (relative
tolerance 1e-6 of the body size); the first matching condition wins; the rest is traction-free.
Levels: uniform element size h = L / n (L the largest extent of the bounding box), so every level
is the same body refined by about 2 in each direction. The neo-Hookean solver (W = mu/2 (tr C - 3
- 2 ln J) + lam/2 (ln J)^2, dead loads, Newton with 4 load steps doubled up to 64 on failure or
J <= 0) is that of geometry3d_nh, assembled per component on the scalar basis.

Code verification: the manufactured neo-Hookean field of geometry3d_nh (peak Green-Lagrange
strain about 10%): clamped selectors get the exact displacement, every other boundary facet the
exact nominal traction.

    python -m omar_pfem.verification_agent.general3d g1 | g2 | g3
"""
import json
import os
import sys
import tempfile
import time

import numpy as np
import skfem as fem

HERE = os.path.dirname(os.path.abspath(__file__))
AX = {"x": 0, "y": 1, "z": 2}


def validate(desc):
    err = []
    if not desc.get("geometry") or desc["geometry"][0].get("op") != "add":
        err.append("the geometry must start with an 'add'")
    for g in desc.get("geometry", []):
        if g.get("op") not in ("add", "cut", "intersect"):
            err.append(f"unknown operation {g.get('op')}")
        if len(g.get("shape", {})) != 1 or next(iter(g["shape"])) not in ("box", "cylinder", "sphere"):
            err.append(f"unknown shape {g.get('shape')}")
    for b in desc.get("bcs", []):
        if b.get("type") not in ("clamped", "symmetry", "traction"):
            err.append(f"unsupported condition {b.get('type')}")
        if b.get("type") == "symmetry" and "plane" not in b.get("select", {}):
            err.append("symmetry is supported on planes only")
    if desc.get("material", "linear_elastic") not in ("neo_hookean", "linear_elastic"):
        err.append("material must be neo_hookean or linear_elastic")
    if float(desc.get("nu", 0.3)) > 0.49:
        err.append("nu > 0.49: displacement-only elements lock")
    return err


def _add_shape(occ, s):
    (k, v), = s.items()
    if k == "box":
        return occ.addBox(*v)
    if k == "cylinder":
        return occ.addCylinder(*v)
    return occ.addSphere(*v)


class General3D:
    def __init__(self, desc):
        errs = validate(desc)
        if errs:
            raise ValueError("; ".join(errs))
        self.desc, self.name = desc, desc["name"]
        self.material = desc.get("material", "linear_elastic")
        E, nu = float(desc["E"]), float(desc["nu"])
        self.mu, self.lame = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        self.bbox, self.volume = self._probe_geometry()
        self.a = float(max(self.bbox[1] - self.bbox[0]))

    def _build(self, gmsh):
        occ = gmsh.model.occ
        cur = None
        for g in self.desc["geometry"]:
            t = _add_shape(occ, g["shape"])
            if cur is None:
                cur = [(3, t)]
                continue
            if g["op"] == "add":
                cur, _ = occ.fuse(cur, [(3, t)])
            elif g["op"] == "cut":
                cur, _ = occ.cut(cur, [(3, t)])
            else:
                cur, _ = occ.intersect(cur, [(3, t)])
        occ.synchronize()
        return cur

    def _probe_geometry(self):
        import gmsh
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add(self.name)
            vols = self._build(gmsh)
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            V = 0.0
            for d, t in vols:
                b = gmsh.model.getBoundingBox(d, t)
                lo, hi = np.minimum(lo, b[:3]), np.maximum(hi, b[3:])
                V += gmsh.model.occ.getMass(d, t)
            return (lo, hi), V
        finally:
            gmsh.finalize()

    def build_mesh(self, n):
        import gmsh
        h = self.a / n
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add(self.name)
            self._build(gmsh)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
            gmsh.option.setNumber("Mesh.ElementOrder", 2)
            gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
            gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)
            gmsh.model.mesh.generate(3)
            fd, path = tempfile.mkstemp(suffix=".msh")
            os.close(fd)
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.write(path)
        finally:
            gmsh.finalize()
        try:
            msh = fem.Mesh.load(path)
        finally:
            os.remove(path)
        if not isinstance(msh, fem.MeshTet2):
            raise RuntimeError(f"gmsh did not return quadratic tetrahedra ({type(msh).__name__})")
        return msh, fem.ElementTetP2()

    def facet_sets(self, msh, bf):
        """For every condition, the boundary facets (indices into bf) it owns."""
        tol = 1e-6 * self.a
        P = msh.p[:, msh.facets[:, bf]]                         # (3, 3 vertices, nf)
        used = np.zeros(bf.size, bool)
        out = []
        for bc in self.desc["bcs"]:
            (k, v), = bc["select"].items()
            if k == "plane":
                on = np.all(np.abs(P[AX[v[0]]] - float(v[1])) <= tol, axis=0)
            elif k == "cylinder":
                c, ax, r = np.array(v[:3], float), np.array(v[3:6], float), float(v[6])
                ax = ax / np.linalg.norm(ax)
                d = P - c[:, None, None]
                along = np.einsum("i,ijk->jk", ax, d)
                rad = np.sqrt(np.maximum((d ** 2).sum(0) - along ** 2, 0))
                on = np.all(np.abs(rad - r) <= 1e-3 * r, axis=0)
            else:
                c, r = np.array(v[:3], float), float(v[3])
                on = np.all(np.abs(np.sqrt(((P - c[:, None, None]) ** 2).sum(0)) - r) <= 1e-3 * r, axis=0)
            m = on & ~used
            used |= m
            out.append(np.nonzero(m)[0])
        return out, ~used

    def solve(self, n, mms=None):
        from omar_pfem.verification_agent.remedy_preregister import _relaxed_invF
        with _relaxed_invF():
            return self._solve(n, mms)

    def _solve(self, n, mms):
        import pypardiso
        import scipy.sparse as spr
        from omar_pfem.verification_agent.geometry3d_nh import _kin3
        t0 = time.time()
        msh, el = self.build_mesh(n)
        mu, lam = self.mu, self.lame
        E3 = fem.ElementVector(el)
        io = 4
        b = fem.Basis(msh, E3, intorder=io)
        bs = fem.Basis(msh, el, intorder=io)
        X = b.global_coordinates().value
        bf = msh.boundary_facets()
        sets, free = self.facet_sets(msh, bf)
        comps, dl = ("u^1", "u^2", "u^3"), b.doflocs
        D, dir_val, neu = [], [], []

        def fb_of(sel):
            return fem.FacetBasis(msh, E3, intorder=io, facets=sel)

        for bc, idx in zip(self.desc["bcs"], sets):
            sel = bf[idx]
            if sel.size == 0:
                continue
            t = bc["type"]
            if t in ("clamped", "symmetry"):
                cs = (0, 1, 2) if t == "clamped" else (AX[bc["select"]["plane"][0]],)
                for c in cs:
                    d = b.get_dofs(facets=sel).all(comps[c])
                    D.append(d)
                    if mms is not None:
                        dir_val.append((d, lambda fr, d=d, c=c: mms.u(dl[0, d], dl[1, d], dl[2, d], fr)[c]))
                if t == "symmetry" and mms is not None:
                    c = cs[0]
                    neu.append((fb_of(sel), lambda fr, w, c=c: tuple(
                        0 * w.x[0] if i == c else mms.traction(*w.x, *w.n, fr)[i] for i in range(3))))
            elif mms is not None:
                neu.append((fb_of(sel), lambda fr, w: mms.traction(*w.x, *w.n, fr)))
            else:
                tv = list(bc["t"]) + [0.0] * (3 - len(bc["t"]))
                neu.append((fb_of(sel), lambda fr, w, tv=tv: tuple(fr * tv[i] + 0 * w.x[0] for i in range(3))))
        if mms is not None and free.any():
            neu.append((fb_of(bf[free]), lambda fr, w: mms.traction(*w.x, *w.n, fr)))
        D = np.unique(np.concatenate(D)) if D else np.array([], int)
        split = b.split_indices()
        perm = np.concatenate(split)
        I3 = np.eye(3)
        linear = self.material == "linear_elastic"

        @fem.BilinearForm
        def kblock(u_, v_, w):
            return np.einsum("jl...,l...,j...->...", w["Aik"], u_.grad, v_.grad)

        @fem.LinearForm
        def rblock(v_, w):
            return np.einsum("j...,j...->...", w["Pi"], v_.grad)

        def PA(grad):
            if linear:
                eps = 0.5 * (grad + np.einsum("ij...->ji...", grad))
                tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
                Pk = 2 * mu * eps + lam * tr * I3[:, :, None, None]
                A = (mu * (np.einsum("ik,jl->ijkl", I3, I3) + np.einsum("il,jk->ijkl", I3, I3))
                     + lam * np.einsum("ij,kl->ijkl", I3, I3))[..., None, None] * np.ones_like(grad[0, 0])
                return Pk, A
            F, J, Fit = _kin3(grad)
            lnJ = np.log(J)
            Pk = mu * (F - Fit) + lam * lnJ * Fit
            A = (mu * np.einsum("ik,jl->ijkl", I3, I3)[..., None, None]
                 + (mu - lam * lnJ) * np.einsum("il...,kj...->ijkl...", Fit, Fit)
                 + lam * np.einsum("ij...,kl...->ijkl...", Fit, Fit))
            return Pk, A

        def asm_internal(Pk):
            R = np.zeros(b.N)
            for i in range(3):
                R[split[i]] = fem.asm(rblock, bs, Pi=Pk[i])
            return R

        def asm_tangent(A):
            K = spr.bmat([[fem.asm(kblock, bs, Aik=A[i, :, k, :]) for k in range(3)] for i in range(3)]).tocoo()
            return spr.csr_matrix((K.data, (perm[K.row], perm[K.col])), shape=(b.N, b.N))

        def external(fr):
            f = np.zeros(b.N)
            if mms is not None:
                bb = mms.body(X[0], X[1], X[2], fr)
                f += fem.asm(fem.LinearForm(lambda v, w: sum(bb[i] * v.value[i] for i in range(3))), b)
            for fbas, tf in neu:
                f += fem.asm(fem.LinearForm(lambda v, w, tf=tf: sum(tf(fr, w)[i] * v.value[i] for i in range(3))), fbas)
            return f

        def attempt(nsteps):
            u = np.zeros(b.N)
            hist = []
            for s in range(1, nsteps + 1):
                fr = s / nsteps
                for d, val in dir_val:
                    u[d] = val(fr)
                fext = external(fr)
                r0, prev, last_du = None, np.inf, np.inf
                for it in range(26):
                    Uf = b.interpolate(u)
                    if not linear and not np.all(_kin3(Uf.grad)[1] > 0):
                        return None, hist + [[s, it, "J<=0"]]
                    Pk, A = PA(Uf.grad)
                    R = asm_internal(Pk) - fext
                    R[D] = 0.0
                    nr = float(np.linalg.norm(R))
                    r0 = nr if r0 is None else r0
                    if it > 0 and (nr <= 1e-10 * max(r0, 1e-30) or last_du <= 1e-12 * max(float(np.linalg.norm(u)), 1e-30)
                                   or (nr <= 1e-8 * r0 and nr > 0.5 * prev)):
                        break
                    prev = nr
                    if it == 25:
                        return None, hist + [[s, it, "no convergence"]]
                    K = asm_tangent(A)
                    du = fem.solve(*fem.condense(K, -R, D=D), solver=lambda M, rhs: pypardiso.spsolve(M.tocsr(), rhs))
                    u += du
                    last_du = float(np.linalg.norm(du))
                    if linear:
                        break
                hist.append([s, it, nr])
            return u, hist

        nsteps, tried = (1 if linear else 4), []
        while True:
            u, hist = attempt(nsteps)
            tried.append(nsteps)
            if u is not None or nsteps >= 64:
                break
            nsteps *= 2
        row = {"n": n, "h_nominal": self.a / n, "element": "P2 tetrahedra", "n_elem": int(msh.t.shape[1]),
               "n_dof": int(b.N), "load_steps": nsteps, "load_steps_tried": tried, "material": self.material}
        row["h"] = (self.volume / row["n_elem"]) ** (1 / 3)
        if u is None:
            row.update(failed=True, newton=hist[-3:], wall_clock_s=time.time() - t0)
            return row
        Uf = b.interpolate(u)
        if mms is not None:
            ue, ge = mms.u(X[0], X[1], X[2], 1.0), mms.grad(X[0], X[1], X[2])
            row["L2"] = float(np.sqrt((sum((Uf.value[i] - ue[i]) ** 2 for i in range(3)) * b.dx).sum()))
            row["H1"] = float(np.sqrt((sum((Uf.grad[i, j] - ge[i][j]) ** 2 for i in range(3) for j in range(3)) * b.dx).sum()))
            row["wall_clock_s"] = time.time() - t0
            return row
        if linear:
            eps = 0.5 * (Uf.grad + np.einsum("ij...->ji...", Uf.grad))
            W = mu * (eps ** 2).sum((0, 1)) + 0.5 * lam * (eps[0, 0] + eps[1, 1] + eps[2, 2]) ** 2
        else:
            F, J, _ = _kin3(Uf.grad)
            lnJ = np.log(J)
            W = mu / 2 * (np.einsum("ij...,ij...->...", F, F) - 3 - 2 * lnJ) + lam / 2 * lnJ ** 2
            row["min_detF"] = float(J.min())
        row["strain_energy"] = float((W * b.dx).sum())
        for name, (px, py, pz, comp) in self.desc.get("points", {}).items():
            idx = split["xyz".index(comp)]
            dd = np.linalg.norm(b.doflocs[:, idx].T - [px, py, pz], axis=1)
            j = int(np.argmin(dd))
            if dd[j] > 1e-6 * self.a:
                raise ValueError(f"{name} is not a mesh node")
            row[name] = float(u[idx[j]])
        row["wall_clock_s"] = time.time() - t0
        return row


class _MMSProxy:
    """The attributes ManufacturedNH3D reads, for a general body (its bounding box)."""
    def __init__(self, prob):
        lo, hi = prob.bbox
        self.a, self.mu, self.lame = prob.a, prob.mu, prob.lame
        self.box = (lo[0] / prob.a, hi[0] / prob.a, lo[1] / prob.a, hi[1] / prob.a)
        self.T = float(hi[2])


def manufactured(prob):
    from omar_pfem.verification_agent.geometry3d_nh import ManufacturedNH3D
    return ManufacturedNH3D(_MMSProxy(prob))


# ------------------------------------------------------------------ the pre-registered tests -----
G1_DESC = {"name": "g1_mms_body", "dim": 3, "material": "neo_hookean", "E": 50.0, "nu": 0.3,
           "geometry": [{"op": "add", "shape": {"box": [0, 0, 0, 4, 3, 2]}},
                        {"op": "cut", "shape": {"cylinder": [2, 1.5, 0, 0, 0, 2, 0.6]}},
                        {"op": "cut", "shape": {"sphere": [4, 3, 2, 0.8]}}],
           "bcs": [{"select": {"plane": ["x", 0]}, "type": "clamped"},
                   {"select": {"plane": ["z", 0]}, "type": "clamped"}],
           "points": {}}
G2_DESC = {"name": "g2_plate_hole_csg", "dim": 3, "material": "neo_hookean", "E": 50.0, "nu": 0.3,
           "geometry": [{"op": "add", "shape": {"box": [0, 0, 0, 10, 10, 1]}},
                        {"op": "cut", "shape": {"cylinder": [0, 0, 0, 0, 0, 1, 1]}}],
           "bcs": [{"select": {"plane": ["x", 0]}, "type": "symmetry"},
                   {"select": {"plane": ["y", 0]}, "type": "symmetry"},
                   {"select": {"plane": ["z", 0]}, "type": "symmetry"},
                   {"select": {"plane": ["z", 1]}, "type": "symmetry"},
                   {"select": {"plane": ["x", 10]}, "type": "traction", "t": [1.0, 0.0, 0.0]}],
           "points": {"u_right": [10, 0, 0, "x"]}}
G3_DESC = {"name": "g3_block_spherical_cavity", "dim": 3, "material": "neo_hookean", "E": 50.0, "nu": 0.3,
           "geometry": [{"op": "add", "shape": {"box": [0, 0, 0, 10, 10, 4]}},
                        {"op": "cut", "shape": {"sphere": [0, 0, 2, 2]}}],
           "bcs": [{"select": {"plane": ["x", 0]}, "type": "symmetry"},
                   {"select": {"plane": ["y", 0]}, "type": "symmetry"},
                   {"select": {"plane": ["z", 0]}, "type": "clamped"},
                   {"select": {"plane": ["x", 10]}, "type": "traction", "t": [1.0, 0.0, 0.0]}],
           "points": {"u_right_top": [10, 0, 4, "x"]}}


# POST HOC (3 Dec, after G3 failed the five-level check): in G3 the cavity (centre z = 2, radius 2)
# touches the clamped base z = 0 in one point, a degenerate tangency of the test design; the variant
# has radius 1.5 (no contact with any face). Labelled post hoc; G3 stays refuted.
G3B_DESC = dict(G3_DESC, name="g3b_block_spherical_cavity_r15_posthoc",
                geometry=[{"op": "add", "shape": {"box": [0, 0, 0, 10, 10, 4]}},
                          {"op": "cut", "shape": {"sphere": [0, 0, 2, 1.5]}}])


def run_test(which, levels, log=print):
    desc = {"g1": G1_DESC, "g2": G2_DESC, "g3": G3_DESC, "g3b": G3B_DESC}[which]
    prob = General3D(desc)
    mms = manufactured(prob) if which == "g1" else None
    rows = []
    for n in levels:
        r = prob.solve(n, mms)
        rows.append(r)
        log(f"{which} n={n} dof={r['n_dof']} {r.get('wall_clock_s', 0):.1f} s " +
            " ".join(f"{k}={r[k]:.6g}" for k in ("L2", "H1", "strain_energy", "u_right", "u_right_top", "min_detF") if k in r))
        out = os.path.join(HERE, f"general3d_{which}.json")
        json.dump({"description": desc, "rows": rows}, open(out, "w"), indent=1, default=float)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    lv = [int(x) for x in sys.argv[2:]] or [2, 4, 8]
    run_test(sys.argv[1], lv)
