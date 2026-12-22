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
        if b.get("type") not in ("clamped", "symmetry", "traction", "rotation", "pressure"):
            err.append(f"unsupported condition {b.get('type')}")
        if b.get("type") == "rotation" and not all(k in b for k in ("axis", "center", "angle")):
            err.append("rotation needs axis, center and angle (degrees)")
        if b.get("type") == "pressure" and "p" not in b:
            err.append("pressure needs p")
        if b.get("type") == "symmetry" and "plane" not in b.get("select", {}):
            err.append("symmetry is supported on planes only")
    if desc.get("material", "linear_elastic") not in ("neo_hookean", "linear_elastic", "mooney_rivlin", "arruda_boyce"):
        err.append("material must be neo_hookean, mooney_rivlin, arruda_boyce or linear_elastic")   # 21 Dec: materials3d
    if float(desc.get("nu", 0.3)) > 0.49 and desc.get("formulation") != "mixed":
        err.append("nu > 0.49: displacement-only elements lock (use formulation 'mixed')")
    if desc.get("formulation") == "mixed" and desc.get("material", "neo_hookean") != "neo_hookean":
        err.append("formulation 'mixed' is implemented for neo-Hookean material only")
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

    def concave_edges(self, gmsh, samples=16):
        """Re-entrant (concave) edges (3 Dec): curves along which the body occupies more than half of
        a small circle around the edge, in the plane normal to it (interior dihedral angle > 180 deg).
        Tested at the curve's midpoint with gmsh's point-in-volume test; radius 1e-3 of the body size."""
        vols = [t for _, t in gmsh.model.getEntities(3)]
        out = []
        for _, c in gmsh.model.getEntities(1):
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            tm = 0.5 * (lo[0] + hi[0])
            m = np.array(gmsh.model.getValue(1, c, [tm]))
            d = np.array(gmsh.model.getDerivative(1, c, [tm]))
            if np.linalg.norm(d) == 0:
                continue
            d /= np.linalg.norm(d)
            a = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
            a /= np.linalg.norm(a)
            b = np.cross(d, a)
            r = 1e-3 * self.a
            ins = 0
            for k in range(samples):
                th = 2 * np.pi * (k + 0.5) / samples
                q = m + r * (np.cos(th) * a + np.sin(th) * b)
                ins += any(gmsh.model.isInside(3, v, list(q)) for v in vols)
            if ins > samples / 2 + 1:              # > 180 deg (a 270 deg edge gives 12 of 16)
                out.append(c)
        return sorted(out)

    def singular_edges(self, gmsh):
        """Curves where a clamped plane face meets a face that is not clamped (3 Dec): the edge
        singularities of a clamped base meeting free or loaded faces; and (3 Dec, G5) re-entrant
        edges, see concave_edges."""
        tol = 1e-6 * self.a
        planes = [b["select"]["plane"] for b in self.desc["bcs"] if b["type"] == "clamped" and "plane" in b["select"]]

        def clamped(s):
            bb = gmsh.model.getBoundingBox(2, s)
            return any(abs(bb[AX[ax]] - v) <= tol and abs(bb[AX[ax] + 3] - v) <= tol for ax, v in planes)
        cl = {s for _, s in gmsh.model.getEntities(2) if clamped(s)}
        curves = set()
        for s in cl:
            for _, c in gmsh.model.getBoundary([(2, s)], oriented=False):
                up, _ = gmsh.model.getAdjacencies(1, abs(c))
                if any(t not in cl for t in up):
                    curves.add(abs(c))
        self.concave = self.concave_edges(gmsh)
        return sorted(curves | set(self.concave))

    def build_mesh(self, n, grading=None, algorithm3d=None):
        """grading: None, or {"g": g} to grade toward the singular edges (G4).
        algorithm3d: gmsh 3D meshing algorithm (default Delaunay; 10 = HXT, 4 = Frontal) for an
        independent mesh family in the cross-check."""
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
            self.graded_edges = []
            fields = []
            # curved surfaces (cylinders, spheres): the self-similar size field of geometry2d near
            # holes, h (0.2 + d / (L / 2)) capped at h, so that curved features are resolved at every
            # level the same way (3 Dec; uniform h left about three elements on a quarter hole)
            curved = [t for _, t in gmsh.model.getEntities(2) if gmsh.model.getType(2, t) not in ("Plane",)]
            if curved:
                fc = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(fc, "SurfacesList", curved)
                gmsh.model.mesh.field.setNumber(fc, "Sampling", 60)
                fh = gmsh.model.mesh.field.add("MathEval")
                gmsh.model.mesh.field.setString(fh, "F", f"{h} * Min(1, 0.2 + F{fc} / {0.5 * self.a})")
                fields.append(fh)
            if grading:
                edges = self.singular_edges(gmsh)
                self.graded_edges = edges
                if edges:
                    g, R = float(grading["g"]), 0.25 * self.a
                    e = 1.0 - 1.0 / g
                    hmin = max(h * (h / self.a) ** (g - 1), 1e-6 * self.a)
                    fd = gmsh.model.mesh.field.add("Distance")
                    gmsh.model.mesh.field.setNumbers(fd, "CurvesList", edges)
                    gmsh.model.mesh.field.setNumber(fd, "Sampling", 100)
                    fm = gmsh.model.mesh.field.add("MathEval")
                    gmsh.model.mesh.field.setString(fm, "F", f"Max({hmin}, {h} * Min(1, (F{fd} / {R})^{e}))")
                    fields.append(fm)
            if fields:
                fmin = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fields)
                gmsh.model.mesh.field.setAsBackgroundMesh(fmin)
            if algorithm3d:
                gmsh.option.setNumber("Mesh.Algorithm3D", int(algorithm3d))
                gmsh.option.setNumber("Mesh.Algorithm", 6)        # Frontal-Delaunay surfaces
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

    def solve(self, n, mms=None, grading=None, algorithm3d=None, formulation=None):
        from omar_pfem.verification_agent.remedy_preregister import _relaxed_invF
        with _relaxed_invF():
            return self._solve(n, mms, grading, algorithm3d,
                               formulation or self.desc.get("formulation", "displacement"))

    def _solve(self, n, mms, grading=None, algorithm3d=None, formulation="displacement"):
        """formulation "mixed" (3 Dec, G6): Taylor-Hood P2/P1 two-field perturbed Lagrangian
        W = mu/2 (tr C - 3 - 2 ln J) + p ln J - p^2 / (2 lam), as mixed3d.py; for nu -> 0.5."""
        import pypardiso
        import scipy.sparse as spr
        from omar_pfem.verification_agent.geometry3d_nh import _kin3
        t0 = time.time()
        msh, el = self.build_mesh(n, grading, algorithm3d)
        mu, lam = self.mu, self.lame
        E3 = fem.ElementVector(el)
        io = 4
        b = fem.Basis(msh, E3, intorder=io)
        bs = fem.Basis(msh, el, intorder=io)
        mixed = formulation == "mixed"
        bp = fem.Basis(msh, fem.ElementTetP1(), intorder=io) if mixed else None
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
            elif t == "rotation" and mms is None:
                # 20 Dec (round Z3): prescribed finite rotation of the selected face by angle x load fraction about
                # an axis through a point, u = R (X - c) + c - X (all three components; e.g. the twisted cuboid)
                ax = np.asarray(bc["axis"], float)
                ax = ax / np.linalg.norm(ax)
                cen = np.asarray(bc["center"], float)
                for c in range(3):
                    d = b.get_dofs(facets=sel).all(comps[c])
                    D.append(d)

                    def rot(fr, d=d, c=c, ax=ax, cen=cen, th=np.deg2rad(float(bc["angle"]))):
                        Xd = dl[:, d] - cen[:, None]
                        a = fr * th
                        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                        Rm = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K       # Rodrigues
                        return (Rm @ Xd - Xd)[c]
                    dir_val.append((d, rot))
            elif t == "pressure" and mms is None:
                # 20 Dec (round Z3): dead pressure p on the reference surface: nominal traction -p N (N outward)
                pv = float(bc["p"])
                neu.append((fb_of(sel), lambda fr, w, pv=pv: tuple(-fr * pv * w.n[i] for i in range(3))))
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

        @fem.BilinearForm
        def kup_block(dp, v_, w):
            return dp * np.einsum("j...,j...->...", w["Fi"], v_.grad)

        @fem.LinearForm
        def rp_form(q, w):
            return w["RP"] * q

        Kpp = fem.asm(fem.BilinearForm(lambda dp, q, w: -dp * q / lam), bp) if mixed else None
        mat3 = None
        if self.material in ("mooney_rivlin", "arruda_boyce"):
            from omar_pfem.verification_agent.materials3d import Material3D
            mat3 = Material3D(self.material, mu, lam)

        def PA(grad, P=None):
            if P is not None:                               # mixed: p is an unknown field
                F, J, Fit = _kin3(grad)
                Pk = mu * (F - Fit) + P * Fit
                A = (mu * np.einsum("ik,jl->ijkl", I3, I3)[..., None, None]
                     + (mu - P) * np.einsum("il...,kj...->ijkl...", Fit, Fit))
                return Pk, A
            if linear:
                eps = 0.5 * (grad + np.einsum("ij...->ji...", grad))
                tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
                Pk = 2 * mu * eps + lam * tr * I3[:, :, None, None]
                A = (mu * (np.einsum("ik,jl->ijkl", I3, I3) + np.einsum("il,jk->ijkl", I3, I3))
                     + lam * np.einsum("ij,kl->ijkl", I3, I3))[..., None, None] * np.ones_like(grad[0, 0])
                return Pk, A
            if mat3 is not None:                            # 21 Dec: Mooney-Rivlin / Arruda-Boyce (materials3d)
                F = _kin3(grad)[0]
                return mat3.P(F), mat3.A(F)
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

        Np = bp.N if mixed else 0
        if getattr(self, "_setup_only", False):          # 21 Dec: the discrete problem for fem_fast3d (GPU)
            self.last_setup = {"msh": msh, "b": b, "D": D, "dir_val": dir_val, "external": external,
                               "material": getattr(self, "material", "neo_hookean"), "mu": mu, "lam": lam}
            return {"setup_only": True}

        def attempt(nsteps):
            u = np.zeros(b.N + Np)
            if mms is not None and nsteps == 1 and getattr(self, "mms_start", "zero") == "exact":   # 22 Dec, opt-in
                for i, idx in enumerate(split):
                    u[idx] = mms.u(b.doflocs[0, idx], b.doflocs[1, idx], b.doflocs[2, idx], 1.0)[i]
            hist = []
            for s in range(1, nsteps + 1):
                fr = s / nsteps
                for d, val in dir_val:
                    u[d] = val(fr)
                fext = external(fr)
                r0, prev, last_du = None, np.inf, np.inf
                for it in range(26):
                    Uf = b.interpolate(u[:b.N])
                    if not linear and not np.all(_kin3(Uf.grad)[1] > 0):
                        return None, hist + [[s, it, "J<=0"]]
                    Pq = np.asarray(bp.interpolate(u[b.N:]).value) if mixed else None
                    Pk, A = PA(Uf.grad, Pq)
                    R = asm_internal(Pk) - fext
                    R[D] = 0.0
                    if mixed:
                        _, Jq, Fitq = _kin3(Uf.grad)
                        Gq = mms.g(X[0], X[1], X[2], fr) if (mms is not None and hasattr(mms, "g")) else 0.0
                        R = np.concatenate([R, fem.asm(rp_form, bp, RP=np.log(Jq) - Gq - Pq / lam)])
                    nr = float(np.linalg.norm(R))
                    r0 = nr if r0 is None else r0
                    if it > 0 and (nr <= 1e-10 * max(r0, 1e-30) or last_du <= 1e-12 * max(float(np.linalg.norm(u)), 1e-30)
                                   or (nr <= 1e-8 * r0 and nr > 0.5 * prev)):
                        break
                    prev = nr
                    if it == 25:
                        return None, hist + [[s, it, "no convergence"]]
                    K = asm_tangent(A)
                    if mixed:
                        Kup = spr.vstack([fem.asm(kup_block, bp, bs, Fi=Fitq[i]) for i in range(3)]).tocsr()
                        Kup = Kup[np.argsort(perm)]                 # rows to the interleaved numbering
                        K = spr.bmat([[K, Kup], [Kup.T, Kpp]]).tocsr()
                    du = fem.solve(*fem.condense(K, -R, D=D), solver=lambda M, rhs: pypardiso.spsolve(M.tocsr(), rhs))
                    u += du
                    last_du = float(np.linalg.norm(du[:b.N]))
                    if linear:
                        break
                hist.append([s, it, nr])
            return u, hist

        nsteps, tried = (1 if linear else 4), []
        if mms is not None and getattr(self, "mms_start", "zero") == "exact":
            nsteps = 1                     # Newton at the full load from the exact field's interpolant
        while True:
            u, hist = attempt(nsteps)
            tried.append(nsteps)
            if u is not None or nsteps >= 64:
                break
            nsteps *= 2
        row = {"n": n, "h_nominal": self.a / n, "element": "P2 tetrahedra", "n_elem": int(msh.t.shape[1]),
               "grading": grading, "graded_edges": len(getattr(self, "graded_edges", [])),
               "n_dof": int(b.N + Np), "formulation": formulation, "load_steps": nsteps, "load_steps_tried": tried, "material": self.material}
        row["h"] = (self.volume / row["n_elem"]) ** (1 / 3)
        if u is None:
            row.update(failed=True, newton=hist[-3:], wall_clock_s=time.time() - t0)
            return row
        if mixed:
            p_nodal, u = u[b.N:], u[:b.N]
        self.last_solution = {"msh": msh, "b": b, "u": u}      # 20 Dec: kept for the 3D operator data (no_zoo3d)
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
            if mixed:                                       # the two-field energy at the solution
                P = np.asarray(bp.interpolate(p_nodal).value)
                W = mu / 2 * (np.einsum("ij...,ij...->...", F, F) - 3 - 2 * lnJ) + P * lnJ - P ** 2 / (2 * lam)
            elif mat3 is not None:
                W = mat3.W(F)
            else:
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


class MixedMMSBody:
    """POST HOC (3 Dec, after G6b failed): manufactured solution for the code-verification stage of
    the mixed formulation on a general body, with an independent bounded pressure and a constraint
    source g (mixed3d.Manufactured3D on the cube of side prob.a), in the call convention of
    General3D._solve."""

    def __init__(self, prob):
        from omar_pfem.verification_agent.mixed3d import Manufactured3D
        self.m = Manufactured3D(prob.mu, prob.lame, L=prob.a)

    def u(self, x, y, z, fr=1.0):
        return self.m.u(np.array([x, y, z]), fr)

    def grad(self, x, y, z):
        return self.m.grad(np.array([x, y, z]))

    def body(self, x, y, z, fr=1.0):
        return self.m.body(np.array([x, y, z]), fr)

    def traction(self, x, y, z, nx, ny, nz, fr=1.0):
        return self.m.traction(np.array([x, y, z]), np.array([nx, ny, nz]), fr)

    def g(self, x, y, z, fr=1.0):
        return self.m.g(np.array([x, y, z]), fr)

    def p(self, x, y, z, fr=1.0):
        return self.m.p(np.array([x, y, z]), fr)


def ManufacturedNH3D_for(prob):
    from omar_pfem.verification_agent.geometry3d_nh import ManufacturedNH3D
    return ManufacturedNH3D(_MMSProxy(prob))


def manufactured(prob):
    if prob.desc.get("formulation") == "mixed":           # post hoc (G6b), see MixedMMSBody
        return MixedMMSBody(prob)
    if getattr(prob, "material", "neo_hookean") in ("mooney_rivlin", "arruda_boyce"):    # 21 Dec: materials3d
        from omar_pfem.verification_agent.materials3d import ManufacturedMat3D
        return ManufacturedMat3D(_MMSProxy(prob), mat_prob=prob)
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


G5_DESC = next(a for a in json.load(open(os.path.join(HERE, "general3d_preregistration.json")))["amendments"]
               if a.get("name", "").startswith("G5"))["description"]


G6_DESC = dict(G2_DESC, name="g6_plate_hole_csg_nu4999_mixed", nu=0.4999, formulation="mixed")


def run_test(which, levels, log=print):
    if which in ("g6_code", "g6_code_posthoc"):          # G6b: code verification, reference body
        # g6_code ran with the compressible manufactured solution (refuted); g6_code_posthoc uses
        # MixedMMSBody (post hoc, bounded pressure)
        prob = General3D(dict(REF_DESC, nu=0.4999, formulation="mixed"))
        mms, rows = (manufactured(prob) if which == "g6_code_posthoc" else ManufacturedNH3D_for(prob)), []
        for n in levels:
            r = prob.solve(n, mms)
            rows.append(r)
            log(f"{which} n={n} dof={r['n_dof']} steps={r['load_steps']} L2={r.get('L2', float('nan')):.4e} "
                f"H1={r.get('H1', float('nan')):.4e} failed={r.get('failed', False)}")
            json.dump({"rows": rows}, open(os.path.join(HERE, f"general3d_{which}.json"), "w"), indent=1, default=float)
        return rows
    if which.startswith("g6"):
        prob = General3D(G6_DESC)
        form = "mixed" if which == "g6" else "displacement"
        rows = []
        for n in levels:
            r = prob.solve(n, None, None, None, form)
            rows.append(r)
            log(f"{which} n={n} dof={r['n_dof']} steps={r['load_steps']} {r.get('wall_clock_s', 0):.1f} s "
                f"strain_energy={r.get('strain_energy', float('nan')):.6g} u_right={r.get('u_right', float('nan')):.6g}")
            json.dump({"description": G6_DESC, "formulation": form, "rows": rows},
                      open(os.path.join(HERE, f"general3d_{which}.json"), "w"), indent=1, default=float)
        return rows
    desc = {"g1": G1_DESC, "g2": G2_DESC, "g3": G3_DESC, "g3b": G3B_DESC, "g4": G3_DESC, "g4_control": G3_DESC,
            "g5": G5_DESC, "g5_uniform": G5_DESC}[which]
    prob = General3D(desc)
    mms = manufactured(prob) if which == "g1" else None
    grading = {"g": 2.5} if which in ("g4", "g5") else None
    rows = []
    for n in levels:
        r = prob.solve(n, mms, grading)
        rows.append(r)
        log(f"{which} n={n} dof={r['n_dof']} {r.get('wall_clock_s', 0):.1f} s " +
            " ".join(f"{k}={r[k]:.6g}" for k in ("L2", "H1", "strain_energy", "u_right", "u_right_top", "min_detF") if k in r))
        out = os.path.join(HERE, f"general3d_{which}.json")
        json.dump({"description": desc, "rows": rows}, open(out, "w"), indent=1, default=float)
    return rows


# ------------------------------------------------------------------ verification pipeline -------
REF_DESC = {"name": "reference_body_3d", "dim": 3, "material": "neo_hookean", "E": 50.0, "nu": 0.3,
            "geometry": [{"op": "add", "shape": {"box": [0, 0, 0, 4, 3, 2]}},
                         {"op": "cut", "shape": {"cylinder": [2, 1.5, 0, 0, 0, 2, 0.6]}},
                         {"op": "cut", "shape": {"sphere": [4, 3, 2, 0.8]}}],
            "bcs": [{"select": {"plane": ["z", 0]}, "type": "clamped"},
                    {"select": {"plane": ["x", 0]}, "type": "symmetry"}],
            "points": {}}
MAX_DOF_3D = 450_000          # 15 GB machine: larger levels become cluster jobs (not run here)


def verify(desc, log, levels=(4, 6, 8, 12, 16), grading_g=2.5, mms_levels=(4, 8, 12)):
    """The stages of the autonomous loop for a general body (3 Dec):
    M  singular edges (clamped faces meeting other faces) -> graded meshes with g (efficiency rule);
    V  code verification: the manufactured neo-Hookean solution on the body itself, with its own
       supports (clamped -> exact displacement, all other faces -> exact traction): PASS if the
       orders between the two finest levels are L2 >= 2.5 and H1 >= 1.5;
    S  solution verification: the five-level check of the framework on every quantity (strain
       energy and point values), production family = Delaunay meshes;
    X  cross-check: the same check on an independent mesh family (HXT algorithm); a quantity is
       numerically verified only if both families pass with rate evidence and their limits agree
       within the two uncertainties (crosscheck.decide).
    Levels above MAX_DOF_3D unknowns are not run here (recorded as needing the cluster)."""
    from omar_pfem.verification_agent import gates, trees
    from omar_pfem.verification_agent.crosscheck import decide
    prob = General3D(desc)
    out = {"kind": "general 3D body", "levels": list(levels), "grading_g": grading_g}
    # M
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(prob.name)
        prob._build(gmsh)
        edges = prob.singular_edges(gmsh)
    finally:
        gmsh.finalize()
    grading = {"g": grading_g} if edges else None
    log.step("M", "code", "done", f"general body (CSG, {len(desc['geometry'])} operations), size {prob.a:g}, "
             f"volume {prob.volume:.6g}; singular edges (clamped faces meeting other faces): {len(edges)}"
             + (f"; graded toward them with g = {grading_g} (efficiency rule: g < 3 keeps the element "
                "count proportional to the unknowns)" if edges else "; uniform meshes"))
    # V. POST HOC rule (3 Dec, after the first pipeline run: the plate of thickness 1 had one or two
    # elements through the thickness at the code-verification levels, H1 order 1.38): the code is
    # verified on the body itself when its smallest extent is resolved by at least two elements at
    # the coarsest code-verification level; otherwise on the reference body REF_DESC, which uses the
    # same code paths (CSG with curved cuts, quadratic tetrahedra, clamped, symmetry and traction
    # conditions, neo-Hookean material). The same rule as R2 of the 2D loop.
    ext = prob.bbox[1] - prob.bbox[0]
    on_body = prob.a / mms_levels[0] <= float(ext.min()) / 2
    vprob = prob if on_body else General3D(dict(REF_DESC, material=desc.get("material", "neo_hookean"),
                                                   nu=desc.get("nu", REF_DESC["nu"]),
                                                   formulation=desc.get("formulation", "displacement")))
    vgrad = grading if on_body else None
    log.step("V", "code", "decided", ("code verification on the body itself" if on_body else
             f"code verification on the reference body (smallest extent {float(ext.min()):g} is not resolved "
             f"by two elements at level {mms_levels[0]}; post hoc rule of 3 Dec, as R2 in 2D)"))
    mms = manufactured(vprob)
    mrows = [vprob.solve(n, mms, vgrad) for n in mms_levels]
    import math
    o = lambda a, b, k: math.log(a[k] / b[k]) / math.log(a["h"] / b["h"])
    oL2, oH1 = o(mrows[-2], mrows[-1], "L2"), o(mrows[-2], mrows[-1], "H1")
    vstat = "PASS" if (oL2 >= 2.5 and oH1 >= 1.5) else "FAIL"
    log.step("V", "code", vstat, f"manufactured neo-Hookean solution on the body: L2 order {oL2:.2f}, "
             f"H1 order {oH1:.2f} (levels {list(mms_levels)}; criterion 2.5 / 1.5)")
    out["mms"] = {"rows": mrows, "orders": {"L2": oL2, "H1": oH1}, "verdict": vstat,
                  "on": "body" if on_body else "reference body"}
    if vstat != "PASS":
        return out
    # S and X
    fam = {}
    for key, alg in (("production", None), ("independent", 10)):
        rows = []
        for n in levels:
            r = prob.solve(n, None, grading, alg)
            if r.get("failed"):
                log.step("S", "code", "failed", f"{key} level {n}: Newton failed ({r.get('newton')})")
                break
            rows.append(r)
            if r["n_dof"] > MAX_DOF_3D:
                log.step("S", "code", "note", f"{key} level {n}: {r['n_dof']} unknowns; finer levels need the cluster")
                break
        fam[key] = rows
        log.step("S", "code", "done", f"{key} family ({'HXT' if alg else 'Delaunay'} meshes): levels "
                 f"{[r['n'] for r in rows]}, unknowns {[r['n_dof'] for r in rows]}")
    qois = ["strain_energy"] + list(desc.get("points", {}))

    def gate(rows, q):
        cp = trees.class_params("qoi_convergence_multilevel", trees.classify_qoi(q))
        rows = rows[-5:]
        g = gates.multilevel_convergence_gate([r["h"] for r in rows], [r[q] for r in rows],
                                              band_tol=cp["band_tol"], gci_tol=cp["gci_tol"], order_window=(0.5, 5))
        return {k: g.get(k) for k in ("verdict", "evidence", "fit_limit", "fit_order", "uncertainty_fine")}

    # experiment (as the loop's "finer level"): a family whose quantities lack rate evidence gets up
    # to two finer levels (1.5 and 2 times the finest), within MAX_DOF_3D
    for key, alg in (("production", None), ("independent", 10)):
        for extra in (int(levels[-1] * 1.5), 2 * levels[-1]):
            rows = fam[key]
            if len(rows) < 5 or rows[-1]["n_dof"] > MAX_DOF_3D / 3.4 or rows[-1]["n"] != levels[-1] and rows[-1]["n"] >= extra:
                break
            if all(gate(rows, q)["verdict"] == "PASS" and gate(rows, q)["evidence"] == "rate" for q in qois):
                break
            r = prob.solve(extra, None, grading, alg)
            if r.get("failed"):
                break
            rows.append(r)
            log.step("N", "code", "done", f"{key} family: finer level {extra} ({r['n_dof']} unknowns) because "
                     "a quantity had no rate evidence")
    verdicts, certified = {}, {}
    for q in qois:
        res = {}
        for key, rows in fam.items():
            res[key] = gate(rows, q) if len(rows) >= 5 else {"verdict": "INCONCLUSIVE", "reason": f"{len(rows)} levels"}
        p_, i_ = res["production"], res["independent"]
        final = "INCONCLUSIVE"
        if p_.get("verdict") == "PASS" and p_.get("evidence") == "rate":
            if i_.get("verdict") == "PASS" and i_.get("evidence") == "rate":
                sc = abs(p_["fit_limit"])
                st, gap = decide(p_["fit_limit"], p_["uncertainty_fine"], i_["fit_limit"], i_["uncertainty_fine"] * sc, sc)
                res["crosscheck"], res["gap_rel"] = st, gap
                if st == "cross_checked":
                    final = "CERTIFIED"
                    certified[q] = {"limit": p_["fit_limit"], "U": p_["uncertainty_fine"],
                                    "U_abs": abs(p_["fit_limit"] * p_["uncertainty_fine"]), "finest": fam["production"][-1][q]}
            else:
                res["crosscheck"] = "independent_unconverged"
        res["final"] = final
        verdicts[q] = res
        log.step("X", "code", final, f"{q}: production {p_.get('verdict')} ({p_.get('evidence')}, order "
                 f"{p_.get('fit_order')}), independent {i_.get('verdict')} ({i_.get('evidence')}); "
                 f"cross-check {res.get('crosscheck')}" + (f", limit {certified[q]['limit']:.6g} +- {certified[q]['U_abs']:.2g}"
                                                          if q in certified else ""))
    out.update(families={k: v for k, v in fam.items()}, verdicts=verdicts, certified_info=certified,
               final={"certified": sorted(certified), "open": sorted(set(qois) - set(certified))})
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    lv = [int(x) for x in sys.argv[2:]] or [2, 4, 8]
    run_test(sys.argv[1], lv)
