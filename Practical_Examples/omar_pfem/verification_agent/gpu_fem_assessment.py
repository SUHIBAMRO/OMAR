"""Assessment of available FEM implementations for 2D static hyperelasticity (30 Nov 2026,
Professor Rabczuk's reply of 30 Nov, step 1: "identify and benchmark our best available GPU-native
FEM implementation ... element choice, refinement and different solvers ... critically assess
these alternatives rather than develop everything from scratch").

Fairness by construction: every implementation solves the SAME problem on the SAME mesh with the
SAME loads and supports, all taken from this pipeline (geometry2d, gmsh P2 meshes); every solution
is post-processed by the SAME code (strain energy with a 6th-order rule, point displacements) and
compared with the numerically verified reference of the problem. Only the solve differs.

    python -m omar_pfem.verification_agent.gpu_fem_assessment capability
    python -m omar_pfem.verification_agent.gpu_fem_assessment run --device cpu --levels 4 8 16
    python -m omar_pfem.verification_agent.gpu_fem_assessment run --device cuda --levels ...  (cluster)
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gpu_fem_runs")
PROBLEMS = {"nh_plate_hole_pe": "nh_plate_hole_pe",      # 2D plane-strain compressible neo-Hookean
            "plate_le": "OA_W4404468356"}                 # the KINN plate: linear elastic plane stress
PROBLEM = "nh_plate_hole_pe"


# ------------------------------------------------------------------ problem data -----------
def problem(name=None):
    from omar_pfem.verification_agent import geometry2d as G2
    run = json.load(open(os.path.join(HERE, "autonomous_runs", PROBLEMS[name or PROBLEM], "run.json")))
    d = {k: v for k, v in run["description"].items() if k != "assumed"}
    ref = {q: {"value": e["limit"], "U_rel": e["U"]} for q, e in run["certified_info"].items()}
    return G2.make(d), ref


def level(prob, n, plan=None, straight=False):
    """Mesh, P2 node numbering in torch-fem order, fixed DOFs and the consistent load vector.
    plan: an optional corner-grading plan of geometry2d (3 Dec, dataset platform).
    straight: midside nodes at the edge midpoints (exact for straight-edged domains); needed on
    strongly graded meshes, where the inverse isoparametric map of the facet quadrature fails."""
    import skfem as fem
    msh, el = prob.build_mesh(n, plan, "P2")
    if straight:                       # affine geometry: exact inverse map on tiny graded elements
        msh = fem.MeshTri(msh.p, msh.t)
    return _level_of_mesh(prob, msh, el)


def level_from_nodes(prob, nodes, elements, straight=False):
    """23 Dec (round PH): the same dict as level() for a STORED P2 mesh (nodes (Nn, 2), elements (ne, 6) in the
    order written by level()), without calling gmsh. Vertices must come first in the node list. straight=True
    rebuilds the affine mesh from the vertices (as level() does for graded straight-edged domains), otherwise the
    quadratic mesh from all nodes. The caller checks that the returned nodes and elements equal the stored ones."""
    import skfem as fem
    e = np.asarray(elements)
    nv = int(e[:, :3].max()) + 1
    if not np.array_equal(np.unique(e[:, :3]), np.arange(nv)):
        raise RuntimeError("stored mesh: vertices are not the first nodes")
    if straight:
        msh = fem.MeshTri(np.ascontiguousarray(nodes[:nv].T), np.ascontiguousarray(e[:, :3].T))
    else:
        msh = fem.MeshTri2(np.ascontiguousarray(nodes.T), np.ascontiguousarray(e.T))
    return _level_of_mesh(prob, msh, fem.ElementTriP2())


def _level_of_mesh(prob, msh, el):
    """P2 node numbering in torch-fem order, fixed DOFs and the consistent load vector of a skfem mesh."""
    import skfem as fem
    bs = fem.Basis(msh, el)
    bv = fem.Basis(msh, fem.ElementVector(el), intorder=6)
    nodes = bs.doflocs.T.copy()                                  # (Nn, 2)
    # skfem local P2 order: 3 vertices, then edges (0,1), (1,2), (0,2) = torch-fem Tria2 order
    elems = bs.element_dofs.T.copy()                             # (ne, 6)
    mid = nodes[elems[:, 3:]]
    vert = nodes[elems[:, :3]]
    exp = 0.5 * (vert[:, [0, 1, 2]] + vert[:, [1, 2, 0]])
    straight = np.abs(mid - exp).max(axis=2) < 1e-9 * prob.a
    # 20 Dec: a midside node off the straight midpoint must be a boundary node (on a curved hole edge) with a
    # bulge below half the edge length; interior nodes must be exact. The earlier test (>= 90% of the elements
    # straight) rejected correctly ordered coarse meshes of two-hole classes (89% at level 2: X030, X078, X082,
    # X084 of round M2), which therefore had no coarse-FEM QoIs.
    bnd = np.zeros(bs.N, bool)
    bnd[bs.get_dofs(msh.boundary_facets()).all()] = True
    elen = np.linalg.norm(vert[:, [1, 2, 0]] - vert[:, [0, 1, 2]], axis=2)
    dev = np.linalg.norm(mid - exp, axis=2) / elen
    bad = ~straight & (~bnd[elems[:, 3:]] | (dev >= 0.5))
    if bad.any():
        raise RuntimeError("P2 node order does not match torch-fem Tria2")
    # vector DOF of (scalar node, component)
    vmap = np.zeros((bs.N, 2), int)
    for i in range(6):
        vmap[bs.element_dofs[i], 0] = bv.element_dofs[2 * i]
        vmap[bs.element_dofs[i], 1] = bv.element_dofs[2 * i + 1]
    D, fext = dirichlet_and_load(prob, msh, bv)
    fixed = np.zeros((bs.N, 2), bool)
    fixed.flat[np.isin(vmap.ravel(), D).nonzero()[0]] = True
    forces = fext[vmap]
    return {"msh": msh, "bv": bv, "nodes": nodes, "elements": elems, "vmap": vmap, "D": D,
            "fext": fext, "fixed": fixed, "forces": forces, "n_dof": int(bv.N)}


def dirichlet_and_load(prob, msh, b):
    """The same supports and dead tractions as pipeline2d_nh._solve (full load)."""
    import skfem as fem
    mid = msh.p[:, msh.facets].mean(axis=1) / prob.a
    bf = msh.boundary_facets()
    used = np.zeros(bf.size, bool)
    D, f = [], np.zeros(b.N)
    for bc in prob.desc["bcs"]:
        seg = [[c / prob.a for c in p] for p in bc.get("segment", [[0, 0], [1, 0]])]
        m = prob.facet_mask(mid, bf, bc)
        sel = bf[m & ~used]
        used |= m
        if sel.size == 0:
            continue
        if bc["type"] == "clamped":
            D.append(b.get_dofs(facets=sel).all())
        elif bc["type"] == "symmetry":
            vertical = abs(seg[0][0] - seg[1][0]) < 1e-12
            D.append(b.get_dofs(facets=sel).all("u^1" if vertical else "u^2"))
        else:
            tx, ty = bc["t"]
            fb = fem.FacetBasis(msh, b.elem, intorder=6, facets=sel)
            f += fem.asm(fem.LinearForm(lambda v, w, tx=tx, ty=ty: tx * v.value[0] + ty * v.value[1]), fb)
    return np.unique(np.concatenate(D)), f


def is_linear(prob):
    return getattr(prob, "material", "linear_elastic") == "linear_elastic"      # 20 Dec: MR/AB are hyperelastic


def lame(prob):
    E, nu = prob.desc["E"], prob.desc["nu"]
    mu = E / (2 * (1 + nu))
    lam = E * nu / (1 - nu ** 2) if prob.desc.get("plane", "strain") == "stress" else E * nu / ((1 + nu) * (1 - 2 * nu))
    return lam, mu


def qois(prob, L, u):
    """Post-processing shared by all implementations: strain energy and point values."""
    from omar_pfem.verification_agent.pipeline2d_nh import _kin
    b = L["bv"]
    Uf = b.interpolate(u)
    if is_linear(prob):
        lam, mu = lame(prob)
        g = Uf.grad
        eps = 0.5 * (g + np.einsum("ij...->ji...", g))
        tr = eps[0, 0] + eps[1, 1]
        W = 0.5 * lam * tr ** 2 + mu * (eps ** 2).sum((0, 1))
        out = {"strain_energy": float((W * b.dx).sum())}
        out.update(prob.point_values(u, b, L["msh"]))
        return out
    mu, lam = prob.mu, prob.lame
    F, J, _ = _kin(Uf.grad)
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":            # 20 Dec: MR/AB (materials2d)
        from omar_pfem.verification_agent.materials2d import material_of
        W = material_of(prob).W(F)
    else:
        C11 = F[0, 0] ** 2 + F[1, 0] ** 2
        C22 = F[0, 1] ** 2 + F[1, 1] ** 2
        W = mu / 2 * (C11 + C22 + 1 - 3 - 2 * np.log(J)) + lam / 2 * np.log(J) ** 2
    out = {"strain_energy": float((W * b.dx).sum()), "min_detF": float(J.min())}
    out.update(prob.point_values(u, b, L["msh"]))
    return out


# ------------------------------------------------------------------ implementations --------
def solve_skfem_pardiso(prob, L, nsteps=4):
    """This project's CPU production solver (scikit-fem assembly, PARDISO direct, Newton)."""
    import pypardiso
    import skfem as fem
    from omar_pfem.verification_agent.pipeline2d_nh import _kin
    if is_linear(prob):
        from skfem.models.elasticity import linear_elasticity
        b, D = L["bv"], L["D"]
        t0 = time.perf_counter()
        K = fem.asm(linear_elasticity(*lame(prob)), b)
        u = fem.solve(*fem.condense(K, L["fext"], D=D), solver=lambda A, r: pypardiso.spsolve(A.tocsr(), r))
        return u, {"seconds": time.perf_counter() - t0, "newton_iterations": 1, "peak_mem_mb": None}
    b, mu, lam, D = L["bv"], prob.mu, prob.lame, L["D"]

    @fem.LinearForm
    def internal(v, w):
        F, J, Fit = _kin(w["U"].grad)
        return np.einsum("ij...,ij...->...", mu * (F - Fit) + lam * np.log(J) * Fit, v.grad)

    @fem.BilinearForm
    def tangent(du, v, w):
        F, J, Fit = _kin(w["U"].grad)
        lnJ = np.log(J)
        dF, gv = du.grad, v.grad
        return (mu * np.einsum("ij...,ij...->...", dF, gv)
                + (mu - lam * lnJ) * np.einsum("il...,kj...,kl...,ij...->...", Fit, Fit, dF, gv)
                + lam * np.einsum("ij...,ij...->...", Fit, gv) * np.einsum("kl...,kl...->...", Fit, dF))
    mat = None
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":            # 20 Dec: MR/AB (materials2d)
        from omar_pfem.verification_agent.materials2d import material_of
        mat = material_of(prob)

        # P and A evaluated once per Newton iteration and passed as fields (scikit-fem calls a form once per
        # pair of local basis functions; recomputing A there made Arruda-Boyce 30x slower)
        @fem.LinearForm
        def internal_q(v, w):
            return np.einsum("ij...,ij...->...", w["Pq"], v.grad)

        @fem.BilinearForm
        def tangent_q(du, v, w):
            return np.einsum("ijkl...,kl...,ij...->...", w["Aq"], du.grad, v.grad)
    t0 = time.perf_counter()
    u = np.zeros(b.N)
    its = 0
    for s in range(1, nsteps + 1):
        fext = L["fext"] * s / nsteps
        r0 = None
        # 21 Dec: a load step must converge (relative residual 1e-10, or a Newton update at round-off level, as in
        # pipeline2d_nh) with J > 0 at every iterate; otherwise RuntimeError, and the caller retries with more load
        # steps. Before, a load step that did not converge in 30 iterations was accepted silently: a diverged but
        # finite field passed the caller's finiteness check (found in round MA: Mooney-Rivlin pilots compared such a
        # field with a converged one and failed the refinement criterion). Every stored FE sample (4239: all train,
        # test and coarse-training splits) has J > 0; the only J <= 0 fields are interpolations of converged
        # references onto other meshes (test_M16/test_M64 of B, E, F), not solves.
        converged, last_du = False, np.inf
        for it in range(31):
            Uf = b.interpolate(u)
            Fq, Jq, _ = _kin(Uf.grad)
            if not np.all(Jq > 0):
                raise RuntimeError(f"J <= 0 in load step {s}/{nsteps}, Newton iteration {it}")
            if mat is None:
                R = fem.asm(internal, b, U=Uf) - fext
            else:
                R = fem.asm(internal_q, b, Pq=mat.P(Fq)) - fext
            R[D] = 0.0
            nr = float(np.linalg.norm(R))
            r0 = nr if r0 is None else r0
            if it > 0 and (nr <= 1e-10 * r0 or last_du <= 1e-12 * max(float(np.linalg.norm(u)), 1e-30)):
                converged = True
                break
            if it == 30 or not np.isfinite(nr):
                break
            K = fem.asm(tangent, b, U=Uf) if mat is None else fem.asm(tangent_q, b, Aq=mat.A(Fq))
            du = fem.solve(*fem.condense(K, -R, D=D), solver=lambda A, rhs: pypardiso.spsolve(A.tocsr(), rhs))
            u += du
            last_du = float(np.linalg.norm(du))
            its += 1
        if not converged:
            raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}: |R|/|R0| = {nr / max(r0, 1e-300):.1e}")
    return u, {"seconds": time.perf_counter() - t0, "newton_iterations": its, "peak_mem_mb": None}


def _psi_nh(F, params):
    import torch
    mu, lam = params[..., 0], params[..., 1]
    C = F.transpose(-1, -2) @ F
    J = torch.linalg.det(F)
    lnJ = torch.log(J)
    return 0.5 * mu * (torch.diagonal(C, dim1=-2, dim2=-1).sum(-1) - 3.0 - 2.0 * lnJ) + 0.5 * lam * lnJ ** 2


def _ccw_tria2(nodes, elems):
    """torch-fem needs counter-clockwise elements (3 Dec: the affine graded meshes of the dataset platform
    contain clockwise ones, and torch-fem failed with "Negative Jacobian" on every platform sample).
    Tria2 order v0, v1, v2, m01, m12, m20 -> reversed v0, v2, v1, m20, m12, m01."""
    v = nodes[elems[:, :3]]
    area = (v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1]) - (v[:, 2, 0] - v[:, 0, 0]) * (v[:, 1, 1] - v[:, 0, 1])
    out = elems.copy()
    out[area < 0] = elems[area < 0][:, [0, 2, 1, 5, 4, 3]]
    return out


def solve_torchfem(prob, L, device="cpu", method="direct", preconditioner=None, nsteps=4):
    """torch-fem (Planar, Tria2, HyperelasticPlaneStrain, its own Newton and linear solvers)."""
    import torch
    from torchfem import Planar
    from torchfem.materials import HyperelasticPlaneStrain
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        dev = torch.device(device)
        with torch.device(dev):
            if is_linear(prob):
                from torchfem.materials import IsotropicElasticityPlaneStrain, IsotropicElasticityPlaneStress
                cls = (IsotropicElasticityPlaneStress if prob.desc.get("plane", "strain") == "stress"
                       else IsotropicElasticityPlaneStrain)
                mat = cls(E=float(prob.desc["E"]), nu=float(prob.desc["nu"]))
                nsteps = 1
            else:
                mat = HyperelasticPlaneStrain(_psi_nh, [prob.mu, prob.lame])
            model = Planar(torch.tensor(L["nodes"]), torch.tensor(_ccw_tria2(L["nodes"], L["elements"])), mat)
            model.forces = torch.tensor(L["forces"])
            model.constraints = torch.tensor(L["fixed"])
            model.displacements = torch.zeros_like(model.forces)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            res = model.solve(increments=torch.linspace(0.0, 1.0, nsteps + 1), max_iter=30,
                              rtol=1e-10, atol=1e-14, method=method, preconditioner=preconditioner,
                              device=device)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.startswith("cuda") else None
        U = res[0].detach().cpu().numpy()
        U = U[-1] if U.ndim == 3 else U
    finally:
        torch.set_default_dtype(old)
    u = np.zeros(L["fext"].size)
    u[L["vmap"][:, 0]] = U[:, 0]
    u[L["vmap"][:, 1]] = U[:, 1]
    return u, {"seconds": sec, "peak_mem_mb": mem}


def solve_tensormesh(prob, L, device="cpu", nsteps=4, linear="scipy_lu"):
    """TensorMesh (tensormesh-fem 0.3): its mesh, quadrature and sparse assembly on the device; the
    residual is the autograd gradient of its neo-Hookean energy; the consistent tangent is assembled
    by an ElementAssembler written here (its own nonlinear driver forms a dense autograd Jacobian);
    Newton with a direct sparse solve (scipy SuperLU on the CPU; cupy LU on a GPU when available,
    as in TensorMesh's own linear elasticity solver)."""
    import meshio
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    import torch
    from tensormesh import Mesh
    from tensormesh.assemble import ElementAssembler, NeoHookeanModel
    dev = torch.device(device)
    mu, lam = float(prob.mu), float(prob.lame)

    if is_linear(prob):
        lam_l, mu_l = lame(prob)

        class LinTangent(ElementAssembler):
            def forward(self, gradu, gradv):
                I = torch.eye(2, dtype=gradu.dtype, device=gradu.device)
                A = (mu_l * torch.einsum("ik,JL->iJkL", I, I) + mu_l * torch.einsum("iL,Jk->iJkL", I, I)
                     + lam_l * torch.einsum("iJ,kL->iJkL", I, I))
                return torch.einsum("iJkL,J,L->ki", A, gradv, gradu)
        meshL = Mesh(meshio.Mesh(L["nodes"], [("triangle6", L["elements"])]), reorder=True).to(dev)
        Nn = L["nodes"].shape[0]
        fixed = torch.tensor(L["fixed"].reshape(-1), device=dev)
        free = (~fixed).nonzero().squeeze(1)
        f = torch.tensor(L["forces"].reshape(-1), dtype=torch.float64, device=dev)
        tg = LinTangent.from_mesh(meshL, quadrature_order=4)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        K = tg(meshL.points)
        u = _linear_solve(K.row.detach(), K.col.detach(), K.edata.detach(), Nn * 2, free, f, linear)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.startswith("cuda") else None
        U = u.detach().cpu().numpy().reshape(Nn, 2)
        out = np.zeros(L["fext"].size)
        out[L["vmap"][:, 0]] = U[:, 0]
        out[L["vmap"][:, 1]] = U[:, 1]
        return out, {"seconds": sec, "newton_iterations": 1, "peak_mem_mb": mem, "linear": linear}

    class NHTangent(ElementAssembler):
        def forward(self, gradu, gradv, graddisplacement):
            F = torch.eye(2, dtype=gradu.dtype, device=gradu.device) + graddisplacement
            Fi = torch.linalg.inv(F)
            lnJ = torch.log(torch.linalg.det(F))
            # K_ik = A_iJkL gradv_J gradu_L, A = d2 psi / dF dF (compressible neo-Hookean)
            I = torch.eye(2, dtype=gradu.dtype, device=gradu.device)
            A = (mu * torch.einsum("ik,JL->iJkL", I, I)
                 + (mu - lam * lnJ) * torch.einsum("Jk,Li->iJkL", Fi, Fi)
                 + lam * torch.einsum("Ji,Lk->iJkL", Fi, Fi))
            # TensorMesh's block convention is [k, i] for (gradu, gradv): checked against central
            # finite differences of its energy gradient (relative difference 6e-10; the [i, k]
            # block differs by 3%)
            return torch.einsum("iJkL,J,L->ki", A, gradv, gradu)

    pts = torch.tensor(L["nodes"], dtype=torch.float64)
    mesh = Mesh(meshio.Mesh(L["nodes"], [("triangle6", L["elements"])]), reorder=True).to(dev)
    energy = NeoHookeanModel.from_mesh(mesh, quadrature_order=4, E=prob.E, nu=prob.nu)
    tang = NHTangent.from_mesh(mesh, quadrature_order=4)
    Nn = L["nodes"].shape[0]
    fixed = torch.tensor(L["fixed"].reshape(-1), device=dev)
    free = (~fixed).nonzero().squeeze(1)
    fext = torch.tensor(L["forces"].reshape(-1), dtype=torch.float64, device=dev)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    u = torch.zeros(Nn * 2, dtype=torch.float64, device=dev)
    its = 0
    for s in range(1, nsteps + 1):
        fs = fext * s / nsteps
        r0 = None
        for it in range(30):
            uu = u.detach().reshape(Nn, 2).requires_grad_(True)
            E_ = energy.energy(uu)
            R = torch.autograd.grad(E_, uu)[0].reshape(-1) - fs
            R[fixed] = 0.0
            nr = float(torch.linalg.norm(R))
            r0 = nr if r0 is None else r0
            if it > 0 and nr <= 1e-10 * r0:
                break
            K = tang(mesh.points, point_data={"displacement": u.detach().reshape(Nn, 2)})
            du = _linear_solve(K.row.detach(), K.col.detach(), K.edata.detach(), Nn * 2, free,
                               -R.detach(), linear)
            u = u + du
            its += 1
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.startswith("cuda") else None
    U = u.detach().cpu().numpy().reshape(Nn, 2)
    out = np.zeros(L["fext"].size)
    out[L["vmap"][:, 0]] = U[:, 0]
    out[L["vmap"][:, 1]] = U[:, 1]
    return out, {"seconds": sec, "newton_iterations": its, "peak_mem_mb": mem, "linear": linear}


def _linear_solve(row, col, val, n, free, rhs, linear):
    """Solve K_ff du_f = rhs_f. linear: scipy_lu (CPU direct), cudss (GPU direct, torch-sla),
    pytorch_cg (torch-sla CG on the device of K)."""
    import torch
    dev = val.device
    mask = torch.zeros(n, dtype=torch.bool, device=dev)
    mask[free] = True
    keep = mask[row] & mask[col]
    idx = -torch.ones(n, dtype=torch.long, device=dev)
    idx[free] = torch.arange(free.numel(), device=dev)
    r, c, v = idx[row[keep]], idx[col[keep]], val[keep]
    m = free.numel()
    out = torch.zeros(n, dtype=val.dtype, device=dev)
    if linear == "scipy_lu":
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        A = sp.coo_matrix((v.cpu().numpy(), (r.cpu().numpy(), c.cpu().numpy())), shape=(m, m)).tocsc()
        out[free] = torch.tensor(spla.spsolve(A, rhs[free].cpu().numpy()), device=dev)
        return out
    from torch_sla import SparseTensor
    A = SparseTensor(v, r, c, (m, m))
    if linear == "cudss":
        out[free] = A.solve(rhs[free], backend="cudss", method="cholesky")
    elif linear == "pytorch_cg":
        out[free] = A.solve(rhs[free], backend="pytorch", method="cg", atol=1e-14, tol=1e-12,
                            maxiter=100000)
    else:
        raise ValueError(linear)
    return out


IMPLEMENTATIONS = {
    "skfem_pardiso_cpu": lambda prob, L, device: solve_skfem_pardiso(prob, L),
    "torchfem_direct": lambda prob, L, device: solve_torchfem(prob, L, device, "direct"),
    "torchfem_cg_jacobi": lambda prob, L, device: solve_torchfem(prob, L, device, "cg", "jacobi"),
    "torchfem_bicgstab_jacobi": lambda prob, L, device: solve_torchfem(prob, L, device, "bicgstab", "jacobi"),
    "tensormesh_newton_scipy_lu": lambda prob, L, device: solve_tensormesh(prob, L, device, linear="scipy_lu"),
    "tensormesh_newton_cudss": lambda prob, L, device: solve_tensormesh(prob, L, device, linear="cudss"),
    "tensormesh_newton_cg": lambda prob, L, device: solve_tensormesh(prob, L, device, linear="pytorch_cg"),
}


def solve_auto(prob, L, device="cuda"):
    """3 Dec: the implementation chosen by fem_selector for this material and size (the choice and its
    reason are returned in the metadata)."""
    import torch
    from omar_pfem.verification_agent import fem_selector as FS
    gpu = device.startswith("cuda") and torch.cuda.is_available()
    mat = "linear_elastic" if is_linear(prob) else "neo_hookean"
    ch = FS.choose(mat, L["n_dof"], gpu=gpu)
    u, meta = IMPLEMENTATIONS[ch["implementation"]](prob, L, device if gpu else "cpu")
    return u, dict(meta, selected=ch["implementation"], selection_reason=ch["reason"])


IMPLEMENTATIONS["auto"] = solve_auto


# ------------------------------------------------------------------ capability table -------
CAPABILITY = {
    "skfem_pardiso_cpu": {"general unstructured meshes": True, "quadratic elements": True,
                          "neo-Hookean plane strain": True, "Newton": True, "direct solver": True,
                          "GPU": False, "float64": True, "status": "runs (baseline, CPU)"},
    "torch-fem 0.14": {"general unstructured meshes": True, "quadratic elements": True,
                       "neo-Hookean plane strain": True, "Newton": True, "direct solver": True,
                       "GPU": True, "float64": True,
                       "status": "runs; assembled sparse tangent; Tria2 with a 3-point rule"},
    "TensorMesh (tensormesh-fem 0.3, torch-sla)": {
        "status": "to be assessed: the default nonlinear solve forms a DENSE autograd Jacobian "
                  "(found 2026-09); a sparse Jacobian would be needed for production sizes"},
    "own: gpu_fem_solver.py": {"general unstructured meshes": False, "GPU": True,
                               "status": "batched dense tangent for the structured B1/B2 grids of "
                                         "the first paper; not applicable to general meshes "
                                         "without porting"},
    "own: matrix_free_solver.py": {"general unstructured meshes": False, "GPU": True,
                                   "status": "matrix-free Newton-CG with geometric multigrid on the "
                                             "structured B1 grid; not applicable to general "
                                             "meshes without porting"},
}


def run(device="cpu", levels=(4, 8, 16), impls=None, log=print, name=None):
    name = name or PROBLEM
    prob, ref = problem(name)
    os.makedirs(OUT, exist_ok=True)
    rows = []
    # warm-up: one solve of every implementation on the coarsest mesh, not timed (imports, JIT,
    # CUDA context and kernels would otherwise be charged to the first level)
    Lw = level(prob, 4)
    for name in (impls or IMPLEMENTATIONS):
        try:
            IMPLEMENTATIONS[name](prob, Lw, device)
        except Exception:
            pass
    for n in levels:
        L = level(prob, n)
        for name in (impls or IMPLEMENTATIONS):
            if name == "skfem_pardiso_cpu" and device != "cpu" and impls is None:
                pass                                       # the baseline is always CPU
            try:
                u, meta = IMPLEMENTATIONS[name](prob, L, device)
                q = qois(prob, L, u)
                err = {k: abs(q[k] - ref[k]["value"]) / abs(ref[k]["value"]) for k in ref if k in q}
                rows.append({"impl": name, "device": device if name != "skfem_pardiso_cpu" else "cpu",
                             "n": n, "n_dof": L["n_dof"], **meta, **q, "rel_error": err})
                log(f"n={n:4d} dof={L['n_dof']:8d} {name:26s} {meta['seconds']:8.3f} s  "
                    + "  ".join(f"{k} {v:.2e}" for k, v in err.items()))
            except Exception as e:
                rows.append({"impl": name, "device": device, "n": n, "n_dof": L["n_dof"],
                             "failed": f"{type(e).__name__}: {e!s:.300}"})
                log(f"n={n:4d} {name:26s} FAILED {type(e).__name__}: {e!s:.150}")
    f = os.path.join(OUT, f"run_{name}_{device}_{'_'.join(map(str, levels))}.json")
    json.dump({"problem": name, "reference": ref, "rows": rows}, open(f, "w"), indent=1, default=float)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--impls", nargs="*")
    ap.add_argument("--problem", default=PROBLEM)
    a = ap.parse_args()
    if a.cmd == "capability":
        print(json.dumps(CAPABILITY, indent=1))
    else:
        run(a.device, a.levels, a.impls, name=a.problem)
