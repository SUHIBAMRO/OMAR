"""Newton with cuDSS and analysis reuse: a verbatim copy of omar_pfem/assembled_direct_solver.
_newton_cudss_reuse_analysis (11 Sep 2026), so that the verification agent's cluster bundles do not need
that module's import chain (torch_sla SparseTensor, tensormesh_comparison, matrix_free_solver), which
the bundle of 16 Dec did not contain (fem_fast job 3713708: every GPU solve failed on the import)."""
import torch


def _newton_cudss_reuse_analysis(residual_fn, jac_fn, u0, f_ext, tol, atol, max_iter,
                                  line_search=True, verbose=False, matrix_type="general",
                                  mem_debug=False):
    """Custom Newton loop, bypassing torch_sla's own SparseTensor.
    nonlinear_solve entirely for the linear-solve step -- added 2026-09-11
    after a real, GPU-measured finding (omar_pfem/profile_cudss_analysis_
    reuse.py): reading torch_sla's own installed source
    (NonlinearSolveFunction.forward) showed it calls spsolve(...) fresh on
    EVERY Newton iteration, and its own cuDSS backend does a brand-new
    handle + ANALYSIS + FACTORIZATION + SOLVE + destroy every single call.
    ANALYSIS (fill-reducing reordering) depends ONLY on the Jacobian's
    sparsity PATTERN, which build_sparse_jac_fn's own row/col template
    never changes within one Newton solve -- confirmed on CPU (identical
    CSR structure across different displacement fields) AND on real GPU
    hardware (Omar's own A100 run, N=401): ANALYSIS was 95.7% of one full
    solve's own time, and reusing it gave the SAME answer as redoing it
    (relative difference ~1e-14, floating-point noise) at up to ~3x
    speedup on just 3 calls -- growing towards roughly 22x per iteration
    once ANALYSIS's one-time cost is amortized over a full Newton solve's
    worth of iterations, not just 3.

    Mirrors torch_sla's own Newton+Armijo-line-search logic exactly
    (NonlinearSolveFunction.forward: same convergence test, same
    backtracking rule, same du = J^-1 @ (-F) sign convention) so behavior
    is otherwise identical to calling A.nonlinear_solve(...) -- the ONLY
    difference is the linear-solve step reuses cuDSS's own ANALYSIS
    across iterations instead of redoing it. CUDA/cuDSS only (no CPU
    fallback -- cuDSS itself has none); asserts the sparsity pattern
    really does stay fixed at every iteration rather than assuming it,
    and raises rather than silently returning a wrong answer if it ever
    doesn't.

    SECOND optimization, same idea one level up (2026-09-11, per Omar's
    own go-ahead "حسنها وخلينا نجرب"): jac_fn's raw (row, col) COO output
    has repeated entries (multiple elements contribute to the same global
    DOF pair) that torch.sparse_coo_tensor(...).coalesce() sorts and sums
    every single call -- but since that raw template is exactly as static
    across Newton iterations as the sparsity pattern ANALYSIS depends on
    (only the VALUES differ), the sort+group-by itself is just as
    reusable. Computed ONCE on the first iteration: a `scatter_idx` array
    (via torch.sort + torch.unique_consecutive on an integer-encoded
    row*n+col key) that maps each raw entry directly to its final
    coalesced slot; every later iteration then does a single `index_add_`
    instead of a full sort. Verified two ways before being trusted here:
    (1) offline on CPU across multiple real Jacobians with different
    displacement fields (both matrix_type settings) -- the fast scatter
    path matches torch.sparse_coo_tensor(...).coalesce()'s own real
    output to floating-point noise (~1e-13) at every iteration tested;
    (2) an in-function self-check on the FIRST iteration's own real
    coalesce() result, every time this function actually runs, which
    raises rather than silently trusting the shortcut if it doesn't
    match. `stats["t_coalesce_s"]` times this step separately (the
    one-time sort+groupby on iteration 0, the index_add_ on every
    iteration after) so the real end-to-end benefit is measurable, not
    assumed.

    A REAL MEMORY REGRESSION was found and fixed the first time this ran
    on GPU (Omar's own A100, 2026-09-11): peak memory rose 35-46% at
    N=1401 versus the pre-coalescing-reuse baseline, even though wall-
    clock barely moved (the coalescing sort turns out to be a small
    fraction of one solve's total time at production scale, unlike at
    tiny N where it was ~35% of one call). Root cause: several one-time
    setup tensors (the raw COO indices, the sort permutation, the
    self-check buffer, etc.) were left referenced by this function's own
    frame for the ENTIRE remaining solve, not just the first iteration
    that builds them -- Python scopes by function, not by if/else block,
    so an un-deleted name inside `if handle is None:` stays alive (and
    therefore un-freeable by the CUDA caching allocator) until the whole
    function returns. Fixed with explicit `del` statements right after
    these are no longer needed. NOT YET RE-VERIFIED ON GPU after this
    fix -- expected to bring peak memory back down close to the
    pre-coalescing-reuse numbers while keeping the (small) speed benefit,
    but that is a prediction, not yet a measurement.

    Returns (u, stats) where stats has n_newton_iters and phase-time
    totals (analysis/factorization/solve), for verifying the real
    end-to-end speedup this buys, not just the isolated-call number
    profile_cudss_analysis_reuse.py already measured.

    matrix_type="general" (default, unchanged): stores the FULL matrix
    (jac_fn's own output as-is), FULL view -- correct for ANY matrix,
    including the non-symmetric one build_sparse_jac_fn(symmetric_bc=
    False) (the default) produces. matrix_type="symmetric" (opt-in,
    2026-09-11): filters to the LOWER triangle (row >= col) only, matching
    cuDSS's own documented convention for symmetric storage (nvmath_
    backend.py's own mtype_map uses the same LOWER view for "symmetric").
    ONLY valid if jac_fn's own output is actually symmetric -- i.e. built
    with build_sparse_jac_fn(symmetric_bc=True) -- passing "symmetric"
    for a matrix that ISN'T (the default assembly) would silently drop
    real upper-triangle-only entries and return a wrong answer; this
    function does not itself check that, since it has no cheap way to
    (checking symmetry costs as much as a dense conversion) -- the
    caller (solve_assembled_direct) is responsible for pairing
    matrix_type="symmetric" with symmetric_bc=True, and the correctness
    check this whole feature is gated behind (_correctness_check_
    reuse_analysis) is what actually catches a mismatch here, not this
    docstring.

    mem_debug=False (default, zero overhead/output when off, so already-
    published 2D timings are unaffected): when True, prints torch.cuda.
    memory_allocated() at three points around the FIRST Newton iteration
    only (before jac_fn(u, None), right after it, and after the CSR+
    coalesce one-time setup) -- added 2026-10-11 to localize a real,
    unexplained ~38 GB jump seen on B3's hex8 path (solve_b3_assembled_
    direct passes this only for its own first load increment) that does
    not show up at all in the 2D Q4 path this function was originally
    measured with."""
    import time as _time

    import nvmath.bindings.cudss as cudss
    from torch_sla.backends.nvmath_backend import CUDA_R_32I, _DTYPE_MAP

    mtype_val, mview_val = (
        (cudss.MatrixType.SYMMETRIC.value, cudss.MatrixViewType.LOWER.value)
        if matrix_type == "symmetric" else
        (cudss.MatrixType.GENERAL.value, cudss.MatrixViewType.FULL.value))

    def F_eval(uu):
        return residual_fn(uu, None, f_ext)

    u = u0.clone()
    F = F_eval(u)
    f0 = float(torch.linalg.vector_norm(F))
    converged = False
    stats = {"n_newton_iters": 0, "t_analysis_s": 0.0, "t_factorization_s": 0.0, "t_solve_s": 0.0,
             "t_coalesce_s": 0.0}

    handle = config = data = A_desc = None
    cval_buf = crow0 = ccol0 = None
    value_type = None
    keep_mask = scatter_idx = row0 = col0 = None

    try:
        for it in range(max_iter):
            fnorm = float(torch.linalg.vector_norm(F))
            if verbose:
                print(f"  Newton iter {it}: ||F|| = {fnorm:.3e}")
            if fnorm < atol or (it > 0 and fnorm < tol * f0):
                converged = True
                break
            stats["n_newton_iters"] += 1

            if mem_debug and it == 0:
                print(f"      [mem_debug] before jac_fn(u,None) (iter 0): "
                      f"{torch.cuda.memory_allocated() / 1e6:.1f} MB")
            val, row, col, shape = jac_fn(u, None)
            if mem_debug and it == 0:
                print(f"      [mem_debug] after jac_fn(u,None), before CSR/coalesce "
                      f"setup (iter 0): {torch.cuda.memory_allocated() / 1e6:.1f} MB")
            m, n = shape

            if handle is None:
                # ---- One-time setup (first Newton iteration only) ----
                # jac_fn's own row/col template is static across every
                # iteration (build_sparse_jac_fn builds it once outside the
                # closure it returns) -- only VALUES change each call. So
                # both the symmetric filter mask AND the coalescing
                # sort/group-by torch.sparse_coo_tensor(...).coalesce()
                # performs are themselves static too, and repaying their
                # cost every iteration (as the first version of this
                # function did) is exactly the same class of waste
                # ANALYSIS-reuse already fixed for cuDSS's own reordering
                # -- just one level up, in how the COO triple is turned
                # into CSR values in the first place.
                torch.cuda.synchronize(); _tc0 = _time.time()
                row0, col0 = row, col  # raw (pre-filter) template, for the cheap
                                        # equality check every later iteration does
                if matrix_type == "symmetric":
                    keep_mask = row >= col
                    row_f, col_f, val_f = row[keep_mask], col[keep_mask], val[keep_mask]
                else:
                    row_f, col_f, val_f = row, col, val

                indices = torch.stack([row_f, col_f], dim=0)
                A_coo = torch.sparse_coo_tensor(indices, val_f, (m, n)).coalesce()
                A_csr = A_coo.to_sparse_csr()
                crow0 = A_csr.crow_indices().int()
                ccol0 = A_csr.col_indices().int()
                cval_buf = A_csr.values().clone()
                value_type = _DTYPE_MAP[cval_buf.dtype]

                # Precompute a reusable scatter map reproducing coalesce()'s
                # own sort+sum, so later iterations can skip it entirely:
                # key encodes (row, col) as one integer per raw entry;
                # sorting groups duplicates together; unique_consecutive
                # gives each final coalesced slot; scatter_idx[i] is which
                # slot the i-th RAW (pre-sort) entry lands in.
                key = row_f.to(torch.int64) * n + col_f.to(torch.int64)
                sorted_key, sort_perm = torch.sort(key)
                _, inverse_idx = torch.unique_consecutive(sorted_key, return_inverse=True)
                scatter_idx = torch.empty_like(inverse_idx)
                scatter_idx[sort_perm] = inverse_idx

                # Self-check against the real coalesce() result computed
                # just above, on this same first iteration -- if the
                # precomputed map doesn't reproduce it exactly, abort
                # rather than trust an unverified shortcut for every
                # remaining iteration.
                check_buf = torch.zeros_like(cval_buf).index_add(0, scatter_idx, val_f)
                if not torch.allclose(check_buf, cval_buf, rtol=1e-10, atol=1e-12):
                    raise RuntimeError(
                        "Coalescing scatter-map self-check failed: the precomputed "
                        "map does not reproduce torch.sparse_coo_tensor(...).coalesce()'s "
                        "own result -- aborting rather than trusting an unverified shortcut.")

                # Free every one-time setup scratch tensor explicitly instead
                # of leaving it referenced by this function's own frame for
                # the rest of the solve (a real regression found on GPU,
                # 2026-09-11: peak memory rose 35-46% after this optimization
                # was added, because Python does not scope by if/else block
                # -- these names would otherwise stay alive, and therefore
                # un-freeable by the CUDA caching allocator, until the whole
                # function returns, not just until this branch is done with
                # them). Only crow0/ccol0/cval_buf/keep_mask/scatter_idx/
                # row0/col0 are needed by later iterations; everything else
                # here was scratch for computing those.
                del key, sorted_key, sort_perm, inverse_idx, check_buf, A_coo, A_csr, indices
                del row_f, col_f, val_f
                # `val` (jac_fn's own raw, duplicate-entry return, same size
                # as row_template/col_template -- not a few-MB scratch
                # tensor) is NOT freed by the del above: for matrix_type=
                # "general" (the default, and what B3 uses), row_f/col_f/
                # val_f ARE row/col/val by direct assignment (no copy), so
                # `del val_f` only drops ITS OWN name -- `val` (bound
                # earlier, at `val, row, col, shape = jac_fn(u, None)`)
                # still references the exact same tensor and keeps it alive.
                # (row/col don't have this problem: row0/col0 must hold
                # those same objects for the rest of the solve regardless,
                # so no memory is actually recovered by also dropping the
                # `row`/`col` names.) By this point every use of `val` is
                # done -- cval_buf is an independent .clone(), not a view --
                # so it is always safe to drop, in both the general and
                # symmetric branches (where val[keep_mask] already made
                # val_f a separate copy and left the full `val` dangling
                # unused). A real, measured cost on B3's hex8 path: ~2.2 GB
                # at the 480,320-element ladder resolution (found 2026-10-11
                # chasing a cuDSS ALLOC_FAILED -- see PROJECT_STATUS.md).
                del val
                torch.cuda.synchronize(); stats["t_coalesce_s"] += _time.time() - _tc0

                if mem_debug:
                    print(f"      [mem_debug] after CSR+coalesce one-time setup, before "
                          f"cudss.create() (iter 0): {torch.cuda.memory_allocated() / 1e6:.1f} MB")

                handle = cudss.create()
                cudss.set_stream(handle, torch.cuda.current_stream().cuda_stream)
                config = cudss.config_create()
                data = cudss.data_create(handle)
                A_desc = cudss.matrix_create_csr(
                    m, n, cval_buf.numel(), crow0.data_ptr(), 0, ccol0.data_ptr(),
                    cval_buf.data_ptr(), CUDA_R_32I, value_type,
                    mtype_val, mview_val, cudss.IndexBase.ZERO.value)
                do_analysis = True
            else:
                if not (torch.equal(row, row0) and torch.equal(col, col0)):
                    raise RuntimeError(
                        "Jacobian sparsity pattern changed mid-solve -- the "
                        "analysis-reuse AND coalescing-scatter-map assumptions "
                        "both depend on it; aborting rather than silently "
                        "returning a wrong answer.")
                torch.cuda.synchronize(); _tc0 = _time.time()
                val_f = val[keep_mask] if keep_mask is not None else val
                cval_buf.zero_()
                cval_buf.index_add_(0, scatter_idx, val_f)
                torch.cuda.synchronize(); stats["t_coalesce_s"] += _time.time() - _tc0
                do_analysis = False

            neg_F = (-F).unsqueeze(0).contiguous()
            du_col = torch.zeros_like(neg_F)
            b_desc = cudss.matrix_create_dn(m, 1, m, neg_F.data_ptr(), value_type,
                                             cudss.Layout.COL_MAJOR.value)
            x_desc = cudss.matrix_create_dn(m, 1, m, du_col.data_ptr(), value_type,
                                             cudss.Layout.COL_MAJOR.value)

            torch.cuda.synchronize(); t0 = _time.time()
            if do_analysis:
                cudss.execute(handle, cudss.Phase.ANALYSIS.value, config, data, A_desc, x_desc,
                               b_desc)
            torch.cuda.synchronize(); t1 = _time.time()
            if mem_debug and it == 0:
                free_b, total_b = torch.cuda.mem_get_info()
                print(f"      [mem_debug] real device memory right before FACTORIZATION "
                      f"(iter 0): free={free_b / 1e9:.2f} GB / total={total_b / 1e9:.2f} GB "
                      f"(torch-tracked allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB) "
                      f"-- ANALYSIS's own cuDSS-internal buffers (not PyTorch-tracked) are "
                      f"already included in 'free' shrinking from 'total' by this point")
            cudss.execute(handle, cudss.Phase.FACTORIZATION.value, config, data, A_desc, x_desc,
                           b_desc)
            torch.cuda.synchronize(); t2 = _time.time()
            cudss.execute(handle, cudss.Phase.SOLVE.value, config, data, A_desc, x_desc, b_desc)
            torch.cuda.synchronize(); t3 = _time.time()
            stats["t_analysis_s"] += t1 - t0
            stats["t_factorization_s"] += t2 - t1
            stats["t_solve_s"] += t3 - t2

            du = du_col.squeeze(0).clone()
            cudss.matrix_destroy(x_desc)
            cudss.matrix_destroy(b_desc)

            if line_search:
                alpha = 1.0
                for _ in range(30):
                    Fn = F_eval(u + alpha * du)
                    if float(torch.linalg.vector_norm(Fn)) <= (1 - 1e-4 * alpha) * fnorm:
                        break
                    alpha *= 0.5
            else:
                alpha = 1.0
            u = u + alpha * du
            F = F_eval(u)
        else:
            fnorm = float(torch.linalg.vector_norm(F))

        if not converged and float(torch.linalg.vector_norm(F)) >= max(atol, tol * f0):
            import warnings
            warnings.warn(
                f"Newton (cuDSS analysis-reuse) did not converge in {max_iter} iters: "
                f"||F||={float(torch.linalg.vector_norm(F)):.3e}")
    finally:
        if A_desc is not None:
            cudss.matrix_destroy(A_desc)
        if data is not None:
            cudss.data_destroy(handle, data)
        if config is not None:
            cudss.config_destroy(config)
        if handle is not None:
            cudss.destroy(handle)

    return u, stats
