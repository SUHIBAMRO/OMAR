"""Round R (19 Dec 2026): reproduction of TensorMesh's published batched-solve claim (reply of 5 Dec, point 3:
"reproduce performance claims").

The claim, as stated on https://docs.tensor-mesh.com/user_guide/batched_workflows.html on 19 Dec 2026: "On a
single RTX PRO 6000 the loop above produces 1024 Poisson solutions in roughly 34 ms ... about 30 us per problem,
dominated by the cuDSS triangular back-substitution"; on a 3014-node Poisson mesh the 2D-RHS solve reaches a
"225x" speedup over a loop of single solves at n_batch = 256 on the GPU; the CPU path saturates near 5e3
problems per second. (The survey of 16 Dec had recorded "1,000 solves in 0.51 s"; the page now states the
numbers above, which are what is tested here.)

The page's recipe: Mesh.gen_rectangle(chara_length=0.02), Laplace and mass matrices in float64, the boundary
condensed out, sources b = M f with f from PoissonMultiFrequency(a = 1024 random 8x8 coefficient sets),
u = K_.solve(b_). tensormesh-fem 0.3 (the version installed on the cluster) has no PoissonMultiFrequency, so f
is the same kind of field written out: f_k(x, y) = sum_ij a_kij sin(i pi x') sin(j pi y') on the normalised
coordinates. The solve does not depend on how f was made.

Measured separately (medians of 5 repetitions after a warm-up): assembly of K and M, condensation, the batched
solve for n_batch = 1, 16, 64, 256, 1024 (factorisation included, as K_.solve does it), and a loop of 256
single-RHS solves.

    python -m omar_pfem.verification_agent.tm_repro --device cuda
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(device="cuda", reps=5, chara_length=0.02):
    import torch
    from tensormesh import Condenser, LaplaceElementAssembler, MassElementAssembler, Mesh
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)

    def timed(fn):
        ts, out = [], None
        for r in range(reps + 1):                    # first call = warm-up
            sync()
            t0 = time.perf_counter()
            out = fn()
            sync()
            if r:
                ts.append(time.perf_counter() - t0)
        return out, float(np.median(ts)), [float(t) for t in ts]

    mesh = Mesh.gen_rectangle(chara_length=chara_length).to(device)
    (K, M), t_asm, _ = timed(lambda: (LaplaceElementAssembler.from_mesh(mesh)().double(),
                                      MassElementAssembler.from_mesh(mesh)().double()))
    condenser = Condenser(mesh.boundary_mask)
    (K_, _), t_cond, _ = timed(lambda: condenser(K, torch.zeros(mesh.n_points, dtype=torch.float64, device=device)))
    pts = mesh.points.double()
    lo, hi = pts.min(0).values, pts.max(0).values
    xy = (pts - lo) / (hi - lo)
    g = torch.Generator(device="cpu").manual_seed(0)
    a = (torch.rand(1024, 8, 8, generator=g, dtype=torch.float64) * 2 - 1).to(device)
    k = torch.arange(1, 9, dtype=torch.float64, device=device)
    sx, sy = torch.sin(np.pi * xy[:, :1] * k), torch.sin(np.pi * xy[:, 1:2] * k)       # (N, 8) each
    f = torch.einsum("nk,nl,bkl->bn", sx, sy, a)                                        # (1024, N)
    b = M @ f.T                                                                         # (N, 1024)
    res = {"device": device, "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
           "n_points": int(mesh.n_points), "n_inner_dof": int(K_.shape[0]), "chara_length": chara_length,
           "element": str(getattr(mesh, "element_type", getattr(mesh, "cell_type", "?"))),
           "assembly_s": t_asm, "condensation_s": t_cond, "batched": {}, "torch": torch.__version__}
    try:
        import tensormesh
        import torch_sla
        res["tensormesh"], res["torch_sla"] = tensormesh.__version__, getattr(torch_sla, "__version__", "?")
    except Exception:                                # noqa: BLE001
        pass
    ref = None
    for nb in (1, 16, 64, 256, 1024):
        b_ = condenser.condense_rhs(b[:, :nb])
        u_, t, ts = timed(lambda: K_.solve(b_))
        res["batched"][str(nb)] = {"seconds": t, "per_problem_us": 1e6 * t / nb, "all": ts}
        if nb == 1024:
            ref = u_
            r = (K_ @ u_ - b_)
            res["relative_residual_1024"] = float(r.norm() / b_.norm())
    b256 = condenser.condense_rhs(b[:, :256])
    cols = [b256[:, j].contiguous() for j in range(256)]
    _, t_loop, ts_loop = timed(lambda: [K_.solve(c) for c in cols])
    res["loop_256_s"] = t_loop
    res["speedup_256"] = t_loop / res["batched"]["256"]["seconds"]
    res["problems_per_second_1024"] = 1024 / res["batched"]["1024"]["seconds"]
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    out = {}
    path = os.path.join(HERE, "tm_repro_result.json")
    for dev in ([a.device, "cpu"] if a.device != "cpu" else ["cpu"]):
        out[dev] = run(dev, a.reps)
        json.dump(out, open(path, "w"), indent=1)
        r = out[dev]
        print(f"RESULT {dev} {r['gpu']}: {r['n_points']} points, {r['n_inner_dof']} inner DOFs; assembly {r['assembly_s']:.3f}s; "
              f"1024 solves {r['batched']['1024']['seconds'] * 1e3:.1f} ms ({r['batched']['1024']['per_problem_us']:.0f} us each, "
              f"{r['problems_per_second_1024']:.0f}/s); loop of 256 {r['loop_256_s']:.3f}s, speedup {r['speedup_256']:.0f}x; "
              f"residual {r['relative_residual_1024']:.1e}", flush=True)
