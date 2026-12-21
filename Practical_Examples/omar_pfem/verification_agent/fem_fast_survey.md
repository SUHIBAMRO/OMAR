# GPU-native FEM for 2D hyperelasticity: survey of 16 Dec 2026

The survey combines a web search of 16 Dec 2026 with the project's own implementations. Each entry gives the published performance claim, what the claim covers, and whether it can run on the TU Ilmenau cluster. The cluster has no internet, so packages only arrive as uploaded wheels; there is no compiler toolchain for CUDA libraries in the user environment.

| Implementation | Approach | Published claim (scope) | Runs on the cluster? | Status in this study |
| --- | --- | --- | --- | --- |
| torch-fem (Meyer) | PyTorch, assembled sparse tangent, autograd material | GPU solid mechanics incl. large-deformation hyperelasticity; no general timing claim ([docs](https://meyer-nils.github.io/torch-fem/)) | yes (installed) | benchmarked 1-5 Dec and in round F |
| TensorMesh (CAMLab, ETH) | PyTorch, sparse assembly, cuDSS through torch-sla | batched workflows: 1,024 Poisson solves in about 34 ms on one RTX PRO 6000, 225 times faster than a loop of single solves (page as of 19 Dec; the survey of 16 Dec had recorded "1,000 solves in 0.51 s"), factorisation reused across right-hand sides ([docs](https://docs.tensor-mesh.com/user_guide/batched_workflows.html)); linear, same matrix | yes (wheels of 1 Dec) | benchmarked; its batching needs one matrix, while the platform's samples all have different meshes |
| own: assembled direct solver (11 Sep) | sparse tangent, cuDSS with analysis reuse, static scatter map | analysis was 96% of one solve; reuse gives up to about 22 times per Newton iteration (own measurement, B1, A100) | yes | carried over to general P2 meshes as `fem_fast.py` |
| own: matrix-free Newton-CG + multigrid (first paper) | matrix-free | structured B1 grids only | yes | not applicable to the platform's unstructured meshes |
| NVIDIA Warp (`warp.fem`) | Python kernels JIT-compiled to CUDA | 2D Neo-Hookean mixed-elasticity example with Newton + CG ([example](https://github.com/NVIDIA/warp/blob/main/warp/examples/fem/example_mixed_elasticity.py)); no published timing | yes (Warp 1.4.2 wheel; 1.6.2 needs GLIBC 2.29) | benchmarked in round W (20 Dec): agrees with cuDSS to 8.5e-7, 1.7-2.7 times slower at level 8 on 8/8 classes, faster at level 32 on 1/7 |
| JAX-FEM | JAX, automatic differentiation | 7.7 M DOF linear elasticity in 523 s on a Quadro RTX 8000 against 4,769 s for Abaqus (MPI, other machine); hyperelasticity validated against FEniCSx, not timed ([arXiv 2212.00964](https://arxiv.org/html/2212.00964)) | difficult: jax CUDA wheels (about 0.5-1 GB) | assessed, not run |
| MFEM (partial assembly) | matrix-free / partial assembly, CUDA/HIP | linear elasticity PA kernels 7-83 times, end-to-end 3.6-16.8 times, on CPU ([ACM](https://dl.acm.org/doi/10.1145/3844725)); no GPU hyperelasticity timing | needs a CUDA build | assessed, not run |
| libCEED / Ratel + PETSc | matrix-free high order, p-multigrid + AMG | order-of-magnitude efficiency gains for large hyperelastic models on NVIDIA and AMD GPUs ([arXiv 2204.01722](https://arxiv.org/html/2204.01722v3)) | needs a CUDA build of PETSc | assessed, not run; designed for millions of DOF, the platform problems have 140 to 2,800 unknowns at levels 2 to 8 |
| cuda-dolfinx (FEniCSx) | CUDA assembly + CUDA PETSc | demonstrations, no consistent benchmark ([GitHub](https://github.com/bpachev/cuda-dolfinx/)) | needs DOLFINx 0.10 + CUDA PETSc builds | assessed, not run |
| deal.II matrix-free (Kokkos) | matrix-free | 53 M DOF Stokes in 9-10 s (RTX 6000, H100) ([preprint](https://dealii.org/deal98-preprint.pdf)); not elasticity | needs a build | assessed, not run |
| cuDSS (solver) | GPU sparse direct | engineering matrices: factorisation 5.9 times and solve 151 times faster than MKL, geometric means on a B200 ([NVIDIA](https://developer.nvidia.com/blog/accelerating-direct-sparse-solvers-for-computational-engineering-with-nvidia-cudss-1-0/)) | yes (through torch-sla / nvmath) | used |
| AmgX (solver) | GPU algebraic multigrid | case-dependent; for one FE system plain CG was fastest ([issue 303](https://github.com/NVIDIA/AMGX/issues/303)) | needs a build | assessed, not run; direct solvers win at these sizes |

## What follows for the platform problems

The platform problems are small: 140 to 2,800 unknowns at levels 2 to 8, where FEM matches most neural operators (corrected 19 Dec; an earlier version said 2 to 25 thousand). At this size the cost is dominated by per-call overhead (Python, kernel launches, the analysis phase of the direct solver), not by floating-point work. The large-scale matrix-free libraries (MFEM, libCEED/Ratel, deal.II) target millions of unknowns and need builds the cluster cannot provide.

The improvements that matter at this size are therefore those of `fem_fast.py`:

1. Geometry is computed once per mesh.
2. The tangent is in closed form.
3. The scatter map is static.
4. The cuDSS analysis is reused.
5. Samples are batched block-diagonally, so one factorisation serves many small problems.
6. Newton runs from the full load with a line search.

TensorMesh's published batching reuses one factorisation for many right-hand sides on a single mesh. It does not apply when every sample has its own mesh, which is the case on the platform.

Reproduced claims:

- **Analysis reuse:** cuDSS analysis is a large share of one solve and reusing it pays (11 Sep). The phase times are recorded in round F for every class and level.
- **TensorMesh batched timing:** reproduced with its own recipe in round R (20 Dec, A100): 1,024 solves in 45.5 ms (published about 34 ms on an RTX PRO 6000), batched solve 212 times faster than a loop (published 225), CPU 4,711 solves per second (published about 5,000). The claim concerns one linear mesh with many right-hand sides; it does not carry over to the platform problems, which are nonlinear with one mesh per sample.
