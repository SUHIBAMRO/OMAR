# Millions to billions: the scale ladder (DRAFT, 31 Dec 2026, not sent)

Omar, 31 Dec: "I want millions to billions, organised and done properly, even if it takes a long time."
Professor Rabczuk, 22 Dec: large-scale problems "from millions to billions" of unknowns. Professor Rabczuk, 27 Nov:
"The agent should determine whether it can handle the problem and, if not, identify the missing capabilities rather
than automatically implementing them."

The ladder follows that instruction in four stages, each labelled:
1. The agent decides on the current code. scale_feasibility.py, from the measured pilot, gives these verdicts:
   - 10^7: not decided yet (node memory unknown);
   - 10^8 and up: no.
   It also lists eight missing capabilities.
2. The researchers build the missing capabilities. This is a separate engineering step, labelled as such; the agent
   does not build them.
3. The agent re-evaluates with the new engine's measured memory and time.
4. Runs on each rung are pre-registered, with a prediction and a verification.

## Rungs

| Rung | Unknowns | Engine | Verification | Status |
|---|---|---|---|---|
| R6 | 10^5 to 6.9e6 | current (one process, pyamg) | pairs d(n/2,n) <= 1e-4; C4 exact | done (pilot); data round LSD running |
| R7 | about 1e7 | current, one node | C4 exact solution; T1 fine level of a pair | needs a node with >= 256 GB |
| R8 | about 1e8 | new distributed engine, several nodes | C4 exact; C3 pair (the 1e8 level verifies the ~1.3e7 level) | to build |
| R9 | about 1e9 | new distributed engine, many nodes | C4 exact | if the cluster allows the nodes; otherwise the largest allowed run plus weak scaling, labelled |

C4 (hollow sphere under pressure) has an exact solution. Verifying it at any size therefore costs no second, finer
solve. This is why C4 carries the top rungs.

Before R8, the accuracy of the exact solution itself must be shown to be far below the errors being measured
(about 1e-5 at 1e8). If it is not, the reference must be tightened first.

## R7: current code at 1e7, a test of the extrapolation

- **Prediction:** the prediction is frozen before the run, from scale_feasibility.json:
  - memory 173-197 GB per 1e7 unknowns;
  - solve time 1.0-9.2 h on 8 threads.
- **Measurement:** memory and time are then measured and compared with the prediction. This tests the agent's model.
- **Bodies:**
  - C4 at the level giving about 1e7 unknowns, with its exact error;
  - T1 at about 1e7 as the fine level of a pair.
- **Queue:** BatchGPU, because its per-job limit is 786 GB, or Batch72 if its nodes are large enough (facts below).
- **Wall limit:** the 72 h Batch72 limit counts CPU time over all threads (26-46 h for this code).

## The distributed engine (stage 2): FEniCSx (dolfinx) with PETSc

This engine was chosen because it covers the missing capabilities with tested, widely used parts:

| Missing capability | How the engine covers it |
|---|---|
| Distributed mesh | gmsh coarse mesh, distributed over MPI ranks, then refined uniformly in parallel (8x elements per refinement). Boundary nodes are snapped to the analytic surfaces (sphere radii for C4). |
| Distributed assembly | UFL form of the same compressible neo-Hookean energy as fem_fast3d.py: W = mu/2 (I1 - 3) - mu ln J + lam/2 (ln J)^2. P2 vector elements, residual and tangent by automatic differentiation. |
| Distributed AMG | PETSc GAMG with the rigid-body near-nullspace, or hypre BoomerAMG; Newton with the same inexact forcing term as ls_solver.py. |
| Parallel I/O | per-rank or parallel output (VTX/ADIOS2 or XDMF), plus the scalar results as JSON. |
| Multi-node jobs | LSF scripts with mpirun over the job's host list; checkpoint of the Newton state. |
| Verification at scale | C4 exact error computed in parallel; pairs on C3. |
| Use of all cores | one MPI rank per core instead of 1.6-2.7 busy threads. |

**Installation.** There is no internet on the cluster. The environment is built here from conda-forge (which is
reachable from this container), packed with conda-pack, uploaded through the portal and unpacked in the home
directory.
- The cluster's GLIBC version decides which builds can run there; it is one of the facts below.
- MPI: the conda MPICH or Open MPI first, or the cluster's own MPI if it is ABI-compatible.

**Equivalence test (STOP if it fails).** On the same mesh and the same element, the new engine must reproduce the
current solver's displacement to a relative L2 difference <= 1e-8, at 1e4 to 1e6 unknowns. Only then may it be used
for the higher rungs.

**Local tests in this container** (4 cores, 15 GB, 12 GB disk free):
- correctness with mpirun -n 1, 2 and 4 up to about 1e6 unknowns;
- the same results for every rank count;
- resumability and STOP guards.

Scaling numbers are measured only on the cluster.

## Measurements and figures (from the stored results, round_figures)

- Memory and time against unknowns across all rungs: measured, with the frozen prediction band.
- Strong scaling: a fixed problem on 1, 2, 4 and 8 nodes. Weak scaling: about 1e7 unknowns per node.
- Parallel efficiency.
- Newton and Krylov iterations against N.
- For C4 at the top rung:
  - geometry and mesh (coarse mesh plus refinement levels);
  - deformed shape and von Mises stress on a section;
  - error map against the exact solution;
  - error against h, which should show the P2 rate.
- GPU utilisation logs where GPUs are used.

## Facts needed from the cluster (read-only; Omar runs one command)

- Node memory and cores (lshosts).
- The number of nodes (bhosts).
- Queue limits for multi-node jobs, slots and memory (bqueues -l).
- The MPI modules available (module avail).
- The interconnect (/sys/class/infiniband).
- The GLIBC version and the operating system.

## Order of work

1. The cluster facts.
2. R7 bundle and pre-registration (current code, small change: the level only).
3. Build and pack the engine; equivalence and MPI tests here.
4. R8 pre-registration and bundle.
5. The agent re-evaluates.
6. R9 pre-registration and bundle.

Every bsub needs Omar's OK. Every step goes through the review team. Nothing is sent to Professor Rabczuk before Omar
reads it.

## Risks and how each is caught

| Risk | Guard |
|---|---|
| conda-forge builds newer than the cluster's GLIBC | Pin builds to the GLIBC from the facts; an import test as the job's first step that STOPs with a clear message. |
| Multi-node jobs not allowed, or long queue waits for many nodes | The facts show this. R9 is then the largest allowed size plus a labelled weak-scaling extrapolation. |
| MPI over the interconnect from a conda environment | A small two-node ping/allreduce job before any large run. |
| The engine's answer differs from the current solver | The equivalence test (STOP). |
| Memory per job over the queue limit | The prediction checked against the limits before submission. Each rank checks its own memory and STOPs before the limit. |
