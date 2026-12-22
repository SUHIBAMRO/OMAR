# Data card: verified hyperelastic FE solutions for neural-operator benchmarks

**Physics.** Compressible neo-Hookean (and, for marked classes, Mooney-Rivlin, Arruda-Boyce) hyperelasticity,
plane strain (2D) and 3D; static, finite strain.

**Classes.** A class is a parametrised family: geometry type (plate with holes / notches, hand-made benchmark
shapes), boundary conditions (clamped edge; tension or end shear), material law. Four parameters vary within a
class (for generated classes: hole-size factor, notch-depth or second-hole factor, Poisson's ratio, load);
their ranges are in `dataset_platform.CLASSES[...]["box"]`. Everything else is fixed per class.

**Samples.** Latin hypercube in the class box; seeds: training 0, stored test 1, extra test 2 (test25), round NB
test 3 (test200). One sample = one static solution at full load.

**Reference solutions.** P2 triangles (2D), scikit-fem assembly, PARDISO, Newton with load steps (4, then 8 ... 64
if needed; every step must converge to |R| <= 1e-10). The reference mesh of each class is chosen by a pilot:
uniform or corner-graded meshes at levels 16/32, accepted when the relative L2 difference to the twice-refined
mesh is <= 1e-4 on the pilot points; classes without such a mesh get no data. Failing samples are excluded and
listed in the manifests (platform rule of 3 Dec 2026).

**Files.** `no_runs/<class>/<split>.npz` with `params (n x 4)`, `seconds`, `load_steps`, `level`, `mesh`, and per
sample `nodes_i (m x 2)`, `elements_i (k x 6, P2)`, `u_i (m x 2)`. Manifests next to them (`ng_runs/<class>/
<split>_manifest.json`) hold the seed, exclusions, CPU time and the code fingerprint.

**Manufactured solutions.** Rounds MS (2D) and MS3 (3D): exact fields with smooth and steep (boundary-layer)
families on the platform geometries; `aux` arrays store the field amplitudes so that the exact field can be
evaluated anywhere (`round_ms.Field`, `round_ms._restore`).

**Known limitations.** Plane strain only for most 2D classes; single load type per class; operators trained per
class (no cross-class model); coarse-FEM data of some classes contain samples that converged to a different
equilibrium before the exact-start fix (22 Dec 2026, reported in the round MS-R notes); the platform's own
training/test data were checked and are not affected (175/175 samples identical with 16 vs 4 load steps).
