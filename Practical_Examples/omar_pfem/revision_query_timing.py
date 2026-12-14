"""Professor Rabczuk, 14 Dec 2026, point 4: the operator's inference cost must be stated at the resolution at which
it is evaluated. Times the physics-informed operator (PI baseline checkpoint) in ONE run on ONE GPU at the three
evaluation resolutions used in Sections 7.4-7.5:
  * the 6,840-element production mesh (7,980 nodes; quoted 8.97 ms, job 3610717),
  * the 43,400-element mesh (47,232 nodes; quoted 47.05 ms, job 3610717),
  * the 950,400-element reference mesh (979,700 nodes; the configuration of the 11.7-13.7% shoulder error; never timed).
Batch size 1, eager FP32 forward pass exactly as in revision_b3_eval.time_forward (synchronised, warm-up excluded),
median reported. Reads cached references only (aborts if a cache is missing; no FEM solve). Requires an A100 with
80 GB (the GPU of job 3610717) and aborts otherwise.
    python -m omar_pfem.revision_query_timing --run_dir /scratch/gole3157/pfem_run --out_json OUT.json
"""
import argparse, json, os
import torch
from omar_pfem.revision_b3_eval import time_forward, U_ONLY_NAMES
from omar_pfem.train_B3 import build_model
from omar_pfem.train_B1 import install_input_norm_for_checkpoint
from omar_pfem.evaluate_B3_qois_finer import (generate_fine_reference, FINE_RESOLUTION_DISP_ENERGY_REACTION,
                                              FINE_RESOLUTION_STRESS)
from omar_pfem.evaluate_B3_fem_discretization_error import load_coarse_reference


def need(p):
    if not os.path.exists(p):
        raise SystemExit(f"MISSING {p}: this job must not solve new references")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--n_samples", type=int, default=10)
    ap.add_argument("--require_gpu", default="80GB")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU")
    dev = torch.device("cuda"); name = torch.cuda.get_device_name(0)
    print("device", name, flush=True)
    if a.require_gpu not in name:
        raise SystemExit(f"GPU '{name}' does not contain '{a.require_gpu}': aborting (pre-flight rule 1)")
    dtype = torch.float64
    hold = need(f"{a.run_dir}/b3_dataset_clean_holdout/dataset.h5")
    pre = f"{a.run_dir}/b3_rabczuk_reeval_v2.json"
    C = load_coarse_reference(hold, a.n_samples, dev, dtype)
    M = generate_fine_reference(hold, tuple(FINE_RESOLUTION_DISP_ENERGY_REACTION), a.n_samples, dev, dtype,
                                cache_path=need(f"{pre}.fine_43400.cache.pt"), require_region_mask=False)
    F = generate_fine_reference(hold, tuple(FINE_RESOLUTION_STRESS), a.n_samples, dev, dtype,
                                cache_path=need(f"{pre}.fine_950400.cache.pt"), require_region_mask=False)
    path = need(os.path.join(a.run_dir, U_ONLY_NAMES["PI baseline"]))
    install_input_norm_for_checkpoint(path)
    ck = torch.load(path, map_location=dev, weights_only=False)
    model = build_model(argparse.Namespace(**ck["args"]), dev).to(dtype)
    model.load_state_dict(ck["model_state"]); model.eval()
    out = {"device": name, "checkpoint": path}
    for tag, R, nw, nr in (("production_6840", C, 10, 50), ("mesh_43400", M, 10, 50), ("reference_950400", F, 5, 20)):
        s0 = R["samples"][0]
        t = time_forward(model, R["geom_fine"], s0["E_f_t"], s0["nu_f_t"], s0["phi_t"], nw, nr, dev)
        t["peak_mem_GB"] = torch.cuda.max_memory_allocated(dev) / 1e9
        out[tag] = t
        print(f"QT {tag}: {t['n_nodes']:,} nodes, median {t['median_ms']:.2f} ms (mean {t['mean_ms']:.2f}, "
              f"min {t['min_ms']:.2f}, {nr} repeats)", flush=True)
    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    json.dump(out, open(a.out_json, "w"), indent=1)
    print("QT done", flush=True)


if __name__ == "__main__":
    main()
