"""Compact printout of the revision jobs (5 Dec 2026), to be pasted back into the chat.

    python -m omar_pfem.revision_compact B3_OUT_DIR [CPU_JSON] [AB_RUN_DIR ...]

Units: percent, except times. Abbreviations: d displacement L2, h H1 semi-norm, e strain energy, m reaction moment,
et/mt energy/moment of the transferred field integrated on the reference mesh, rg regional Cauchy field error;
a/x element-averaged / element-maximum von Mises, R region, B whole body.
"""
import glob
import json
import os
import sys


def pc(v):
    return "nan" if v is None else f"{100 * v:.3g}"


def b3(out_dir):
    c = json.load(open(os.path.join(out_dir, "common.json")))
    print(f"=== B3 {c['device']} torch {c['torch']} n={c['n_samples']} phi={[round(p, 4) for p in c['phi']]}")
    print(f"MESH elements {c['n_elements']} nodes {c['n_nodes']} maps {c['map_samples']}")
    for lab, s in c["fem_tables"].items():
        print(f"FEM {lab} d {pc(s['mean_disp_rel_l2_vs_950400'])} h {pc(s['mean_H1_seminorm_rel_vs_950400'])} "
              f"e {pc(s['mean_energy_rel_vs_950400'])} m {pc(s['mean_reaction_moment_y_rel_vs_950400'])} "
              f"rg {pc(s['mean_region_cauchy_field_rel_vs_950400'])}")
    t = c["fem_timing_6840"]
    diffs = " ".join("%.1e" % r["rel_diff_vs_dataset_solution"] for r in t["rows"])
    print(f"FEMTIME 6840 this GPU {t['mean_elapsed_s_this_gpu']:.3f} s; dataset {[round(r['elapsed_s_dataset'], 2) for r in t['rows']]}; "
          f"diff vs stored {diffs}")
    for f in sorted(glob.glob(os.path.join(out_dir, "results_*.json"))):
        r = json.load(open(f))
        k = os.path.basename(f)[8:-5][:40]
        for tag in ("mid", "fine"):
            p = r["r47_production_mesh"][tag]
            q = r["r47_fine_node_query"][tag]
            print(f"R47 {k} {tag} P d {pc(p['mean_disp_rel_l2_vs_950400'])} h {pc(p['mean_H1_seminorm_rel_vs_950400'])} "
                  f"e {pc(p['mean_energy_rel_vs_950400'])} m {pc(p['mean_reaction_moment_y_rel_vs_950400'])} "
                  f"et {pc(p['mean_energy_rel_transferred_integrated_on_reference'])} "
                  f"mt {pc(p['mean_reaction_moment_y_rel_transferred_integrated_on_reference'])} "
                  f"rg {pc(p['mean_region_cauchy_field_rel_vs_950400'])} | Q d {pc(q['mean_disp_rel_l2_fine_combined'])} "
                  f"h {pc(q['mean_H1_seminorm_rel_fine'])} e {pc(q['mean_rel_err_energy_fine'])} "
                  f"m {pc(q['mean_rel_err_reaction_moment_y_fine'])} rg {pc(q['mean_region_cauchy_field_rel_fine'])}")
        for lab, v in r["d2"].items():
            print(f"D2 {k} {lab} aR {pc(v['avg_vm_rel_l2_region'])} xR {pc(v['max_vm_rel_l2_region'])} "
                  f"aB {pc(v['avg_vm_rel_l2_body'])} xB {pc(v['max_vm_rel_l2_body'])} "
                  f"aRw {pc(v['avg_vm_rel_l2_region_volume_weighted'])} nR {v['n_region_elements']:.0f}")
        if "timing" in r:
            print("TIME " + " ".join(f"{a}:{b['n_nodes']}n med {b['median_ms']:.3f} mean {b['mean_ms']:.3f}"
                                     if isinstance(b, dict) else f"{a}:{b:.1f}" for a, b in r["timing"].items()))
    print(f"FIGS {len(glob.glob(os.path.join(out_dir, 'figures', '*.png')))}")


def cpu(path):
    d = json.load(open(path))
    print(f"=== CPU {json.dumps(d['environment'])}")
    for tag, r in d["cases"].items():
        print(f"CPU {tag} eff {r['median_efficient_total_s']:.4f} pardiso {r.get('median_efficient_pardiso_total_s')} "
              f"orig {r['median_original_total_s']} iters {r['median_newton_iters']:.0f} "
              f"check {' '.join(f'{k[9:]}={v:.1e}' for k, v in r['check'].items())}")


def ab(run_dir):
    name = os.path.basename(run_dir.rstrip("/"))
    h = os.path.join(run_dir, "metrics_history.json")
    if not os.path.exists(h):
        print(f"AB {name}: no metrics yet")
        return
    m = json.load(open(h))
    best = min(m, key=lambda x: x["val_error"])
    done = "EARLY_STOPPED" if os.path.exists(os.path.join(run_dir, "EARLY_STOPPED")) else (
        "final" if os.path.exists(os.path.join(run_dir, "model_final.pt")) else "RUNNING/INCOMPLETE")
    print(f"AB {name} best val {100 * best['val_error']:.2f}% (u {100 * best['mean_rel_L2_u']:.2f}, "
          f"v {100 * best['mean_rel_L2_v']:.2f}) at epoch {best['epoch']}; last epoch {m[-1]['epoch']}; "
          f"wall {m[-1]['cumulative_wall_clock_s']:.0f} s; {done}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg.endswith(".json"):
            cpu(arg) if os.path.exists(arg) else print(f"(missing {arg})")
        elif os.path.exists(os.path.join(arg, "common.json")):
            b3(arg)
        elif os.path.isdir(arg):
            ab(arg)
        else:
            print(f"(missing {arg})")
