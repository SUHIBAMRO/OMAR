"""KINN against GPU FEM at matched accuracy (30 Nov 2026; pre-registration
kinn_vs_fem_preregistration.json, frozen before any GPU run).

The same error measures for both methods:
  rel_L2_displacement  over the KINN integration points (triangular grid, about 65-80 thousand
                       points), against the fine FE reference field (P2, level 128);
  QoI errors           strain energy and point displacements against the numerically verified
                       references of the problems.
Cost: wall time on the same device. KINN: training time to the first record at or below the
accuracy (setup and the reference field are not charged). FEM: the fastest implementation and
level whose solution reaches the accuracy (mesh generation and post-processing not charged, as
for KINN).

    python -m omar_pfem.verification_agent.kinn_vs_fem fem --device cuda      (FEM side)
    python -m omar_pfem.verification_agent.kinn_vs_fem score                   (analysis)
"""
import argparse
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "kinn_runs")
N_MESH = {"plate_le": 80, "plate_nh": 88}          # KINN integration meshes (~75 thousand points)
FEM_LEVELS = (4, 8, 16, 32, 64, 128)
FEM_IMPLS_GPU = ("torchfem_direct", "torchfem_cg_jacobi", "tensormesh_newton_cudss",
                 "tensormesh_newton_cg", "tensormesh_newton_scipy_lu")
THRESHOLDS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
GA_NAME = {"plate_le": "plate_le", "plate_nh": "nh_plate_hole_pe"}


def fem_side(device="cpu", impls=None, levels=FEM_LEVELS, log=print):
    import torch
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent import kinn as K
    impls = list(impls or (FEM_IMPLS_GPU if device.startswith("cuda") else
                           ("skfem_pardiso_cpu", "torchfem_direct", "tensormesh_newton_scipy_lu")))
    if "skfem_pardiso_cpu" not in impls:
        impls = ["skfem_pardiso_cpu"] + impls            # the CPU baseline on the same node
    rows = []
    for name in ("plate_le", "plate_nh"):
        S = K.setup(name, n_mesh=N_MESH[name])
        xq, wq, uref = (S["xq"].cpu().numpy(), S["wq"].cpu().numpy(), S["uref"].cpu().numpy())
        prob, ref = GA.problem(GA_NAME[name])
        Lw = GA.level(prob, 4)
        for im in impls:                                   # warm-up
            try:
                GA.IMPLEMENTATIONS[im](prob, Lw, device)
            except Exception:
                pass
        for n in levels:
            L = GA.level(prob, n)
            for im in impls:
                dev = "cpu" if im == "skfem_pardiso_cpu" else device
                try:
                    u, meta = GA.IMPLEMENTATIONS[im](prob, L, dev)
                except Exception as e:
                    rows.append({"problem": name, "impl": im, "device": dev, "n": n,
                                 "failed": f"{type(e).__name__}: {e!s:.200}"})
                    log(f"{name} n={n} {im} FAILED {e!s:.120}")
                    continue
                q = GA.qois(prob, L, u)
                uh = K._probe_vec(L["bv"], u, xq)
                l2 = float(np.sqrt((((uh - uref) ** 2).sum(1) @ wq) / ((uref ** 2).sum(1) @ wq)))
                err = {k: abs(q[k] - ref[k]["value"]) / abs(ref[k]["value"]) for k in ref if k in q}
                rows.append({"problem": name, "impl": im, "device": dev, "n": n, "n_dof": L["n_dof"],
                             "seconds": meta["seconds"], "peak_mem_mb": meta.get("peak_mem_mb"),
                             "rel_L2_displacement": l2, "rel_err": err})
                log(f"{name} n={n:4d} dof={L['n_dof']:8d} {im:28s} {meta['seconds']:9.3f} s  L2 {l2:.2e}")
    os.makedirs(OUT, exist_ok=True)
    json.dump({"device": device, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "rows": rows}, open(os.path.join(OUT, f"fem_side_{device.split(':')[0]}.json"), "w"),
              indent=1, default=float)
    return rows


def time_to(records, key, thr):
    best = math.inf
    for r in records:
        v = r[key] if key == "rel_L2_displacement" else r.get("rel_err", {}).get(key)
        if v is not None and v <= thr:
            best = min(best, r["seconds"])
    return best


def score():
    pre = json.load(open(os.path.join(HERE, "kinn_vs_fem_preregistration.json")))
    fem = json.load(open(os.path.join(OUT, "fem_side_cuda.json")))
    out = {"preregistration_frozen": pre["frozen_utc"], "problems": {}}
    for name in ("plate_le", "plate_nh"):
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, f"{name}_cuda*_seed*.json")))]
        frows = [r for r in fem["rows"] if r["problem"] == name and "failed" not in r and r["device"] != "cpu"]
        res = {"kinn_final_L2": [r["history"][-1]["rel_L2_displacement"] for r in runs],
               "kinn_best_L2": [min(h["rel_L2_displacement"] for h in r["history"]) for r in runs],
               "thresholds": {}}
        for thr in THRESHOLDS:
            kt = [min((h["train_seconds"] for h in r["history"] if h["rel_L2_displacement"] <= thr),
                      default=math.inf) for r in runs]
            ft = time_to(frows, "rel_L2_displacement", thr)
            res["thresholds"][f"{thr:g}"] = {"kinn_seconds_per_seed": kt, "fem_seconds": ft,
                                             "fem_faster_by": (min(kt) / ft if ft > 0 and math.isfinite(min(kt))
                                                               else None)}
        res["fem_best_L2"] = min(r["rel_L2_displacement"] for r in frows) if frows else None
        out["problems"][name] = res
    json.dump(out, open(os.path.join(HERE, "kinn_vs_fem_score.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    return out


N_REF = 128          # level of the FE reference field (kinn.fe_reference_field)


def score_compact(path=None):
    """Score the compact cluster result (summarize) against the frozen predictions K1-K5, G1-G2.

    Clarification written BEFORE the result was seen (30 Nov): the FE reference field is the P2
    solution at level N_REF, so the FEM rows at that level are compared with themselves (error
    about zero); they are excluded from every accuracy measure (K3, K4, thresholds) and used
    for timing only (G1). G2 as stated (|u_a - u_b| <= 2 max(e_a, e_b)) follows from the
    triangle inequality and is not informative from errors alone; reported as such, with the
    spread of the errors of the implementations at each level as a supporting (post hoc) measure.
    """
    path = path or os.path.join(HERE, "cluster_jobs", "kinn_fem_result.json")
    R = json.load(open(path))
    pre = json.load(open(os.path.join(HERE, "kinn_vs_fem_preregistration.json")))
    fem = [r for r in R["fem"] if not r.get("failed")]
    gpu = lambda name: [r for r in fem if r["problem"] == name and r["device"] != "cpu"]
    acc = lambda rows: [r for r in rows if r["n"] < N_REF]
    kinn = lambda name: [k for k in R["kinn"] if k["problem"] == name]
    out = {"preregistration_frozen": pre["frozen_utc"], "gpu": R.get("gpu"), "problems": {},
           "predictions": {}}
    for name in ("plate_le", "plate_nh"):
        ks, fr = kinn(name), acc(gpu(name))
        res = {"kinn_final_L2": [k["final"]["rel_L2_displacement"] for k in ks],
               "kinn_best_L2": [k["best_L2"] for k in ks],
               "kinn_train_seconds": [k["final"]["train_seconds"] for k in ks],
               "fem_best_L2_below_ref_level": min((r["rel_L2_displacement"] for r in fr), default=None),
               "thresholds": {}}
        for thr in THRESHOLDS:
            kt = [k["first_seconds_at"].get(f"{thr:g}") for k in ks]
            kt = [math.inf if t is None else t for t in kt]
            ft = time_to(fr, "rel_L2_displacement", thr)
            fastest = min((r for r in fr if r["rel_L2_displacement"] <= thr),
                          key=lambda r: r["seconds"], default=None)
            res["thresholds"][f"{thr:g}"] = {
                "kinn_seconds_per_seed": kt, "fem_seconds": ft,
                "fem_impl_level": [fastest["impl"], fastest["n"]] if fastest else None,
                "kinn_over_fem": (min(kt) / ft if math.isfinite(min(kt)) and 0 < ft < math.inf
                                  else None)}
        top = max(r["n"] for r in fem if r["problem"] == name)
        at = [r for r in fem if r["problem"] == name and r["n"] == top]
        cpu = [r["seconds"] for r in at if r["impl"] == "skfem_pardiso_cpu"]
        g = [r for r in at if r["device"] != "cpu"]
        res["finest_level"] = {"n": top, "cpu_baseline_seconds": cpu[0] if cpu else None,
                               "fastest_gpu": (min(g, key=lambda r: r["seconds"])["impl"] if g else None),
                               "fastest_gpu_seconds": min((r["seconds"] for r in g), default=None)}
        spread = {}
        for n in sorted({r["n"] for r in acc([r for r in fem if r["problem"] == name])}):
            e = [r["rel_L2_displacement"] for r in fem if r["problem"] == name and r["n"] == n]
            spread[n] = max(e) / min(e) if min(e) > 0 else None
        res["error_spread_by_level"] = spread
        out["problems"][name] = res
    P = out["problems"]
    th = lambda name, t: P[name]["thresholds"][f"{t:g}"]
    out["predictions"]["K1"] = all(all(math.isfinite(x) for x in th(n, 1e-2)["kinn_seconds_per_seed"])
                                   and th(n, 1e-2)["kinn_seconds_per_seed"] for n in P)
    out["predictions"]["K2"] = any(math.isfinite(x) for x in th("plate_le", 1e-3)["kinn_seconds_per_seed"])
    reached = [(n, t) for n in P for t in THRESHOLDS
               if any(math.isfinite(x) for x in th(n, t)["kinn_seconds_per_seed"])]
    out["predictions"]["K3"] = bool(reached) and all(
        th(n, t)["kinn_over_fem"] is not None and th(n, t)["kinn_over_fem"] >= 10 for n, t in reached)
    out["predictions"]["K4"] = all((P[n]["fem_best_L2_below_ref_level"] or 1) <= 1e-5 for n in P) and \
        not any(math.isfinite(x) for n in P for x in th(n, 1e-4)["kinn_seconds_per_seed"])
    out["predictions"]["K5"] = any(len(P[n]["kinn_final_L2"]) > 1 and
                                   max(P[n]["kinn_final_L2"]) >= 1.5 * min(P[n]["kinn_final_L2"]) for n in P)
    out["predictions"]["G1"] = all(P[n]["finest_level"]["fastest_gpu_seconds"] is not None and
                                   P[n]["finest_level"]["cpu_baseline_seconds"] is not None and
                                   P[n]["finest_level"]["fastest_gpu_seconds"] <
                                   P[n]["finest_level"]["cpu_baseline_seconds"] for n in P)
    out["predictions"]["G2"] = "holds by the triangle inequality; not informative from errors alone"
    out["predictions"]["G2_supporting_post_hoc_spread_within_2"] = all(
        v is not None and v <= 2 for n in P for v in P[n]["error_spread_by_level"].values())
    json.dump(out, open(os.path.join(HERE, "kinn_vs_fem_score.json"), "w"), indent=1, default=float)
    print(json.dumps(out["predictions"], indent=1))
    return out


def env_check():
    """First step of the cluster job: what is installed and which GPU is visible."""
    import importlib
    rep = {}
    for m in ("torch", "torchfem", "tensormesh", "torch_sla", "skfem", "pypardiso", "gmsh", "meshio",
              "matplotlib", "scipy", "cupy"):
        try:
            mod = importlib.import_module(m)
            rep[m] = getattr(mod, "__version__", "ok")
        except Exception as e:
            rep[m] = f"MISSING ({type(e).__name__})"
    try:
        import torch
        rep["cuda"] = torch.cuda.is_available()
        rep["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        import torch_sla
        rep["cudss"] = bool(torch_sla.is_cudss_available())
    except Exception as e:
        rep["cuda_check"] = str(e)[:200]
    print(json.dumps(rep, indent=1))
    return rep


def summarize(path_out):
    """Compact result for pasting back: FEM rows, and for every KINN run the first training time
    at each threshold (computed on the full history), the final and best errors and a thinned
    curve."""
    env = env_check()
    fem = json.load(open(os.path.join(OUT, "fem_side_cuda.json")))
    frows = [{k: r.get(k) for k in ("problem", "impl", "device", "n", "n_dof", "seconds",
                                    "peak_mem_mb", "rel_L2_displacement", "rel_err", "failed")}
             for r in fem["rows"]]
    kinn = []
    for f in sorted(glob.glob(os.path.join(OUT, "*_cuda_seed*.json"))):
        r = json.load(open(f))
        h = r["history"]
        first = {f"{t:g}": min((x["train_seconds"] for x in h if x["rel_L2_displacement"] <= t),
                               default=None) for t in THRESHOLDS}
        thin = [h[i] for i in range(0, len(h), max(1, len(h) // 25))] + [h[-1]]
        kinn.append({"problem": r["problem"], "seed": r["seed"], "n_param": r["n_param"],
                     "n_quad": r["n_quad"], "first_seconds_at": first,
                     "final": {k: h[-1][k] for k in ("train_seconds", "rel_L2_displacement", "rel_err")},
                     "best_L2": min(x["rel_L2_displacement"] for x in h),
                     "curve": [[x["stage"], x["iter"], round(x["train_seconds"], 2),
                                float(f"{x['rel_L2_displacement']:.4g}")] for x in thin]})
    res = {"env": env, "gpu": fem.get("gpu"), "fem": frows, "kinn": kinn}
    json.dump(res, open(path_out, "w"), separators=(",", ":"), default=float)
    print("wrote", path_out, os.path.getsize(path_out), "bytes")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--levels", type=int, nargs="+", default=list(FEM_LEVELS))
    ap.add_argument("--impls", nargs="*")
    a = ap.parse_args()
    if a.cmd == "fem":
        fem_side(a.device, a.impls, a.levels)
    elif a.cmd == "env":
        env_check()
    elif a.cmd == "score_compact":
        score_compact()
    elif a.cmd == "summarize":
        summarize(os.path.join(HERE, "cluster_jobs", "kinn_fem_result.json"))
    else:
        score()
