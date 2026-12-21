"""Round NG: the neural operators of round Z on a random sample of the generated platform classes, with the
complete cost accounting and the break-even against the optimised GPU FEM (pre-registered in
ng_preregistration.json before any data of this round existed; 21 Dec 2026).

Professor Rabczuk's emails: the platform of hundreds or thousands of classes should "compare optimized GPU FEM
with neural operators at matched physical accuracy, including data generation, training, inference and
break-even costs" (30 Nov), and "all comparisons must account for complete computational costs ... against
genuinely optimized GPU FEM at matched QoI accuracy" (5 Dec). Until now the operators were trained and costed on
the 8 hand-made classes only (round Z, no_zoo_breakeven.py); the 1,156 generated classes were used for the FEM
and the knowledge experiment. This round takes a random sample of 24 of the verified neo-Hookean generated
classes (the list is frozen in the pre-registration) and, for each class:

  1. data:   100 training samples (seed 0) at the class's verified reference mesh, the platform's own solver
             (dataset_platform._gen_one, the fixed Newton of 21 Dec) and timing; the 10 stored test samples are
             reused (regenerated identically if missing);
  2. FEM:    the optimised P2 solver (fem_fast.Discretisation; CPU PARDISO and GPU cuDSS at batch 1, 5, 10) at
             levels 2, 3, 4, 6, 8 on the 10 test samples, checked against scikit-fem + PARDISO, ON THE SAME GPU
             NODE as the training (pre-flight rule: same-node comparisons);
  3. NO:     deeponet and transolver_film (the two best of round Z), l2h1 loss, the configurations tuned in
             round Z (unchanged, no extra tuning), 400 epochs, seeds 0 and 1; full QoIs (no_qoi) on the test set;
  4. cost:   break-even per QoI as in no_zoo_breakeven.py: fixed = generation CPU s + training s; FEM level
             matched per QoI from qoi_fem_coarse.json (the same reference and evaluation points);
             N* = fixed / (t_FEM - t_inference).

    python -m omar_pfem.verification_agent.round_ng data <cls|all> [--workers 8]
    python -m omar_pfem.verification_agent.round_ng gpu <task index 1-6>      # FEM bench + operators, 4 classes
    python -m omar_pfem.verification_agent.round_ng compact
    python -m omar_pfem.verification_agent.round_ng score
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ng_runs")
PREREG = os.path.join(HERE, "ng_preregistration.json")
N_TRAIN, TRAIN_SEED = 100, 0
LEVELS = (2, 3, 4, 6, 8)
BATCHES = (1, 5, 10)
ARCHS = ("deeponet", "transolver_film")
LOSS = "l2h1"
SEEDS = (0, 1)
QOIS = ("rel_L2", "rel_H1", "energy", "reaction", "stress_L2", "local_u", "local_vm")
# the configurations selected by the round-Z random search (no_zoo_runs/final/class_A/<arch>_l2_seed0.json, the
# same as no_zoo3d.CFG2D); used unchanged so that no architecture gets an extra tuning budget
CFG = {"deeponet": {"lr": 0.003, "wd": 0.0, "batch": 4, "width": 64, "depth": 6},
       "transolver_film": {"lr": 0.003, "wd": 1e-05, "batch": 1, "width": 64, "layers": 5, "slices": 32,
                           "mlp_ratio": 2}}
N_SAMPLE, SAMPLE_SEED, TASKS = 24, 20261221, 6


def eligible():
    """Verified neo-Hookean generated classes X017-X1156 with complete test data (decided from the committed
    result files: pilot reference, manifest, coarse-FEM QoIs, CPU timing)."""
    specs = {s["name"]: s for s in json.load(open(os.path.join(HERE, "generated_classes.json")))}
    out = []
    for k in range(17, 1157):
        c = f"X{k:03d}_generated"
        d = os.path.join(HERE, "no_runs", c)
        need = ("pilot.json", "manifest.json", "qoi_fem_coarse.json", "fem_coarse_cpu.json")
        if not all(os.path.exists(os.path.join(d, f)) for f in need):
            continue
        if json.load(open(os.path.join(d, "pilot.json"))).get("reference") is None:
            continue
        if specs.get(c, {}).get("material", "neo_hookean") != "neo_hookean":
            continue
        out.append(c)
    return out


def draw():
    import random
    return sorted(random.Random(SAMPLE_SEED).sample(eligible(), N_SAMPLE))


def classes():
    return json.load(open(PREREG))["classes"]


def _p(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ================================================================== 1. data ==========================
def data(cls, workers=8, n=N_TRAIN, log=print):
    """Training split of a generated class (resumable); test split regenerated identically if missing."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from omar_pfem.verification_agent import class_generator as CG
    from omar_pfem.verification_agent import dataset_platform as P
    d = os.path.join(HERE, "no_runs", cls)
    if not os.path.exists(os.path.join(d, "test.npz")):
        log(f"{cls}: test.npz missing -> regenerated (pilot reused, same samples)")
        CG.generate(cls, 10, log)
    mf = _p(cls, "train_manifest.json")
    f = os.path.join(d, "train.npz")
    Ps = P.sample(cls, n, TRAIN_SEED)
    if os.path.exists(f) and os.path.exists(mf):
        z = np.load(f)
        if len(z["params"]) + len(json.load(open(mf))["excluded"]) == n:
            log(f"{cls}: train.npz reused")
            return json.load(open(mf))
    pil = json.load(open(os.path.join(d, "pilot.json")))["reference"]
    t0 = time.time()
    args = [(cls, p, pil["level"], pil["mesh"]) for p in Ps]
    arr, secs, steps, kept, failed = {}, [], [], [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for j, r in enumerate(ex.map(P._gen_one, args)):
            if r[0] is None:            # the platform rule of 3 Dec: a failing reference solve is excluded and listed
                failed.append({"index": j, "params": Ps[j].tolist(), "error": r[1]})
                log(f"{cls} train {j} EXCLUDED: {r[1]}")
                continue
            x, e, u, sec, st, _ = r
            i = len(kept)
            kept.append(j)
            arr[f"nodes_{i}"], arr[f"elements_{i}"], arr[f"u_{i}"] = x, e, u
            secs.append(sec)
            steps.append(st)
    np.savez_compressed(f, params=Ps[kept], seconds=np.array(secs), load_steps=np.array(steps),
                        level=pil["level"], mesh=pil["mesh"], **arr)
    man = {"class": cls, "reference": pil, "n": len(kept), "n_requested": n, "seed": TRAIN_SEED,
           "excluded": failed, "cpu_seconds_total": float(sum(secs)),
           "cpu_seconds_per_sample": float(np.mean(secs)) if secs else None,
           "load_steps_max": int(max(steps)) if steps else None, "wall_seconds": time.time() - t0,
           "workers": workers, "nodes_mean": float(np.mean([len(arr[f"nodes_{i}"]) for i in range(len(kept))])),
           "fingerprint": P.fingerprint()}
    json.dump(man, open(mf, "w"), indent=1)
    log(f"{cls}: {len(kept)}/{n} training samples, {man['cpu_seconds_total']:.0f} CPU s")
    return man


# ================================================================== 2. optimised FEM ================
def bench(cls, device="cuda", log=print):
    """fem_fast.bench restricted to the optimised solver (CPU PARDISO and GPU cuDSS batches), 10 test samples."""
    import torch
    from omar_pfem.verification_agent import fem_fast as FF
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    path = _p(cls, "bench.json")
    R = json.load(open(path)) if os.path.exists(path) else {"class": cls, "device": device, "rows": []}
    if device.startswith("cuda"):
        R["gpu"] = torch.cuda.get_device_name(0)
    done = {(r["impl"], r["n"], r["batch"]) for r in R["rows"]}
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    n_s = len(np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))["params"])
    for n in LEVELS:
        lv = FF._levels(cls, n, range(n_s))
        ref = [GA.solve_skfem_pardiso(p, L, nsteps=4)[0] for p, L in lv]
        if ("fast_p2_cpu", n, 1) not in done:
            ts, errs, fails = [], [], []
            for k, (p, L) in enumerate(lv):
                t0 = time.perf_counter()
                Dc = FF.Discretisation(p, L, "cpu")
                uf = None
                for steps in (1, 2, 4, 8):
                    try:
                        uf = FF.newton_scipy(Dc, nsteps=steps, solver="pardiso")
                        if torch.isfinite(uf).all():
                            break
                    except Exception as e:                          # noqa: BLE001
                        uf = None
                        fails.append(f"{steps} steps: {type(e).__name__}: {e!s:.80}")
                if k > 0:
                    ts.append(time.perf_counter() - t0)
                if uf is not None:
                    errs.append(float(np.linalg.norm(FF.to_level_vector(Dc, L, uf) - ref[k]) / np.linalg.norm(ref[k])))
            R["rows"].append({"impl": "fast_p2_cpu", "n": n, "batch": 1, "seconds_per_sample": float(np.mean(ts)),
                              "max_rel_diff": max(errs) if errs else None, "solved": len(errs),
                              "n_dof_mean": float(np.mean([FF.Discretisation(p, L, "cpu").m for p, L in lv[:1]])),
                              "fallbacks": len(fails)})
            json.dump(R, open(path, "w"), indent=0)
        if not device.startswith("cuda"):
            continue
        for bs in BATCHES:
            if ("fast_p2_cudss", n, bs) in done:
                continue
            Ds = [FF.Discretisation(p, L, device) for p, L in lv]
            groups = [Ds[k:k + bs] for k in range(0, len(Ds), bs)]
            ts, errs, fails = [], [], []
            for g_i, g in enumerate([groups[0]] + groups):              # the first group again = warm-up
                sync()
                t0 = time.perf_counter()
                B = FF.Batch(g)
                uf = None
                for steps in (1, 2, 4, 8):
                    try:
                        uf, _ = FF.solve_cudss(B, nsteps=steps)
                        break
                    except Exception as e:                          # noqa: BLE001
                        uf = None
                        fails.append(f"{steps} steps: {type(e).__name__}: {e!s:.80}")
                sync()
                dt = time.perf_counter() - t0
                if g_i == 0:
                    continue
                ts.append(dt / len(g))
                if uf is not None:
                    for dd, x in zip(g, B.split(uf)):
                        k = Ds.index(dd)
                        errs.append(float(np.linalg.norm(FF.to_level_vector(dd, lv[k][1], x) - ref[k]) / np.linalg.norm(ref[k])))
            R["rows"].append({"impl": "fast_p2_cudss", "n": n, "batch": bs, "seconds_per_sample": float(np.mean(ts)),
                              "max_rel_diff": max(errs) if errs else None, "solved": len(errs),
                              "n_dof_mean": float(np.mean([dd.m for dd in Ds])), "fallbacks": len(fails),
                              "failures": sorted(set(x[:60] for x in fails))[:3]})
            json.dump(R, open(path, "w"), indent=0)
        log(f"{cls} FEM level {n} done")
    return R


# ================================================================== 3. operators ====================
def final(arch, cls, seed, device="cuda", log=print, epochs=None):
    from omar_pfem.verification_agent import no_zoo as Z
    Z.best_cfg = lambda a: CFG[a]                     # the round-Z configurations (no hpo files needed)
    if epochs is not None:                             # local smoke tests only
        Z.FINAL_EPOCHS = epochs
    return Z.final(arch, cls, seed, device, loss=LOSS, log=log)


def gpu(task, device="cuda", log=print):
    """Array task 1..6: classes task-1, task-1+6, ... (4 each): FEM bench first, then the operators."""
    import traceback
    import torch
    log(f"NG task {task} on {os.uname()[1]}, {torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}")
    for cls in classes()[task - 1::TASKS]:
        for f, a in [(bench, (cls, device))] + [(final, (ar, cls, s, device)) for s in SEEDS for ar in ARCHS]:
            try:
                f(*a, log=log)
            except Exception:                                  # noqa: BLE001
                log(f"FAILED {f.__name__} {a}")
                traceback.print_exc()


# ================================================================== 4. cost + score ==================
def operator(cls, arch):
    R = []
    for s in SEEDS:
        f = os.path.join(HERE, "no_zoo_runs", "final", cls, f"{arch}_{LOSS}_seed{s}.json")
        if not os.path.exists(f):
            return None
        r = json.load(open(f))
        if r.get("diverged") or "qoi_rows" not in r:
            return None
        R.append(r)
    o = {"train_s": float(np.mean([r["train_seconds"] for r in R])),
         "inf_s": float(np.mean([r["inference_seconds_mean"] for r in R])), "err": {}, "nonfinite": {}}
    for q in QOIS:
        v = np.array([[x.get(q, np.nan) for x in r["qoi_rows"]] for r in R], float)
        o["nonfinite"][q] = float(np.mean(~np.isfinite(v)))
        o["err"][q] = float(np.mean(v)) if np.all(np.isfinite(v)) else None
    return o


def breakeven(cls):
    bf, mf = os.path.join(OUT, cls, "bench.json"), os.path.join(OUT, cls, "train_manifest.json")
    if not (os.path.exists(bf) and os.path.exists(mf)):
        return None
    rows = json.load(open(bf))["rows"]
    T, T1 = {}, {}
    for r in rows:
        if r["solved"] and r["max_rel_diff"] is not None and r["max_rel_diff"] <= 1e-6:   # agreement required
            T[r["n"]] = min(T.get(r["n"], math.inf), r["seconds_per_sample"])
            if r["batch"] == 1:
                T1[r["n"]] = min(T1.get(r["n"], math.inf), r["seconds_per_sample"])
    fe = json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
    FE = {n: {q: float(np.mean([r[q] for r in fe if r["n"] == n and not r.get("failed")])) for q in QOIS} for n in LEVELS}
    gen = json.load(open(mf))["cpu_seconds_total"]
    C = {"generation_s": gen, "fem_t": T, "fem_t_batch1": T1, "operators": {}}
    for arch in ARCHS:
        o = operator(cls, arch)
        if o is None:
            C["operators"][arch] = None
            continue
        fixed = gen + o["train_s"]
        Q = {}
        for q in QOIS:
            e = o["err"][q]
            if e is None:
                Q[q] = {"status": "operator not finite", "nonfinite_share": o["nonfinite"][q]}
                continue
            lv = next((n for n in LEVELS if FE[n][q] <= e), None)
            nu = lv if lv is not None else 8
            t, t1 = T.get(nu, math.nan), T1.get(nu, math.nan)
            Q[q] = {"op_error": e, "level": lv if lv is not None else ">8", "fem_error": FE[nu][q],
                    "break_even": fixed / (t - o["inf_s"]) if t > o["inf_s"] else math.inf,
                    "break_even_batch1": fixed / (t1 - o["inf_s"]) if t1 > o["inf_s"] else math.inf,
                    "upper_bound": lv is None}
        C["operators"][arch] = {"train_s": o["train_s"], "inf_s": o["inf_s"], "fixed_s": fixed, "qoi": Q}
    return C


def score():
    pre = json.load(open(PREREG))
    B = {c: breakeven(c) for c in classes()}
    use = [c for c, C in B.items() if C and all(C["operators"].get(a) for a in ARCHS)]
    n = len(use)
    out = {"preregistration_frozen": pre["frozen"], "classes_usable": n, "classes_selected": len(B),
           "usable": use, "hypotheses": {}, "per_class": B}

    def frac(test):
        k = sum(1 for c in use if test(B[c]))
        return k, n

    def H(name, k, n_, need_num, need_den, pred):
        # 21 Dec (before any score was computed): signature fixed; frac() returns (count, usable classes)
        ok = n >= pre["min_usable_classes"]
        res = (k * need_den >= need_num * n_) if ok else None
        out["hypotheses"][name] = {"count": f"{k}/{n_}", "threshold": f">= {need_num}/{need_den}",
                                   "result": None if res is None else bool(res), "predicted": pred,
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}
    f_, d_ = "transolver_film", "deeponet"
    H("NG1", *frac(lambda C: (C["operators"][f_]["qoi"]["rel_H1"].get("op_error") or math.inf) <
                   (C["operators"][d_]["qoi"]["rel_H1"].get("op_error") or math.inf)), 2, 3, True)
    H("NG2", *frac(lambda C: (C["operators"][f_]["qoi"]["rel_L2"].get("op_error") or math.inf) <= 0.01), 2, 3, True)
    H("NG3", *frac(lambda C: 1e4 <= C["operators"][f_]["qoi"]["rel_L2"].get("break_even_batch1", math.inf) <= 1e6),
      2, 3, True)
    H("NG4", *frac(lambda C: any(C["operators"][f_]["qoi"][q].get("status") for q in ("energy", "reaction"))), 1, 3, True)
    H("NG5", *frac(lambda C: (lambda r: r.get("status") is None and (r["level"] == ">8" or r["level"] >= 6))(
        C["operators"][f_]["qoi"]["stress_L2"])), 1, 2, True)
    json.dump(out, open(os.path.join(HERE, "ng_score.json"), "w"), indent=1, default=float)
    for k, v in out["hypotheses"].items():
        print(k, v["count"], v["threshold"], "->", v["verdict"], "(predicted", "TRUE)" if v["predicted"] else "FALSE)")
    return out


def compact():
    """One line per class (data, FEM, operators), to paste back."""
    for c in classes():
        mf = os.path.join(OUT, c, "train_manifest.json")
        m = json.load(open(mf)) if os.path.exists(mf) else None
        line = [c, f"train {m['n']}/{m['n_requested']} {m['cpu_seconds_total']:.0f}s" if m else "train -"]
        bf = os.path.join(OUT, c, "bench.json")
        if os.path.exists(bf):
            rows = json.load(open(bf))["rows"]
            line.append("fem " + " ".join(f"{r['impl'][8:11]}{r['n']}b{r['batch']}:{r['seconds_per_sample']:.4f}"
                                          f"/{r['max_rel_diff'] if r['max_rel_diff'] is None else format(r['max_rel_diff'], '.0e')}"
                                          for r in rows))
        for a in ARCHS:
            for s in SEEDS:
                f = os.path.join(HERE, "no_zoo_runs", "final", c, f"{a}_{LOSS}_seed{s}.json")
                if os.path.exists(f):
                    r = json.load(open(f))
                    line.append(f"{a[:4]}{s} " + ("DIVERGED" if r.get("diverged") else
                                                  f"L2 {r['mean_rel_L2']:.2e} H1 {r['mean_rel_H1']:.2e} t {r['train_seconds']:.0f}"))
        print(" | ".join(line))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "data":
        for c in (classes() if a.arg == "all" else [a.arg]):
            try:
                data(c, a.workers)
            except Exception as ex:                            # noqa: BLE001
                print(f"FAILED data {c}: {type(ex).__name__}: {str(ex)[:200]}")
    elif a.cmd == "gpu":
        gpu(int(a.arg), a.device)
    elif a.cmd == "compact":
        compact()
    elif a.cmd == "score":
        score()
    elif a.cmd == "draw":
        print(draw())
