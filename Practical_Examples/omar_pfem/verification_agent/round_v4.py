"""Round V4: the experiments that close the open items of the group standard "NO paper minimum requirements V4"
(Professor Rabczuk, 22 Dec 2026; gap analysis verification_workflow/requirements_V4_gap_analysis.md). Pre-registered
in v4_preregistration.json before any data of this round existed. Only existing tools are used (round MS's
manufactured solutions and solver, no_zoo's operators and training, fem_fast's optimised GPU FEM).

  Part R (V4 items 3, 4, 12, 14; Secs. 2.1, 3, 6, 7.5):  six manufactured families (round MS: smooth and steep on
     the geometries of classes B, D and G). For each: training data solved INDEPENDENTLY at two resolutions,
     t1 = reference level / 2 and t2 = reference level (100 samples each, the same parameters), plus a
     mixed-resolution set (the first 50 of each); 25 test samples solved at six levels (reference / 8 ... x 4), so
     that every model is evaluated at two coarser levels, its training level and two finer levels; validation sets
     (25 samples) at each training level; two out-of-distribution sets at the reference level (field strain and
     field wavenumbers above the training box). Operators: deeponet and transolver_film, losses l2 (data-only) and
     l2h1 (Sobolev), round-Z configurations, 400 epochs, seed 0, validation H1 every 10 epochs with weight
     snapshots (early-stopping audit). Every prediction is evaluated against the EXACT manufactured field.
  Part B (V4 items 10, 11; Secs. 7.3, 7.4, 12):  classes B, C, F (reference level 32, independent test meshes at
     level 64): operator inference batch sweep (1, 2, 4, ... 256 or until memory runs out) with latency, throughput, peak
     GPU memory, fp16 autocast; the optimised FEM (fem_fast, cuDSS) batch sweep 1-32 with peak memory, both at
     levels 32 and 64 on the same GPU.

    python -m omar_pfem.verification_agent.round_v4 data <class>|all [--workers 8]
    python -m omar_pfem.verification_agent.round_v4 gpu <task 1-9> [--device cuda]
    python -m omar_pfem.verification_agent.round_v4 compact
    python -m omar_pfem.verification_agent.round_v4 score
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v4_runs")
PREREG = os.path.join(HERE, "v4_preregistration.json")
R_CLASSES = ("MS_B_smooth", "MS_B_steep", "MS_D_smooth", "MS_D_steep", "MS_G_smooth", "MS_G_steep")
B_CLASSES = ("B_nh_cook", "C_nh_l_bracket", "F_nh_notched_bar")
ARCHS = ("deeponet", "transolver_film")
LOSSES = ("l2", "l2h1")
TRAINS = ("t1", "t2", "mix")
N_TRAIN, N_VAL, N_TEST, N_OOD = 100, 25, 25, 25
SNAP = 10
EPOCHS = 400
SEED = 0
PATIENCE = (20, 50, 100)            # epochs; evaluated post hoc on the recorded validation curve
OOD = {"ood_strain": {"strain": 1.5}, "ood_freq": {"k1": 1.5, "k2": 1.5}}   # upper bound x factor -> [hi, f*hi]
B_LEVELS = (32, 64)
FEM_BATCHES = (1, 2, 4, 8, 16, 32)
MAX_BATCH = 256                     # operator inference batches 1, 2, 4, ... up to this (or until out of memory)
TASKS = 9                           # 1-6: part R (one family each), 7-9: part B (one class each)


def _p(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def levels(cls):
    from omar_pfem.verification_agent import round_ms as MS
    ref = MS.reference(MS.info(cls)["base"])["level"]
    return {"t1": ref // 2, "t2": ref, "test": tuple(ref * f // 8 for f in (1, 2, 4, 8, 16, 32))}


def _sample(cls, n, seed, ood=None):
    """Latin hypercube in the class box; for an OOD set the named parameters are drawn uniformly in [hi, f*hi]."""
    from omar_pfem.verification_agent import dataset_platform as P
    Ps = P.sample(cls, n, seed)
    if ood:
        C = P.CLASSES[cls]
        rng = np.random.default_rng(seed + 1000)
        for k, f in ood.items():
            j = C["names"].index(k)
            hi = C["box"][k][1]
            Ps[:, j] = rng.uniform(hi, f * hi, n)
    return Ps


# ================================================================== part R: data ===================
def _save(f, Ps, rs, level, mesh):
    arr = {}
    for i, r in enumerate(rs):
        arr[f"nodes_{i}"], arr[f"elements_{i}"], arr[f"u_{i}"] = r[0], r[1], r[2]
    np.savez_compressed(f, params=np.array(Ps), seconds=np.array([r[3] for r in rs]),
                        load_steps=np.array([r[4] for r in rs]), level=level, mesh=mesh,
                        aux=np.array([r[5] for r in rs]), exact=json.dumps([r[6] for r in rs]), **arr)


def data(cls, workers=8, log=print):
    """All splits of one manufactured family (resumable per split). Parameters that fail (field not admissible,
    no convergence) are excluded and listed; the test levels use exactly the test samples kept at the reference
    level (their stored field amplitudes)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from omar_pfem.verification_agent import round_ms as MS
    ref = MS.reference(MS.info(cls)["base"])
    L = levels(cls)
    d = os.path.join(HERE, "no_runs", cls)
    os.makedirs(d, exist_ok=True)
    mf = _p(cls, "data_manifest.json")
    man = json.load(open(mf)) if os.path.exists(mf) else {"class": cls, "reference": ref, "levels": L, "splits": {}}
    specs = [("v4_train_t1", N_TRAIN, 0, L["t1"], None), ("v4_train_t2", N_TRAIN, 0, L["t2"], None),
             ("v4_val_t1", N_VAL, 4, L["t1"], None), ("v4_val_t2", N_VAL, 4, L["t2"], None),
             ("v4_test_ref", N_TEST, 1, L["t2"], None)] + \
            [(name, N_OOD, 5 + k, L["t2"], o) for k, (name, o) in enumerate(OOD.items())]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for name, n, seed, lev, ood in specs:
            f = os.path.join(d, f"{name}.npz")
            if name in man["splits"] and os.path.exists(f):
                continue
            Ps = _sample(cls, n, seed, ood)
            kept, rs, failed = [], [], []
            for j, (r, e) in enumerate(ex.map(MS._one, [(cls, p, lev, ref["mesh"], ref) for p in Ps])):
                if r is None:
                    failed.append({"index": j, "error": e})
                    log(f"{cls} {name} {j} EXCLUDED: {e}")
                    continue
                kept.append(j)
                rs.append(r)
            _save(f, Ps[kept], rs, lev, ref["mesh"])
            man["splits"][name] = {"n": len(kept), "n_requested": n, "seed": seed, "level": lev, "excluded": failed,
                                   "cpu_seconds_total": float(sum(r[3] for r in rs)),
                                   "fem_vs_exact_L2_mean": float(np.mean([r[6]["rel_L2"] for r in rs])) if rs else None}
            json.dump(man, open(mf, "w"), indent=1, default=float)
            log(f"{cls} {name}: {len(kept)}/{n} at level {lev}")
        # the test samples at every test level (stored amplitudes of the reference-level test split)
        z = np.load(os.path.join(d, "v4_test_ref.npz"))
        for lev in L["test"]:
            name = f"v4_test_L{lev}"
            f = os.path.join(d, f"{name}.npz")
            if name in man["splits"] and os.path.exists(f):
                continue
            kept, rs, failed = [], [], []
            for j, (r, e) in enumerate(ex.map(MS._one, [(cls, p, lev, ref["mesh"], ref, ax)
                                                        for p, ax in zip(z["params"], z["aux"])])):
                if r is None:
                    failed.append({"index": j, "error": e})
                    log(f"{cls} {name} {j} EXCLUDED: {e}")
                    continue
                kept.append(j)
                rs.append(r)
            _save(f, z["params"][kept], rs, lev, ref["mesh"])
            man["splits"][name] = {"n": len(kept), "n_requested": len(z["params"]), "level": lev, "excluded": failed,
                                   "test_indices": kept, "cpu_seconds_total": float(sum(r[3] for r in rs)),
                                   "fem_vs_exact_L2_mean": float(np.mean([r[6]["rel_L2"] for r in rs])) if rs else None,
                                   "fem_vs_exact_H1_mean": float(np.mean([r[6]["rel_H1"] for r in rs])) if rs else None,
                                   "nodes_mean": float(np.mean([len(r[0]) for r in rs])) if rs else None}
            json.dump(man, open(mf, "w"), indent=1, default=float)
            log(f"{cls} {name}: {len(kept)} samples")
    # mixed-resolution training and validation sets: the first half of each level's set
    for kind, n in (("train", N_TRAIN // 2), ("val", N_VAL // 2 + 1)):
        f = os.path.join(d, f"v4_{kind}_mix.npz")
        if os.path.exists(f):
            continue
        z1, z2 = np.load(os.path.join(d, f"v4_{kind}_t1.npz")), np.load(os.path.join(d, f"v4_{kind}_t2.npz"))
        arr, P_, sec, st, ax, k = {}, [], [], [], [], 0
        for z in (z1, z2):
            for i in range(min(n, len(z["params"]))):
                arr[f"nodes_{k}"], arr[f"elements_{k}"], arr[f"u_{k}"] = z[f"nodes_{i}"], z[f"elements_{i}"], z[f"u_{i}"]
                P_.append(z["params"][i])
                sec.append(z["seconds"][i])
                st.append(z["load_steps"][i])
                ax.append(z["aux"][i])
                k += 1
        np.savez_compressed(f, params=np.array(P_), seconds=np.array(sec), load_steps=np.array(st),
                            level=int(z2["level"]), mesh=str(z2["mesh"]), aux=np.array(ax), **arr)
    return man


# ================================================================== part R: operators ==============
def _exact_errors(cls, samples, preds, aux):
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import round_ms as MS
    rows = []
    for s, pr, ax in zip(samples, preds, aux):
        prob = G2.make(MS.info(cls)["description"](s["p"]))
        field = MS.Field.__new__(MS.Field)
        MS._restore(field, cls, s["p"], prob, ax)
        rows.append(MS.errors(s["x"], s["e"], pr, field, ref_nodal=s["u"]))
    return rows


def _predict(model, samples, arch, scale, device):
    import torch
    from omar_pfem.verification_agent import no_zoo as Z
    out = []
    with torch.no_grad():
        for s in samples:
            b = Z.make_batch([s], arch, device)
            out.append(Z.split_out(model(b), b, arch)[0].cpu().numpy().astype(np.float64) * scale)
    return out


def _mean(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return float(np.mean(v)) if v else None


def run(cls, arch, loss, train, device="cuda", log=print, epochs=None):
    """One model: train on v4_train_<train>, snapshots every SNAP epochs on v4_val_<train>; then the final model on
    the six test levels and the two OOD sets, and every snapshot on the test set at the training level, all
    against the exact field."""
    from omar_pfem.verification_agent import no_zoo as Z
    from omar_pfem.verification_agent import round_ng as NG
    path = _p(cls, f"{arch}_{loss}_{train}.json")
    if os.path.exists(path):
        return json.load(open(path))
    L = levels(cls)
    tlev = L["t2"] if train == "mix" else L[train]
    tests = [f"v4_test_L{n}" for n in L["test"]]
    D = Z.ClassData(cls, train_split=f"v4_train_{train}", extra_tests=False, test_split=f"v4_test_L{tlev}",
                    extra_splits=tuple([f"v4_val_{train}"] + tests + list(OOD)))
    d = os.path.join(HERE, "no_runs", cls)
    r = Z.train_eval(D, arch, NG.CFG[arch], np.arange(len(D.samples["train"])), "test", range(len(D.samples["test"])),
                     epochs or EPOCHS, SEED, device, loss=loss, log=log, snap_every=SNAP, val_split=f"v4_val_{train}",
                     keep_model=True)
    if r.get("diverged"):
        json.dump(r, open(path, "w"), indent=0, default=float)
        return r
    model, snaps = r.pop("_model"), r.pop("_snapshots")
    r.pop("other_meshes", None)
    ex = {}
    for sp in tests + list(OOD):
        aux = np.load(os.path.join(d, f"{sp}.npz"))["aux"]
        rows = _exact_errors(cls, D.samples[sp], _predict(model, D.samples[sp], arch, D.scale, device), aux)
        ex[sp] = {"level": int(np.load(os.path.join(d, f"{sp}.npz"))["level"]),
                  **{k: _mean(rows, k) for k in ("rel_L2", "rel_H1", "stress_L2", "vs_ref_rel_L2", "vs_ref_rel_H1")},
                  "max_rel_L2": float(np.max([x["rel_L2"] for x in rows])), "nonfinite": _mean(rows, "nonfinite"),
                  "n": len(rows), "nodes_mean": float(np.mean([len(s["x"]) for s in D.samples[sp]]))}
    # early-stopping audit: every snapshot on the test samples at the training level (exact field)
    aux_t = np.load(os.path.join(d, f"v4_test_L{tlev}.npz"))["aux"]
    curve = []
    for (ep, sd), (_, vl2, vh1) in zip(snaps, r["val_curve"]):
        model.load_state_dict(sd)
        rows = _exact_errors(cls, D.samples["test"], _predict(model, D.samples["test"], arch, D.scale, device), aux_t)
        curve.append({"epoch": ep, "val_L2": vl2, "val_H1": vh1, "test_L2": _mean(rows, "rel_L2"),
                      "test_H1": _mean(rows, "rel_H1")})
    r |= {"class": cls, "arch": arch, "loss": loss, "train": train, "train_level": tlev, "exact": ex,
          "es_curve": curve, "epochs": epochs or EPOCHS, "n_train": len(D.samples["train"]), "cfg": NG.CFG[arch]}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"V4 {cls} {arch} {loss} {train}: " + " ".join(f"L{v['level']}:{v['rel_L2']:.2e}" for v in ex.values()))
    return r


# ================================================================== part B: batching and memory ====
def batchmem(cls, device="cuda", log=print, epochs=None):
    import torch
    from omar_pfem.verification_agent import fem_fast as FF
    from omar_pfem.verification_agent import no_zoo as Z
    from omar_pfem.verification_agent import round_ng as NG
    path = _p(cls, "batchmem.json")
    R = json.load(open(path)) if os.path.exists(path) else {"class": cls, "gpu": torch.cuda.get_device_name(0)
                                                            if device.startswith("cuda") else "cpu", "no": {}, "fem": {}}
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    peak0 = (lambda: torch.cuda.reset_peak_memory_stats()) if device.startswith("cuda") else (lambda: None)
    peak = (lambda: torch.cuda.max_memory_allocated() / 2 ** 20) if device.startswith("cuda") else (lambda: None)
    splits = {32: "test", 64: "test_M64"}
    for arch in ARCHS:
        if arch in R["no"]:
            continue
        D = Z.ClassData(cls, extra_tests=True)
        r = Z.train_eval(D, arch, NG.CFG[arch], np.arange(len(D.samples["train"])), "test",
                         range(len(D.samples["test"])), epochs or EPOCHS, SEED, device, loss="l2h1", log=log,
                         keep_model=True)
        model = r.pop("_model")
        model.eval()
        res = {"train_seconds": r["train_seconds"], "n_param": r["n_param"], "levels": {}}
        for lev, sp in splits.items():
            S = D.samples[sp]
            rows, b = [], 1
            while b <= MAX_BATCH:
                ss = [S[i % len(S)] for i in range(b)]
                try:
                    with torch.no_grad():
                        bt = Z.make_batch(ss, arch, device)
                        model(bt)                                   # warm-up
                        sync()
                        peak0()
                        t0 = time.perf_counter()
                        for _ in range(3):
                            model(bt)
                        sync()
                        dt = (time.perf_counter() - t0) / 3
                    rows.append({"batch": b, "latency_s": dt, "throughput": b / dt, "peak_mb": peak()})
                except RuntimeError as e:                           # out of memory: the maximum feasible batch is known
                    rows.append({"batch": b, "failed": str(e)[:80]})
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    break
                b *= 2
            ok = [x for x in rows if "failed" not in x]
            fp16 = None
            if device.startswith("cuda") and ok:
                with torch.no_grad():
                    s0 = [S[0]]
                    bt = Z.make_batch(s0, arch, device)
                    p32 = Z.split_out(model(bt), bt, arch)[0].float()
                    with torch.autocast("cuda", dtype=torch.float16):
                        model(bt)
                        sync()
                        t0 = time.perf_counter()
                        for _ in range(3):
                            o16 = model(bt)
                        sync()
                        t16 = (time.perf_counter() - t0) / 3
                    p16 = Z.split_out(o16, bt, arch)[0].float()
                fp16 = {"latency_s": t16, "speedup_vs_fp32_b1": ok[0]["latency_s"] / t16,
                        "rel_change": float(torch.linalg.norm(p16 - p32) / torch.linalg.norm(p32))}
            res["levels"][str(lev)] = {"split": sp, "nodes_mean": float(np.mean([len(s["x"]) for s in S])),
                                       "rows": rows, "max_batch": max((x["batch"] for x in ok), default=0),
                                       "best_batch": max(ok, key=lambda x: x["throughput"])["batch"] if ok else None,
                                       "best_throughput": max((x["throughput"] for x in ok), default=None),
                                       "fp16": fp16}
        R["no"][arch] = res
        json.dump(R, open(path, "w"), indent=0, default=float)
        log(f"V4 batchmem {cls} {arch} done")
    if device.startswith("cuda"):
        for lev in B_LEVELS:
            if str(lev) in R["fem"]:
                continue
            lv = FF._levels(cls, lev, range(10))
            rows = []
            for bs in FEM_BATCHES:
                try:
                    Ds = [FF.Discretisation(p, L, device) for p, L in (lv * (bs // len(lv) + 1))[:bs]]
                    B = FF.Batch(Ds)
                    steps = _fem_steps(FF, B)                       # warm-up; load steps as in round_ng.bench
                    sync()
                    peak0()
                    t0 = time.perf_counter()
                    FF.solve_cudss(FF.Batch(Ds), nsteps=steps)
                    sync()
                    dt = time.perf_counter() - t0
                    rows.append({"batch": bs, "latency_s": dt, "throughput": bs / dt, "peak_mb": peak(),
                                 "n_dof": int(Ds[0].m), "load_steps": steps})
                except Exception as e:                              # noqa: BLE001
                    rows.append({"batch": bs, "failed": f"{type(e).__name__}: {str(e)[:80]}"})
                    torch.cuda.empty_cache()
                    break
                del Ds, B
                torch.cuda.empty_cache()
            ok = [x for x in rows if "failed" not in x]
            R["fem"][str(lev)] = {"rows": rows, "max_batch": max((x["batch"] for x in ok), default=0),
                                  "best_batch": max(ok, key=lambda x: x["throughput"])["batch"] if ok else None,
                                  "best_throughput": max((x["throughput"] for x in ok), default=None)}
            json.dump(R, open(path, "w"), indent=0, default=float)
            log(f"V4 FEM batches {cls} level {lev} done")
    return R


def _fem_steps(FF, B):
    err = None
    for steps in (1, 2, 4, 8):
        try:
            FF.solve_cudss(B, nsteps=steps)
            return steps
        except Exception as e:                                 # noqa: BLE001
            err = e
    raise RuntimeError(f"no convergence with 8 load steps: {err}")


def gpu(task, device="cuda", log=print, epochs=None):
    import traceback
    import torch
    log(f"V4 task {task} on {os.uname()[1]}, {torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}")
    jobs = []
    if task <= len(R_CLASSES):
        cls = R_CLASSES[task - 1]
        jobs = [(run, (cls, a, lo, t, device)) for t in TRAINS for lo in LOSSES for a in ARCHS]
    else:
        jobs = [(batchmem, (B_CLASSES[task - 1 - len(R_CLASSES)], device))]
    for f, a in jobs:
        try:
            f(*a, log=log, epochs=epochs)
        except Exception:                                      # noqa: BLE001
            log(f"FAILED {f.__name__} {a}")
            traceback.print_exc()


# ================================================================== score ==========================
def es_stop(curve, patience):
    """Validation-H1 early stopping on the recorded curve: stop when no improvement for `patience` epochs;
    the checkpoint used is the best one so far."""
    best, best_ep, stop = math.inf, None, curve[-1]["epoch"]
    for c in curve:
        if c["val_H1"] < best:
            best, best_ep = c["val_H1"], c["epoch"]
        elif c["epoch"] - best_ep >= patience:
            stop = c["epoch"]
            break
    chk = next(c for c in curve if c["epoch"] == best_ep)
    return {"stop_epoch": stop, "best_epoch": best_ep, "test_H1": chk["test_H1"], "test_L2": chk["test_L2"]}


def score():
    pre = json.load(open(PREREG))
    runs = {}
    for c in R_CLASSES:
        for a in ARCHS:
            for lo in LOSSES:
                for t in TRAINS:
                    f = os.path.join(OUT, c, f"{a}_{lo}_{t}.json")
                    if os.path.exists(f):
                        r = json.load(open(f))
                        if not r.get("diverged"):
                            runs[(c, a, lo, t)] = r
    out = {"preregistration_frozen": pre["frozen_utc"], "runs": len(runs), "hypotheses": {}}

    def put(name, k, n, num, den, need):
        res = (k * den >= num * n) if n >= need else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}",
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}

    def lev_err(r, f, q="rel_L2"):
        return r["exact"][f"v4_test_L{int(r['train_level'] * f)}"][q]

    single = [(k, r) for k, r in runs.items() if k[3] in ("t1", "t2")]
    need = pre["min_usable_runs"]
    for name, arch in (("V1a_finer_deeponet", "deeponet"), ("V1b_finer_film", "transolver_film")):
        sel = [r for k, r in single if k[1] == arch]
        put(name, sum(max(lev_err(r, 2), lev_err(r, 4)) <= 1.1 * lev_err(r, 1) for r in sel), len(sel), 2, 3,
            need // 2)
    put("V2_coarser", sum(lev_err(r, 0.25) >= 2 * lev_err(r, 1) for _, r in single), len(single), 2, 3, need)
    pairs = [(runs[(c, a, "l2", t)], runs[(c, a, "l2h1", t)]) for (c, a, lo, t) in runs
             if lo == "l2" and (c, a, "l2h1", t) in runs]
    put("V3_sobolev_H1", sum(b["exact"][f"v4_test_L{b['train_level']}"]["rel_H1"] <
                             a["exact"][f"v4_test_L{a['train_level']}"]["rel_H1"] for a, b in pairs), len(pairs), 2, 3,
        need // 2)
    mixc = []
    for (c, a, lo, t), r in runs.items():
        if t == "mix" and (c, a, lo, "t1") in runs and (c, a, lo, "t2") in runs:
            levs = [f"v4_test_L{runs[(c, a, lo, t_)]['train_level']}" for t_ in ("t1", "t2")]   # both seen levels
            worst = lambda rr: max(rr["exact"][s]["rel_L2"] for s in levs)    # noqa: E731
            mixc.append(worst(r) <= min(worst(runs[(c, a, lo, "t1")]), worst(runs[(c, a, lo, "t2")])))
    put("V4_mixed", sum(mixc), len(mixc), 1, 2, need // 6)
    es = [(es_stop(r["es_curve"], 50), r) for r in runs.values() if r.get("es_curve")]
    put("V5a_es_accuracy", sum(s["test_H1"] <= 1.05 * r["es_curve"][-1]["test_H1"] for s, r in es), len(es), 2, 3, need)
    put("V5b_es_saving", sum(s["stop_epoch"] <= 0.75 * r["es_curve"][-1]["epoch"] for s, r in es), len(es), 1, 2, need)
    t2 = [r for k, r in runs.items() if k[3] == "t2"]
    for name, sp in (("V6_ood_strain", "ood_strain"), ("V7_ood_freq", "ood_freq")):
        put(name, sum(r["exact"][sp]["rel_L2"] >= 2 * r["exact"][f"v4_test_L{r['train_level']}"]["rel_L2"] for r in t2),
            len(t2), 2, 3, need // 3)
    # V8: the reference FEM on the OOD sets (data manifests)
    fem = []
    for c in R_CLASSES:
        mf = os.path.join(OUT, c, "data_manifest.json")
        if os.path.exists(mf):
            m = json.load(open(mf))["splits"]
            if all(s in m for s in ("v4_test_ref", "ood_strain", "ood_freq")) and m["v4_test_ref"]["fem_vs_exact_L2_mean"]:
                fem += [m[s]["fem_vs_exact_L2_mean"] <= 2 * m["v4_test_ref"]["fem_vs_exact_L2_mean"]
                        for s in ("ood_strain", "ood_freq")]
    put("V8_fem_ood", sum(fem), len(fem), 2, 3, 6)
    bm = {}
    for c in B_CLASSES:
        f = os.path.join(OUT, c, "batchmem.json")
        if os.path.exists(f):
            bm[c] = json.load(open(f))
    v9 = [(R["no"][a]["levels"]["64"]["best_batch"] or 0) < (R["no"][a]["levels"]["32"]["best_batch"] or 0)
          for R in bm.values() for a in ARCHS if a in R["no"]]
    put("V9_batch_shrinks", sum(v9), len(v9), 1, 2, 4)
    v10 = []
    for R in bm.values():
        for a in ARCHS:
            if a not in R["no"] or "32" not in R["fem"]:
                continue
            rows = [x for x in R["no"][a]["levels"]["32"]["rows"] if "failed" not in x]
            fem_ok = [x for x in R["fem"]["32"]["rows"] if "failed" not in x]
            if not rows or not fem_ok:
                continue
            budget = max(x["peak_mb"] for x in fem_ok)                # the FEM's peak memory at its largest batch
            no_in = [x["throughput"] for x in rows if x["peak_mb"] <= budget] or [rows[0]["throughput"]]
            v10.append(max(no_in) > max(x["throughput"] for x in fem_ok))
    put("V10_equal_memory", sum(v10), len(v10), 1, 1, 4)
    v11 = [R["no"][a]["levels"][lv]["fp16"]["rel_change"] <= 1e-3 for R in bm.values() for a in ARCHS
           if a in R["no"] for lv in ("32", "64") if R["no"][a]["levels"][lv].get("fp16")]
    put("V11_fp16", sum(v11), len(v11), 2, 3, 4)
    H = pre["hypotheses_and_predictions"]
    for h, v in out["hypotheses"].items():
        p = H[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    out["es_patience_sensitivity"] = {str(P): {"median_stop_epoch": float(np.median([es_stop(r["es_curve"], P)["stop_epoch"] for _, r in es])) if es else None}
                                      for P in PATIENCE}
    json.dump(out, open(os.path.join(HERE, "v4_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, v["count"], v["threshold"], "->", v["verdict"], "(predicted", v["prediction"], ")")
    return out


def compact():
    for c in R_CLASSES:
        line = [c]
        for a in ARCHS:
            for lo in LOSSES:
                for t in TRAINS:
                    f = os.path.join(OUT, c, f"{a}_{lo}_{t}.json")
                    if os.path.exists(f):
                        r = json.load(open(f))
                        line.append(f"{a[:4]}-{lo}-{t} " + ("DIVERGED" if r.get("diverged") else " ".join(
                            f"{v['rel_L2']:.1e}" for v in r["exact"].values())))
        print(" | ".join(line))
    for c in B_CLASSES:
        f = os.path.join(OUT, c, "batchmem.json")
        if os.path.exists(f):
            R = json.load(open(f))
            print(c, {a: {lv: (v["best_batch"], v["max_batch"]) for lv, v in R["no"][a]["levels"].items()} for a in R["no"]},
                  {lv: (v["best_batch"], v["max_batch"]) for lv, v in R["fem"].items()})


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None, help="local smoke tests only")
    a = ap.parse_args()
    if a.cmd == "data":
        for c in (R_CLASSES if a.arg == "all" else [a.arg]):
            try:
                data(c, a.workers)
            except Exception as ex:                            # noqa: BLE001
                print(f"FAILED data {c}: {type(ex).__name__}: {str(ex)[:200]}")
    elif a.cmd == "gpu":
        gpu(int(a.arg), a.device, epochs=a.epochs)
    elif a.cmd == "compact":
        compact()
    elif a.cmd == "score":
        score()
