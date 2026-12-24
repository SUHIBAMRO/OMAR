"""Round BS: training batch-size sensitivity of the operators at an equal optimisation budget (group standard
"NO paper minimum requirements V4", Sec. 7.3: "test training and inference batch-size sensitivity separately ...
equalize the optimization budget (optimizer steps or processed samples) rather than only the number of epochs ...
re-test when resolution/DOF changes materially"). Inference batches were measured in round V4; this round closes
the training side (item 10). Pre-registered in bs_preregistration.json before any training of this round.
Only existing tools: no_zoo.ClassData / train_eval with the round-Z configurations (round_ng.CFG), loss l2h1.

  Classes:  G_nh_stepped_plate (3,290 unknowns at its reference level) and E_nh_square_hole (27,924): the FIRST 96
            stored training samples (E has 98 stored, 2 were excluded at generation) and the 25 test samples.
  Batches:  1, 2, 4, 8, 16 (divisors of 96, so that both budgets are exact).
  Budgets:  "steps"   - the same number of optimiser steps as the default configuration (deeponet batch 4,
                        transolver_film batch 1, 400 epochs): epochs = 400 * ceil(96/default) / ceil(96/batch);
            "samples" - the same number of processed samples (400 epochs for every batch).
            The default batch is the same model under both budgets (trained once). Learning rate, weight decay,
            one-cycle schedule (over the run's total steps) and gradient clipping unchanged.
  Seeds:    0 and 1.
  Recorded: test rel. L2 / H1 (no_zoo), training wall time, steps, processed samples, peak GPU memory in training;
            a batch that does not fit in GPU memory is recorded as "out of memory" (a result, not a failure).
  Tasks:    40 = class x architecture x seed x batch (both budgets of one batch per task). Resumable.

    python -m omar_pfem.verification_agent.round_bs gpu <task 1-40> [--device cuda]
    python -m omar_pfem.verification_agent.round_bs precheck        # stored data present? (read-only)
    python -m omar_pfem.verification_agent.round_bs score
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bs_runs")
PREREG = os.path.join(HERE, "bs_preregistration.json")
CLASSES = ("G_nh_stepped_plate", "E_nh_square_hole")
ARCHS = ("deeponet", "transolver_film")
SEEDS = (0, 1)
BATCHES = (1, 2, 4, 8, 16)
BUDGETS = ("steps", "samples")
N_TRAIN = 96
BASE_EPOCHS = 400
LOSS = "l2h1"
TASKS = len(CLASSES) * len(ARCHS) * len(SEEDS) * len(BATCHES)
# 23 Dec (amendment before any BS run): GPU type of the BatchGPU hosts (bhosts -gpu -l: memory, factor); throughput
# is compared only between runs on the same type (BS3), because the tasks of one comparison can land on different hosts
GPU_TYPE = {"makalu85": "A100-40GB", "makalu87": "A100-40GB", "makalu91": "A100-40GB", "makalu94": "A100-80GB",
            "makalu96": "H100-NVL"}


def gpu_type(host):
    """GPU type of a recorded host name (the cluster records the full name, e.g. makalu96.rz.tu-ilmenau.de)."""
    h = (host or "").split(".")[0]
    return GPU_TYPE.get(h, h)


def default_batch(arch):
    from omar_pfem.verification_agent import round_ng as NG
    return NG.CFG[arch]["batch"]


def epochs_for(arch, batch, budget):
    """Epochs that give the budget exactly (raises if it cannot be matched exactly)."""
    if budget == "samples":
        return BASE_EPOCHS
    steps = BASE_EPOCHS * math.ceil(N_TRAIN / default_batch(arch))
    spe = math.ceil(N_TRAIN / batch)
    if steps % spe:
        raise ValueError(f"{arch} batch {batch}: {steps} steps are not a multiple of {spe} steps per epoch")
    return steps // spe


def task_of(task):
    """Task 1..40 -> (class, architecture, seed, batch); class-major, then architecture, seed, batch."""
    if not 1 <= task <= TASKS:
        raise ValueError(f"task {task} outside 1..{TASKS}")
    i = task - 1
    nb, ns, na = len(BATCHES), len(SEEDS), len(ARCHS)
    return CLASSES[i // (na * ns * nb)], ARCHS[(i // (ns * nb)) % na], SEEDS[(i // nb) % ns], BATCHES[i % nb]


def _p(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def path_of(cls, arch, batch, budget, seed):
    if batch == default_batch(arch):                     # one model serves both budgets
        budget = "steps"
    return os.path.join(OUT, cls, f"{arch}_b{batch}_{budget}_seed{seed}.json")


def run(cls, arch, batch, budget, seed, device="cuda", log=print, epochs=None):
    import torch
    from omar_pfem.verification_agent import no_zoo as Z
    from omar_pfem.verification_agent import round_ng as NG
    path = path_of(cls, arch, batch, budget, seed)
    if os.path.exists(path):
        return json.load(open(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    D = Z.ClassData(cls, n_train=N_TRAIN, extra_tests=False)
    n = len(D.samples["train"])
    if n != N_TRAIN:
        raise RuntimeError(f"{cls}: {n} training samples, the budgets assume {N_TRAIN}")
    ep = epochs or epochs_for(arch, batch, budget)
    cfg = dict(NG.CFG[arch], batch=batch)
    meta = {"class": cls, "arch": arch, "batch": batch, "budget": budget if batch != default_batch(arch) else "both",
            "seed": seed, "epochs": ep, "steps": ep * math.ceil(n / batch), "samples_processed": ep * n,
            "loss": LOSS, "cfg": cfg, "default_batch": default_batch(arch), "host": os.uname()[1]}
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        r = Z.train_eval(D, arch, cfg, np.arange(n), "test", range(len(D.samples["test"])), ep, seed, device,
                         loss=LOSS, log=lambda *a: None)
    except torch.cuda.OutOfMemoryError as e:            # a result: the batch does not fit
        r = {"out_of_memory": True, "error": str(e)[:200]}
        torch.cuda.empty_cache()
    r.pop("other_meshes", None)
    r |= meta | {"wall_seconds": time.perf_counter() - t0,
                 "peak_train_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"BS {cls} {arch} b{batch} {meta['budget']} seed{seed}: epochs {ep}, steps {meta['steps']}, "
        + ("OUT OF MEMORY" if r.get("out_of_memory") else "DIVERGED" if r.get("diverged") else
           f"L2 {r['mean_rel_L2']:.3e} H1 {r['mean_rel_H1']:.3e}, {r['train_seconds']:.0f} s"))
    return r


def gpu(task, device="cuda", log=print, epochs=None):
    import traceback
    import torch
    cls, arch, seed, b = task_of(task)
    log(f"BS task {task}: {cls} {arch} seed {seed} batch {b} on {os.uname()[1]}, "
        f"{torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}")
    budgets = ("steps",) if b == default_batch(arch) else BUDGETS
    for bu in budgets:
        try:
            run(cls, arch, b, bu, seed, device, log, epochs)
        except Exception:                                  # noqa: BLE001
            log(f"FAILED run {cls} {arch} b{b} {bu} seed{seed}")
            traceback.print_exc()


def precheck(log=print):
    """Read-only: stored train/test sets present with the expected sample counts; every budget exact."""
    ok = True
    for cls in CLASSES:
        for sp, n in (("train", N_TRAIN), ("test", 25)):
            f = os.path.join(HERE, "no_runs", cls, f"{sp}.npz")
            if not os.path.exists(f):
                log(f"MISSING {cls}/{sp}.npz")
                ok = False
                continue
            m = len(np.load(f)["params"])
            if m < n:
                log(f"{cls}/{sp}.npz has {m} samples, at least {n} needed")
                ok = False
    for a in ARCHS:
        for b in BATCHES:
            for bu in BUDGETS:
                epochs_for(a, b, bu)                      # raises if a budget is not exact
    log(f"{len(CLASSES)} classes, {TASKS} tasks: " + ("ALL PRESENT, budgets exact" if ok else "NOT READY"))
    return ok


# ================================================================== score ===========================
def _load(cls, arch, b, bu, s):
    f = path_of(cls, arch, b, bu, s)
    if not os.path.exists(f):
        return None
    r = json.load(open(f))
    return None if (r.get("diverged") or r.get("out_of_memory")) else r


def score():
    pre = json.load(open(PREREG))
    R = {(c, a, b, bu, s): _load(c, a, b, bu, s) for c in CLASSES for a in ARCHS for b in BATCHES for bu in BUDGETS
         for s in SEEDS}
    files = {k: os.path.exists(path_of(*k)) for k in R}
    oom = sorted({(k[0], k[1], k[2]) for k in R if files[k] and json.load(open(path_of(*k))).get("out_of_memory")})
    usable = len({path_of(*k) for k, v in R.items() if v is not None})    # unique models (the default batch serves both budgets)
    out = {"preregistration_frozen": pre["frozen_utc"], "usable_models": usable, "out_of_memory": oom,
           "hypotheses": {}}
    need = pre["min_usable_models"]

    def put(name, flags, num, den):
        k, n = sum(flags), len(flags)
        res = (k * den >= num * n) if (usable >= need and n > 0) else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}",
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}

    def err(c, a, b, bu, s, q="mean_rel_L2"):
        r = R[(c, a, b, bu, s)]
        return r[q] if r else None

    cases = [(c, a, s) for c in CLASSES for a in ARCHS for s in SEEDS]
    bs1, bs2, bs3 = [], [], []
    best = {}
    for c, a, s in cases:
        d = default_batch(a)
        e_def = err(c, a, d, "steps", s)
        st = {b: err(c, a, b, "steps", s) for b in BATCHES}
        sa = {b: err(c, a, b, "samples", s) for b in BATCHES}
        if e_def is not None and all(v is not None for v in st.values()):
            bs1.append(min(st.values()) <= 0.9 * e_def)
            best[(c, a, s)] = min(st, key=st.get)
        big = BATCHES[-1]
        if e_def is not None and sa[big] is not None:
            bs2.append(sa[big] > e_def)
        r1, rb = R[(c, a, 1, "steps", s)], R[(c, a, big, "steps", s)]
        if r1 and rb and gpu_type(r1.get("host")) == gpu_type(rb.get("host")):
            bs3.append(rb["samples_processed"] / rb["train_seconds"] >= 3 * r1["samples_processed"] / r1["train_seconds"])
    put("BS1_steps_gain", bs1, 1, 2)
    put("BS2_samples_large_batch_worse", bs2, 2, 3)
    put("BS3_throughput", bs3, 2, 3)
    bs4 = [best[(CLASSES[0], a, s)] == best[(CLASSES[1], a, s)] for a in ARCHS for s in SEEDS
           if (CLASSES[0], a, s) in best and (CLASSES[1], a, s) in best]
    put("BS4_same_best_batch", bs4, 1, 2)
    bs5 = []
    for c in CLASSES:
        for a in ARCHS:
            per = {b: [err(c, a, b, "steps", s) for s in SEEDS] for b in BATCHES}
            if all(None not in v for v in per.values()):
                means = [float(np.mean(v)) for v in per.values()]
                seed_diff = float(np.mean([abs(v[0] - v[1]) for v in per.values()]))
                bs5.append(max(means) - min(means) > seed_diff)
    put("BS5_effect_above_seed_noise", bs5, 2, 3)
    H = pre["hypotheses_and_predictions"]
    for h, v in out["hypotheses"].items():
        p = H[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    out["best_batch_equal_steps"] = {f"{c} {a} seed{s}": b for (c, a, s), b in best.items()}
    out["table"] = {f"{c} {a}": {f"b{b} {bu}": [err(c, a, b, bu, s) for s in SEEDS] for b in BATCHES for bu in BUDGETS}
                    for c in CLASSES for a in ARCHS}
    out["peak_train_mb"] = {f"{c} {a} b{b}": max((R[(c, a, b, bu, s)] or {}).get("peak_train_mb") or 0
                                                  for bu in BUDGETS for s in SEEDS) for c in CLASSES for a in ARCHS
                            for b in BATCHES}
    json.dump(out, open(os.path.join(HERE, "bs_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, v["count"], v["threshold"], "->", v["verdict"], "(predicted", v["prediction"], ")")
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None, help="local smoke tests only")
    a = ap.parse_args()
    if a.cmd == "gpu":
        gpu(int(a.arg), a.device, epochs=a.epochs)
    elif a.cmd == "precheck":
        precheck()
    elif a.cmd == "score":
        score()
