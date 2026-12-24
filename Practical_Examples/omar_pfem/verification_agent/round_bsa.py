"""Round BSA (pre-registered in bsa_preregistration.json before any run of this round): round BS repeated on A100
GPUs. Round BS ran all 70 finished models on one H100 NVL (makalu96), so its throughput results hold for one GPU type
only, and its accuracy results were never checked for dependence on the hardware.

The training code is round_bs, unchanged (same classes, architectures, seeds, batches, budgets, task index); only the
output directory differs: bsa_runs/ instead of bs_runs/. The job is submitted with -R "a100" (the GPU type the HPC
centre's own batch.1gpu script requests, no host names), and every task checks that the GPU is an A100 before it
trains (exit code 3 otherwise, requeued by LSF on another host). Scoring compares bsa_runs with bs_runs.

    python -m omar_pfem.verification_agent.round_bsa gpu <task 1-40> [--device cuda] [--epochs N (smoke only)]
    python -m omar_pfem.verification_agent.round_bsa score
"""
import argparse
import json
import os

import numpy as np

from omar_pfem.verification_agent import round_bs as B

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bsa_runs")
PREREG = os.path.join(HERE, "bsa_preregistration.json")
H100_OUT = B.OUT                                       # bs_runs (round BS, H100)


def _with_out(out, f, *a, **kw):
    old = B.OUT
    B.OUT = out
    try:
        return f(*a, **kw)
    finally:
        B.OUT = old


def gpu(task, device="cuda", log=print, epochs=None, require="A100"):
    import torch
    if device.startswith("cuda"):
        name = torch.cuda.get_device_name(0)
        if require and require not in name:
            log(f"PRECHECK FAILED: GPU {name} on {os.uname()[1]} is not an {require}")
            raise SystemExit(3)
    out = _with_out(OUT, B.gpu, task, device, log, epochs)
    # record the GPU name in every result of this task (round_bs records only the host; new A100 hosts are not in
    # its GPU_TYPE map). A result written earlier on another GPU keeps its own name.
    name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    cls, arch, seed, b = B.task_of(task)
    for bu in B.BUDGETS:
        f = _with_out(OUT, B.path_of, cls, arch, b, bu, seed)
        if os.path.exists(f):
            r = json.load(open(f))
            if "gpu_name" not in r:
                r["gpu_name"] = name
                json.dump(r, open(f, "w"), indent=0, default=float)
    return out


def gpu_name(r):
    """GPU of a result: the recorded name (round BSA), else the type from the host (round BS)."""
    return r.get("gpu_name") or B.gpu_type(r.get("host"))


def _load(out, c, a, b, bu, s):
    return _with_out(out, B._load, c, a, b, bu, s)


def score():
    pre = json.load(open(PREREG))
    keys = [(c, a, b, bu, s) for c in B.CLASSES for a in B.ARCHS for b in B.BATCHES for bu in B.BUDGETS for s in B.SEEDS
            if not (b == B.default_batch(a) and bu == "samples")]
    A = {k: _load(OUT, *k) for k in keys}
    H = {k: _load(H100_OUT, *k) for k in keys}
    gpus = sorted({gpu_name(r) for r in A.values() if r})
    usable = sum(r is not None for r in A.values())
    out = {"preregistration_frozen": pre["frozen_utc"], "usable_models": usable, "gpu_types": gpus, "hypotheses": {}}
    need = pre["min_usable_models"]

    def put(name, flags, num, den):
        n, k = len(flags), int(sum(flags))
        res = (k * den >= num * n) if (usable >= need and n) else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}",
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}
    err = lambda R, c, a, b, bu, s: (R.get((c, a, b, bu, s)) or {}).get("mean_rel_L2")                  # noqa: E731
    thr = lambda r: r["samples_processed"] / r["train_seconds"]                                           # noqa: E731
    big = B.BATCHES[-1]
    ba1, ba2, ba3, ba4, ba5 = [], [], [], [], []
    for c in B.CLASSES:
        for a in B.ARCHS:
            d = B.default_batch(a)
            for s in B.SEEDS:
                r1, rb = A[(c, a, 1, "steps", s)], A[(c, a, big, "steps", s)]
                if r1 and rb and gpu_name(r1) == gpu_name(rb):
                    ba1.append(thr(rb) >= 3 * thr(r1))
                sa = {b: err(A, c, a, b, "steps", s) for b in B.BATCHES}
                sh = {b: err(H, c, a, b, "steps", s) for b in B.BATCHES}
                if all(v is not None for v in sa.values()) and all(v is not None for v in sh.values()):
                    ba2.append(min(sa, key=sa.get) == min(sh, key=sh.get))
                if all(v is not None for v in sa.values()) and sa[d] is not None:
                    ba4.append(min(sa.values()) <= 0.9 * sa[d])
                e_big = err(A, c, a, big, "samples", s)
                if e_big is not None and sa[d] is not None:
                    ba5.append(e_big > sa[d])
    for k in keys:
        if A[k] and H[k]:
            ba3.append(abs(A[k]["mean_rel_L2"] / H[k]["mean_rel_L2"] - 1) <= 0.10)
    put("BA1_throughput_a100", ba1, 2, 3)
    put("BA2_same_best_batch", ba2, 2, 3)
    res3 = None
    if usable >= need and ba3:
        res3 = sum(ba3) * 10 >= 9 * len(ba3)
    out["hypotheses"]["BA3_error_reproducible"] = {"count": f"{sum(ba3)}/{len(ba3)}", "threshold": ">= 9/10",
                                                  "verdict": "INCONCLUSIVE" if res3 is None else ("TRUE" if res3 else "FALSE")}
    put("BA4_bs1_replicates", ba4, 1, 2)
    put("BA5_bs2_replicates", ba5, 2, 3)
    P = pre["hypotheses_and_predictions"]
    for h, v in out["hypotheses"].items():
        p = P[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    out["ratio_a100_over_h100"] = {"%s %s b%d %s seed%d" % k: (A[k]["mean_rel_L2"] / H[k]["mean_rel_L2"])
                                   for k in keys if A[k] and H[k]}
    json.dump(out, open(os.path.join(HERE, "bsa_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, v["count"], v["threshold"], "->", v["verdict"], "(predicted", v["prediction"], ")")
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gpu", "score"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None, help="local smoke tests only")
    a = ap.parse_args()
    if a.cmd == "gpu":
        gpu(int(a.arg), a.device, epochs=a.epochs)
    else:
        score()
