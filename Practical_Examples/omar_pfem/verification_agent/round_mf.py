"""Round MF (26 Dec 2026): label fidelity and multi-fidelity operator training (pre-registration
mf_preregistration.json). Professor Rabczuk's 'label resolution' and multi-fidelity directions.

Question: at the same data-generation cost, are many cheap coarse labels (graded level 8) plus a few reference labels
(level 32) better training data than reference labels alone?
Data (no_runs/<class>/): train (100 reference labels, level 32), train_L8 (the same 100 parameter draws solved at
level 8), test (25 reference labels). The CPU DeepONet of round CE (no_models.build('deeponet'), node-wise
relative-L2 loss, Adam 1e-3 with cosine decay), trained on the nodes of each label's own mesh (mesh-free trunk).
Cost of the labels: k = round(100 * median t(level 8) / median t(reference)) reference labels cost as much as the
100 level-8 labels, with the times re-measured on this machine in round NC (ncqc_runs/_timing, same process).
Configurations (per class, seeds 0 and 1; 8000 optimiser steps in total for every configuration):
  F25, F50        the first 25 / 50 reference labels
  F25k, F50k      the first 25 + k / 50 + k reference labels (capped at 100): same cost as MF25 / MF50
  MF25, MF50      4000 steps on the 100 level-8 labels, then 4000 steps on the first 25 / 50 reference labels
  L8              the 100 level-8 labels only
  Fk              the first k reference labels only (same cost as L8)
Evaluation on the 25 test samples with the paper's measures (no_qoi.predictions: rel_L2, rel_H1, stress_L2, ...);
the class mean of each measure, averaged over the two seeds.

    python -m omar_pfem.verification_agent.round_mf run [--workers 4] [--classes B_nh_cook ...] [--steps 8000]
    python -m omar_pfem.verification_agent.round_mf score   -> mf_score.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "mf_runs")
CLASSES = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar", "G_nh_stepped_plate",
           "H_nh_beam_hole")
CONFIGS = ("F25", "F25k", "MF25", "F50", "F50k", "MF50", "L8", "Fk")
SEEDS = (0, 1)
STEPS = 8000


def k_of(cls):
    import glob
    T = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "ncqc_runs", "_timing", f"{cls}__*.json"))]
    if len(T) < 10:
        raise SystemExit(f"STOP: only {len(T)} re-timed samples of {cls} in ncqc_runs/_timing (round NC first)")
    r = np.median([t["fem8_seconds"] for t in T]) / np.median([t["reference_seconds"] for t in T])
    return max(1, int(round(n_labels(cls, "train_L8") * r))), float(r), len(T)


def n_labels(cls, split):
    """Number of stored labels of a split (27 Dec, before freezing: class E has 98 training samples, not 100)."""
    return int(np.load(os.path.join(HERE, "no_runs", cls, f"{split}.npz"))["params"].shape[0])


def plan(cls, cfg):
    """[(split, number of labels, steps), ...] for one configuration."""
    k = k_of(cls)[0]
    half = STEPS // 2
    nr, n8 = n_labels(cls, "train"), n_labels(cls, "train_L8")     # 100 and 100 (class E: 98 and 98)
    return {"F25": [("train", 25, STEPS)], "F50": [("train", 50, STEPS)],
            "F25k": [("train", min(nr, 25 + k), STEPS)], "F50k": [("train", min(nr, 50 + k), STEPS)],
            "MF25": [("train_L8", n8, half), ("train", 25, STEPS - half)],
            "MF50": [("train_L8", n8, half), ("train", 50, STEPS - half)],
            "L8": [("train_L8", n8, STEPS)], "Fk": [("train", min(nr, k), STEPS)]}[cfg]


def train_one(cls, cfg, seed):
    path = os.path.join(OUT, cls, f"{cfg}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    import torch
    from omar_pfem.verification_agent import no_models as NM
    from omar_pfem.verification_agent import no_platform_models as PM
    from omar_pfem.verification_agent import no_qoi as Q
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    full = PM.prepare(cls, "train")
    scale, ctx = full["scale"], full["ctx"]           # one output scale for every configuration: the reference set's
    te = PM.prepare(cls, "test", scale)
    model = NM.build("deeponet")

    def inputs(S, i):
        x = torch.tensor((S["nodes"][i] - ctx.x0) / ctx.scale_x, dtype=torch.float32)[None]
        f = torch.tensor(np.broadcast_to(S["Pn"][i], (len(S["nodes"][i]), len(S["Pn"][i]))).copy(),
                         dtype=torch.float32)[None]
        return x, f
    t0 = time.perf_counter()
    stages = []
    for split, n, steps in plan(cls, cfg):
        S = full if split == "train" else PM.prepare(cls, split, scale)
        if n > len(S["u"]) or n > len(S["params"]):
            raise SystemExit(f"STOP: {cls} {split}: {n} labels planned, {len(S['u'])} stored")
        if not np.allclose(S["params"][:n], full["params"][:n]):
            raise SystemExit(f"STOP: {cls} {split}: parameters differ from the reference training set")
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        order = np.concatenate([rng.permutation(n) for _ in range(steps // n + 1)])[:steps]
        last = []
        for i in order:
            x, f = inputs(S, i)
            y = torch.tensor(S["u"][i] / scale, dtype=torch.float32)[None]
            loss = ((model(x, f) - y) ** 2).sum().sqrt() / (y ** 2).sum().sqrt()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            last.append(float(loss))
        stages.append({"split": split, "n": n, "steps": steps, "final_loss_mean_last100": float(np.mean(last[-100:]))})
    train_s = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        pr = {f"pred_{i}": (model(*inputs(te, i))[0].numpy() * scale).astype(np.float64) for i in range(len(te["u"]))}
    os.makedirs(os.path.join(OUT, cls), exist_ok=True)
    npz = os.path.join(OUT, cls, f"{cfg}_seed{seed}_pred.npz")
    np.savez_compressed(npz, **pr)
    import warnings
    warnings.filterwarnings("ignore")
    rows = Q.predictions(cls, npz, log=lambda *a: None)
    r = {"class": cls, "config": cfg, "seed": seed, "stages": stages, "train_seconds": train_s,
         "k": k_of(cls)[0], "qoi_rows": rows, "qoi_summary": Q.summary(rows), "host": os.uname().nodename}
    json.dump(r, open(path + ".tmp", "w"), indent=0, default=float)
    os.replace(path + ".tmp", path)
    return r


def run(workers=4, classes=CLASSES, log=print):
    jobs = [(c, cfg, s) for c in classes for s in SEEDS for cfg in CONFIGS]
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(train_one, *j): j for j in jobs}
        for n, fu in enumerate(as_completed(fut), 1):
            r = fu.result()
            log(f"{n}/{len(jobs)} ({time.time() - t:.0f} s): {r['class']} {r['config']} seed {r['seed']}: "
                f"L2 {r['qoi_summary']['rel_L2']['mean']:.3e} ({r['train_seconds']:.0f} s)")


def table():
    out = {}
    for c in CLASSES:
        for cfg in CONFIGS:
            R = [json.load(open(os.path.join(OUT, c, f"{cfg}_seed{s}.json"))) for s in SEEDS]
            out[(c, cfg)] = {m: float(np.mean([r["qoi_summary"][m]["mean"] for r in R]))
                             for m in ("rel_L2", "rel_H1", "stress_L2", "energy", "local_vm")}
    return out


def score(log=print):
    missing = [(c, cfg, s) for c in CLASSES for cfg in CONFIGS for s in SEEDS
               if not os.path.exists(os.path.join(OUT, c, f"{cfg}_seed{s}.json"))]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} of {len(CLASSES) * len(CONFIGS) * len(SEEDS)} runs missing")
    T = table()
    win = lambda a, b, m: sum(T[(c, a)][m] < T[(c, b)][m] for c in CLASSES)
    summ = {"k": {c: k_of(c)[0] for c in CLASSES}, "k_ratio": {c: k_of(c)[1] for c in CLASSES},
            "MF25_vs_F25k_L2": win("MF25", "F25k", "rel_L2"), "MF50_vs_F50k_L2": win("MF50", "F50k", "rel_L2"),
            "L8_vs_Fk_L2": win("L8", "Fk", "rel_L2"), "MF25_vs_F25k_stress": win("MF25", "F25k", "stress_L2"),
            "MF25_vs_F25_L2": win("MF25", "F25", "rel_L2"),
            "table": {f"{c}|{cfg}": v for (c, cfg), v in T.items()}}
    pre = json.load(open(os.path.join(HERE, "mf_preregistration.json")))
    H = pre["hypotheses"]
    v = {"MF1": summ["MF25_vs_F25k_L2"] >= 4, "MF2": summ["MF50_vs_F50k_L2"] >= 4, "MF3": summ["L8_vs_Fk_L2"] >= 5,
         "MF4": summ["MF25_vs_F25k_stress"] >= 4, "MF5": summ["MF25_vs_F25_L2"] == 6}
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "mf_score.json"), "w"), indent=1)
    log("MF: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items()))
    return out


def main(argv=None):
    global STEPS
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--classes", nargs="+", default=list(CLASSES))
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args(argv)
    STEPS = a.steps
    run(a.workers, a.classes) if a.cmd == "run" else score()


if __name__ == "__main__":
    main(sys.argv[1:])
