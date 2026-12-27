"""Round AL (26 Dec 2026): certificate-driven active learning (pre-registration al_preregistration.json).

Professor Rabczuk's direction B (active learning). Which training samples should be labelled (each label is a reference
solve, 5-35 s here) when the operator's own error can be estimated without the reference (round CE: one Newton step,
about 1 s)? Retrospective study on the stored labels: the pool is the 100 training samples of a class (labels hidden
until acquired), the test set its 25 test samples.
Start: 10 samples drawn at random (seed); then 4 acquisitions of 10 samples, up to 50 labels. After each acquisition the
CPU DeepONet of round CE is trained from scratch (STEPS optimiser steps, node-wise relative-L2 loss, Adam 1e-3, cosine).
Strategies for the next 10 samples among the unlabelled pool:
  random       uniform at random;
  certificate  largest CE certificate eta of the current model's prediction (supports imposed; an unrepairable
               prediction counts as eta = inf);
  ensemble     largest disagreement of two models trained with different seeds (relative L2 of their difference on
               the sample's mesh); the reported model is the first of the two.
Test error: mean test rel_L2 (no_data.rel_l2) after each acquisition; seeds 0 and 1 (start set and training).

    python -m omar_pfem.verification_agent.round_al run [--workers 4] [--classes ...]   -> al_runs/
    python -m omar_pfem.verification_agent.round_al score                                -> al_score.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "al_runs")
CLASSES = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar", "G_nh_stepped_plate",
           "H_nh_beam_hole")
STRATEGIES = ("random", "certificate", "ensemble")
SEEDS = (0, 1)
START, BATCH, ROUNDS = 10, 10, 4
STEPS = 4000


def _train(tr, idx, seed, ctx):
    import torch
    from omar_pfem.verification_agent import no_models as NM
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = NM.build("deeponet")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    order = np.concatenate([rng.permutation(idx) for _ in range(STEPS // len(idx) + 1)])[:STEPS]
    for i in order:
        x, f = _inputs(tr, i, ctx)
        y = torch.tensor(tr["u"][i] / tr["scale"], dtype=torch.float32)[None]
        loss = ((model(x, f) - y) ** 2).sum().sqrt() / (y ** 2).sum().sqrt()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def _inputs(S, i, ctx):
    import torch
    x = torch.tensor((S["nodes"][i] - ctx.x0) / ctx.scale_x, dtype=torch.float32)[None]
    f = torch.tensor(np.broadcast_to(S["Pn"][i], (len(S["nodes"][i]), len(S["Pn"][i]))).copy(),
                     dtype=torch.float32)[None]
    return x, f


def _predict(model, S, i, ctx):
    import torch
    with torch.no_grad():
        return model(*_inputs(S, i, ctx))[0].numpy().astype(np.float64) * S["scale"]


def _eta(cls, Z, S, i, pred):
    from omar_pfem.verification_agent import round_ce as CE
    prob, lev = CE.stored_level(cls, i, Z)
    u = pred.copy()
    u[lev["fixed"]] = 0.0
    c, _ = CE.certify(prob, lev, u, S["nodes"][i], S["elements"][i])
    return c["eta"], c["certificate_seconds"]


def one(cls, strategy, seed):
    path = os.path.join(OUT, cls, f"{strategy}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import no_platform_models as PM
    from omar_pfem.verification_agent import round_ce as CE
    torch.set_num_threads(1)
    tr = PM.prepare(cls, "train")
    te = PM.prepare(cls, "test", tr["scale"])
    ctx = tr["ctx"]
    Ztr = np.load(os.path.join(HERE, "no_runs", cls, "train.npz"))
    # the certificate rebuilds each training sample's level from the stored mesh: check all 100 before starting
    if strategy == "certificate":
        for i in range(len(tr["u"])):
            CE.stored_level(cls, i, Ztr)
    rng = np.random.default_rng(1000 + seed)
    lab = list(rng.choice(len(tr["u"]), START, replace=False))
    hist = []
    t0 = time.perf_counter()
    for rnd in range(ROUNDS + 1):
        model = _train(tr, np.array(lab), seed, ctx)
        err = [D.rel_l2(te["nodes"][i], te["elements"][i], _predict(model, te, i, ctx), te["u"][i])
               for i in range(len(te["u"]))]
        h = {"n_labels": len(lab), "test_rel_L2_mean": float(np.mean(err)), "test_rel_L2_median": float(np.median(err)),
             "labelled": [int(i) for i in lab]}
        if rnd == ROUNDS:
            hist.append(h)
            break
        pool = [i for i in range(len(tr["u"])) if i not in lab]
        if strategy == "random":
            new = list(rng.choice(pool, BATCH, replace=False))
        elif strategy == "certificate":
            sc, cs = [], 0.0
            for i in pool:
                e, s = _eta(cls, Ztr, tr, i, _predict(model, tr, i, ctx))
                sc.append(e if np.isfinite(e) else np.inf)
                cs += s
            h["certificate_seconds"] = cs
            h["eta_median_pool"] = float(np.median([s for s in sc if np.isfinite(s)]))
            new = [pool[j] for j in np.argsort(sc)[::-1][:BATCH]]
        else:
            m2 = _train(tr, np.array(lab), seed + 100, ctx)
            sc = []
            for i in pool:
                a, b = _predict(model, tr, i, ctx), _predict(m2, tr, i, ctx)
                sc.append(D.rel_l2(tr["nodes"][i], tr["elements"][i], a - b, 0.5 * (a + b)))
            new = [pool[j] for j in np.argsort(sc)[::-1][:BATCH]]
        hist.append(h)
        lab += [int(i) for i in new]
    r = {"class": cls, "strategy": strategy, "seed": seed, "steps": STEPS, "history": hist,
         "seconds": time.perf_counter() - t0, "host": os.uname().nodename}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path + ".tmp", "w"), indent=0, default=float)
    os.replace(path + ".tmp", path)
    return r


def run(workers=4, classes=CLASSES, log=print):
    jobs = [(c, s, sd) for c in classes for sd in SEEDS for s in STRATEGIES]
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(one, *j): j for j in jobs}
        for n, fu in enumerate(as_completed(fut), 1):
            r = fu.result()
            log(f"{n}/{len(jobs)} ({time.time() - t:.0f} s): {r['class']} {r['strategy']} seed {r['seed']}: "
                + " ".join(f"{h['test_rel_L2_mean']:.2e}" for h in r["history"]))


def score(log=print):
    missing = [(c, s, sd) for c in CLASSES for s in STRATEGIES for sd in SEEDS
               if not os.path.exists(os.path.join(OUT, c, f"{s}_seed{sd}.json"))]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} runs missing")
    curve = {}
    for c in CLASSES:
        for s in STRATEGIES:
            H = [json.load(open(os.path.join(OUT, c, f"{s}_seed{sd}.json")))["history"] for sd in SEEDS]
            curve[(c, s)] = np.mean([[h["test_rel_L2_mean"] for h in hh] for hh in H], 0)   # sizes 10..50
    at50 = lambda c, s: curve[(c, s)][-1]
    auc = lambda c, s: float(np.mean(np.log10(curve[(c, s)][1:])))
    summ = {"cert_vs_random_at50": int(sum(at50(c, "certificate") < at50(c, "random") for c in CLASSES)),
            "cert_vs_random_auc": int(sum(auc(c, "certificate") < auc(c, "random") for c in CLASSES)),
            "cert_vs_ensemble_at50": int(sum(at50(c, "certificate") < at50(c, "ensemble") for c in CLASSES)),
            "cert30_le_random50": int(sum(curve[(c, "certificate")][2] <= at50(c, "random") for c in CLASSES)),
            "curves": {f"{c}|{s}": [float(x) for x in v] for (c, s), v in curve.items()}}
    pre = json.load(open(os.path.join(HERE, "al_preregistration.json")))
    H = pre["hypotheses"]
    v = {"AL1": summ["cert_vs_random_at50"] >= 4, "AL2": summ["cert_vs_random_auc"] >= 4,
         "AL3": summ["cert_vs_ensemble_at50"] >= 4, "AL4": summ["cert30_le_random50"] >= 3}
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "al_score.json"), "w"), indent=1)
    log("AL: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items()))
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
