"""Round VB: round V4's resolution study at ten times the training data and with three seeds (Omar, 23 Dec 2026:
"can we make it bigger"). Pre-registered in vb_preregistration.json before any data of this round existed. Only
existing tools are used: round V4's families, test/validation/OOD sets, training, exact-field evaluation and
early-stopping audit (round_v4.run's procedure), round MS's manufactured solutions and solver.

  Data:   for each of the six V4 families, 1,000 NEW training samples (Latin hypercube, seed 10) solved
          INDEPENDENTLY at both V4 training levels t1 = reference / 2 and t2 = reference (the same parameters);
          files no_runs/<family>/vb_train1000_t1.npz and vb_train1000_t2.npz. Test (six levels), validation and
          OOD sets: round V4's stored sets, unchanged, so that every result is comparable with V4.
  Models: deeponet and transolver_film (round-Z configurations), losses l2 and l2h1, training levels t1 and t2,
          400 epochs, validation H1 every 10 epochs with snapshots; seeds 0, 1, 2 with 1,000 samples, and seeds 1, 2
          with V4's 100 samples (V4 itself is seed 0), so that 100 vs 1,000 samples is compared per seed.
  Tasks:  36 = 6 families x 2 architectures x 3 seeds; each task trains 4 models with 1,000 samples (2 losses x 2
          levels) and, for seeds 1 and 2, the same 4 with 100 samples. Resumable (finished models are skipped).

    python -m omar_pfem.verification_agent.round_vb data <family>|all [--workers 8]
    python -m omar_pfem.verification_agent.round_vb gpu <task 1-36> [--device cuda]
    python -m omar_pfem.verification_agent.round_vb precheck       # round V4 sets present? (read-only)
    python -m omar_pfem.verification_agent.round_vb check          # what exists, per family (read-only)
    python -m omar_pfem.verification_agent.round_vb score
"""
import argparse
import json
import math
import os
import time

import numpy as np

from omar_pfem.verification_agent import round_v4 as V4

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "vb_runs")
PREREG = os.path.join(HERE, "vb_preregistration.json")
FAMILIES = V4.R_CLASSES
SMOOTH = tuple(c for c in FAMILIES if c.endswith("smooth"))
ARCHS = V4.ARCHS
LOSSES = V4.LOSSES
LEVELS = ("t1", "t2")
SEEDS = (0, 1, 2)
N_BIG, N_SMALL = 1000, 100
SEED_DATA = 10
EPOCHS = V4.EPOCHS
SNAP = V4.SNAP
TASKS = len(FAMILIES) * len(ARCHS) * len(SEEDS)


def _p(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def task_of(task):
    """Task 1..36 -> (family, architecture, seed); family-major, then architecture, then seed."""
    if not 1 <= task <= TASKS:
        raise ValueError(f"task {task} outside 1..{TASKS}")
    i = task - 1
    return FAMILIES[i // (len(ARCHS) * len(SEEDS))], ARCHS[(i // len(SEEDS)) % len(ARCHS)], SEEDS[i % len(SEEDS)]


def train_split(n, lev):
    return f"vb_train1000_{lev}" if n == N_BIG else f"v4_train_{lev}"


# ================================================================== data ============================
def data(cls, workers=8, log=print, n=N_BIG):
    """The two 1,000-sample training sets of one family (same parameters, independent solves at t1 and t2).
    Resumable per split; failed parameters are excluded and listed in vb_runs/<family>/data_manifest.json."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from omar_pfem.verification_agent import round_ms as MS
    ref = MS.reference(MS.info(cls)["base"])
    L = V4.levels(cls)
    d = os.path.join(HERE, "no_runs", cls)
    for need in needed_sets(cls):
        if not os.path.exists(os.path.join(d, f"{need}.npz")):
            raise RuntimeError(f"{cls}: round V4 set {need}.npz is missing (VB evaluates on the V4 sets)")
    mf = _p(cls, "data_manifest.json")
    man = json.load(open(mf)) if os.path.exists(mf) else {"class": cls, "reference": ref, "levels": L, "splits": {}}
    Ps = V4._sample(cls, n, SEED_DATA)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for lev in LEVELS:
            name = f"vb_train1000_{lev}"
            f = os.path.join(d, f"{name}.npz")
            if name in man["splits"] and os.path.exists(f):
                continue
            t0 = time.time()
            kept, rs, failed = [], [], []
            for j, (r, e) in enumerate(ex.map(MS._one, [(cls, p, L[lev], ref["mesh"], ref) for p in Ps], chunksize=4)):
                if r is None:
                    failed.append({"index": j, "error": e})
                    log(f"{cls} {name} {j} EXCLUDED: {e}")
                    continue
                kept.append(j)
                rs.append(r)
            V4._save(f, Ps[kept], rs, L[lev], ref["mesh"])
            man["splits"][name] = {"n": len(kept), "n_requested": n, "seed": SEED_DATA, "level": L[lev],
                                   "excluded": failed, "wall_seconds": time.time() - t0,
                                   "cpu_seconds_total": float(sum(r[3] for r in rs)),
                                   "fem_vs_exact_L2_mean": float(np.mean([r[6]["rel_L2"] for r in rs])) if rs else None}
            json.dump(man, open(mf, "w"), indent=1, default=float)
            log(f"{cls} {name}: {len(kept)}/{n} at level {L[lev]}")
    return man


# ================================================================== models ==========================
def run(cls, arch, loss, lev, n, seed, device="cuda", log=print, epochs=None):
    """One model; the same procedure as round_v4.run (exact-field errors at the six V4 test levels and on the two
    OOD sets, early-stopping curve on the V4 test set at the training level), with the training set, the number of
    samples and the seed as arguments."""
    from omar_pfem.verification_agent import no_zoo as Z
    from omar_pfem.verification_agent import round_ng as NG
    path = _p(cls, f"{arch}_{loss}_{lev}_n{n}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    L = V4.levels(cls)
    tlev = L[lev]
    tests = [f"v4_test_L{x}" for x in L["test"]]
    tr = train_split(n, lev)
    D = Z.ClassData(cls, train_split=tr, extra_tests=False, test_split=f"v4_test_L{tlev}",
                    extra_splits=tuple([f"v4_val_{lev}"] + tests + list(V4.OOD)))
    if n == N_BIG:                                      # at most 10% of the requested parameters may be excluded
        req = json.load(open(os.path.join(OUT, cls, "data_manifest.json")))["splits"][tr]["n_requested"]
        if len(D.samples["train"]) < 0.9 * req:
            raise RuntimeError(f"{cls} {tr}: only {len(D.samples['train'])} of {req} training samples")
    d = os.path.join(HERE, "no_runs", cls)
    r = Z.train_eval(D, arch, NG.CFG[arch], np.arange(len(D.samples["train"])), "test", range(len(D.samples["test"])),
                     epochs or EPOCHS, seed, device, loss=loss, log=log, snap_every=SNAP, val_split=f"v4_val_{lev}",
                     keep_model=True)
    meta = {"class": cls, "arch": arch, "loss": loss, "train": lev, "train_split": tr, "train_level": tlev,
            "seed": seed, "n_train": len(D.samples["train"]), "epochs": epochs or EPOCHS, "cfg": NG.CFG[arch],
            "host": os.uname()[1]}
    if r.get("diverged"):
        json.dump(r | meta, open(path, "w"), indent=0, default=float)
        log(f"VB {cls} {arch} {loss} {lev} n{n} seed{seed}: DIVERGED")
        return r
    model, snaps = r.pop("_model"), r.pop("_snapshots")
    r.pop("other_meshes", None)
    ex = {}
    for sp in tests + list(V4.OOD):
        z = np.load(os.path.join(d, f"{sp}.npz"))
        rows = V4._exact_errors(cls, D.samples[sp], V4._predict(model, D.samples[sp], arch, D.scale, device), z["aux"])
        ex[sp] = {"level": int(z["level"]),
                  **{k: V4._mean(rows, k) for k in ("rel_L2", "rel_H1", "stress_L2", "vs_ref_rel_L2", "vs_ref_rel_H1")},
                  "max_rel_L2": float(np.max([x["rel_L2"] for x in rows])), "nonfinite": V4._mean(rows, "nonfinite"),
                  "n": len(rows)}
    aux_t = np.load(os.path.join(d, f"v4_test_L{tlev}.npz"))["aux"]
    curve = []
    for (ep, sd), (_, vl2, vh1) in zip(snaps, r["val_curve"]):
        model.load_state_dict(sd)
        rows = V4._exact_errors(cls, D.samples["test"], V4._predict(model, D.samples["test"], arch, D.scale, device),
                                aux_t)
        curve.append({"epoch": ep, "val_L2": vl2, "val_H1": vh1, "test_L2": V4._mean(rows, "rel_L2"),
                      "test_H1": V4._mean(rows, "rel_H1")})
    r |= meta | {"exact": ex, "es_curve": curve}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"VB {cls} {arch} {loss} {lev} n{n} seed{seed} ({r['train_seconds']:.0f} s): "
        + " ".join(f"L{v['level']}:{v['rel_L2']:.2e}" for v in ex.values()))
    return r


def gpu(task, device="cuda", log=print, epochs=None):
    import traceback
    import torch
    cls, arch, seed = task_of(task)
    log(f"VB task {task}: {cls} {arch} seed {seed} on {os.uname()[1]}, "
        f"{torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}")
    jobs = [(cls, arch, lo, lev, N_BIG, seed) for lev in LEVELS for lo in LOSSES]
    if seed != 0:                                       # seed 0 with 100 samples is round V4 itself
        jobs += [(cls, arch, lo, lev, N_SMALL, seed) for lev in LEVELS for lo in LOSSES]
    for j in jobs:
        try:
            run(*j, device=device, log=log, epochs=epochs)
        except Exception:                               # noqa: BLE001
            log(f"FAILED run {' '.join(map(str, j))}")
            traceback.print_exc()


def needed_sets(cls):
    """The round V4 sets this round reads for one family (100-sample training sets for seeds 1, 2; validation,
    six test levels, OOD)."""
    L = V4.levels(cls)
    return ([f"v4_train_{lv}" for lv in LEVELS] + [f"v4_val_{lv}" for lv in LEVELS]
            + [f"v4_test_L{x}" for x in L["test"]] + list(V4.OOD))


def precheck(log=print):
    """Read-only: are all round V4 sets this round needs present on this machine?"""
    missing = []
    for cls in FAMILIES:
        for sp in needed_sets(cls):
            f = os.path.join(HERE, "no_runs", cls, f"{sp}.npz")
            if not os.path.exists(f):
                missing.append(f"{cls}/{sp}.npz")
    n = sum(len(needed_sets(c)) for c in FAMILIES)
    log(f"needed {n} round V4 sets for {len(FAMILIES)} families: " + ("ALL PRESENT" if not missing else
                                                                      f"MISSING {len(missing)}: {missing[:12]}"))
    return not missing


def check(log=print):
    """Read-only overview: data sets and finished models per family."""
    for cls in FAMILIES:
        d = os.path.join(HERE, "no_runs", cls)
        sets = {s: os.path.exists(os.path.join(d, f"{s}.npz")) for s in ("vb_train1000_t1", "vb_train1000_t2",
                                                                          "v4_train_t1", "v4_train_t2")}
        done = len([f for f in os.listdir(os.path.join(OUT, cls))]) if os.path.isdir(os.path.join(OUT, cls)) else 0
        log(cls, sets, "files in vb_runs:", done)


# ================================================================== score ===========================
def _small(cls, arch, loss, lev, seed):
    """The 100-sample model of a seed: round V4's run for seed 0, this round's for seeds 1 and 2."""
    if seed == 0:
        f = os.path.join(V4.OUT, cls, f"{arch}_{loss}_{lev}.json")
    else:
        f = os.path.join(OUT, cls, f"{arch}_{loss}_{lev}_n{N_SMALL}_seed{seed}.json")
    if os.path.exists(f):
        r = json.load(open(f))
        return None if r.get("diverged") else r
    return None


def _big(cls, arch, loss, lev, seed):
    f = os.path.join(OUT, cls, f"{arch}_{loss}_{lev}_n{N_BIG}_seed{seed}.json")
    if os.path.exists(f):
        r = json.load(open(f))
        return None if r.get("diverged") else r
    return None


def _err(r, f=1.0, q="rel_L2"):
    return r["exact"][f"v4_test_L{int(r['train_level'] * f)}"][q]


def score():
    pre = json.load(open(PREREG))
    keys = [(c, a, lo, lv, s) for c in FAMILIES for a in ARCHS for lo in LOSSES for lv in LEVELS for s in SEEDS]
    big = {k: _big(*k) for k in keys}
    small = {k: _small(*k) for k in keys}
    nb = sum(r is not None for r in big.values())
    out = {"preregistration_frozen": pre["frozen_utc"], "models_1000": nb,
           "models_100": sum(r is not None for r in small.values()), "hypotheses": {}}
    need = pre["min_models_1000"]

    def put(name, flags, num, den):
        k, n = sum(flags), len(flags)
        res = (k * den >= num * n) if (nb >= need and n > 0) else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}",
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}

    pairs = [(k, small[k], big[k]) for k in keys if small[k] and big[k]]
    put("VB1_data_smooth", [_err(b) <= 0.5 * _err(s) for k, s, b in pairs if k[0] in SMOOTH], 2, 3)
    put("VB2_data_steep", [_err(b) <= 0.5 * _err(s) for k, s, b in pairs if k[0] not in SMOOTH], 2, 3)
    spread = []
    for c in FAMILIES:
        for a in ARCHS:
            for lo in LOSSES:
                for lv in LEVELS:
                    e = [_err(big[(c, a, lo, lv, s)]) for s in SEEDS if big[(c, a, lo, lv, s)]]
                    if len(e) == len(SEEDS):
                        spread.append(max(e) <= 1.25 * min(e))
    put("VB3_seed_spread", spread, 2, 3)
    film = [_err(big[(c, "transolver_film", "l2h1", lv, s)]) < _err(big[(c, "deeponet", "l2h1", lv, s)])
            for c in FAMILIES for lv in LEVELS for s in SEEDS
            if big[(c, "transolver_film", "l2h1", lv, s)] and big[(c, "deeponet", "l2h1", lv, s)]]
    put("VB4_film_better", film, 2, 3)
    sob = [_err(big[(c, a, "l2h1", lv, s)], q="rel_H1") < _err(big[(c, a, "l2", lv, s)], q="rel_H1")
           for c in FAMILIES for a in ARCHS for lv in LEVELS for s in SEEDS
           if big[(c, a, "l2h1", lv, s)] and big[(c, a, "l2", lv, s)]]
    put("VB5_sobolev_H1", sob, 2, 3)
    rb = [r for r in big.values() if r]
    put("VB6_coarser", [_err(r, 0.25) >= 2 * _err(r) for r in rb], 2, 3)
    put("VB7_ood_strain", [r["exact"]["ood_strain"]["rel_L2"] >= 2 * _err(r) for r in rb if r["train"] == "t2"], 2, 3)
    es = [(V4.es_stop(r["es_curve"], 50), r) for r in rb if r.get("es_curve")]
    put("VB8_es_accuracy", [s["test_H1"] <= 1.05 * r["es_curve"][-1]["test_H1"] for s, r in es], 2, 3)
    H = pre["hypotheses_and_predictions"]
    for h, v in out["hypotheses"].items():
        p = H[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    # descriptive (not scored): median error ratio 1,000 / 100 samples per family type and architecture
    out["median_ratio_1000_over_100"] = {
        f"{t}_{a}": (float(np.median([_err(b) / _err(s) for k, s, b in pairs if k[1] == a and (k[0] in SMOOTH) == (t == "smooth")]))
                     if any(k[1] == a and (k[0] in SMOOTH) == (t == "smooth") for k, _, _ in pairs) else None)
        for t in ("smooth", "steep") for a in ARCHS}
    out["train_hours_1000"] = float(sum(r["train_seconds"] for r in rb) / 3600)
    json.dump(out, open(os.path.join(HERE, "vb_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, v["count"], v["threshold"], "->", v["verdict"], "(predicted", v["prediction"], ")")
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None, help="local smoke tests only")
    ap.add_argument("--n", type=int, default=N_BIG, help="local smoke tests only")
    a = ap.parse_args()
    if a.cmd == "data":
        for c in (FAMILIES if a.arg == "all" else [a.arg]):
            try:
                data(c, a.workers, n=a.n)
            except Exception as ex:                            # noqa: BLE001
                print(f"FAILED data {c}: {type(ex).__name__}: {str(ex)[:300]}")
    elif a.cmd == "gpu":
        gpu(int(a.arg), a.device, epochs=a.epochs)
    elif a.cmd == "check":
        check()
    elif a.cmd == "precheck":
        precheck()
    elif a.cmd == "score":
        score()
