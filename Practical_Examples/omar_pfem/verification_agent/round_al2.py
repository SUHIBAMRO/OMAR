"""Round AL2 (27 Dec 2026): certificate-driven active learning at equal total cost (al2_preregistration.json).

Follow-up of round AL. There the certificate chose better samples than random choice in 6 of 6 classes, but scoring
the whole pool (300 Newton steps per run) cost as much as 9 to 64 labels (post hoc), and the random curves stopped at
50 labels, so the question "does it pay at equal total cost?" stayed open. AL2 answers it with:
  random90  random acquisition extended to 90 labels (8 acquisitions of 10), seeds 0-3; for seeds 0 and 1 the first
            five points must reproduce round AL's random runs (same random draws, same training);
  certificate  round AL's full-pool certificate acquisition up to 50 labels; seeds 0 and 1 are round AL's stored runs
            (al_runs), seeds 2 and 3 are run here with the same logic;
  certsub   the certificate scores only K_SUB = 20 candidates drawn at random from the pool at each acquisition and
            takes the 10 largest (80 Newton steps per run instead of 300), seeds 0-3.
Everything else as round AL: CPU DeepONet of round CE, STEPS = 4000 per training, start with 10 random labels,
test error = mean test rel_L2 over the 25 test samples, curves averaged over the seeds.

Costs (primary basis): after the runs, `calibrate` times, in ONE process on an otherwise idle machine, for each class
the same 8 training samples twice: the reference solve on the stored level (label; platform step fallback, as round
NC/QC) and the certificate of the prediction of the seed-0 model trained on the 10 start labels (candidate). Neither
includes building the level from the stored mesh, which both need. t_label and t_cand are the medians over the 8
samples. A certificate run with 50 labels that scored N candidates costs as much as n_eq = 50 + N t_cand / t_label
random labels; the random error at n_eq is interpolated log-log on the random curve (10, 20, ..., 90 labels); beyond
90 the value at 90 is used and flagged (this favours the certificate). Secondary basis (reported, not scored): the
selection time measured inside the runs (4 processes sharing 4 cores, so inflated by contention) with the label time
of round NC/QC (ncqc_runs/_timing). The time of the intermediate trainings (which random choice does not need) is
recorded and reported, not scored.

    python -m omar_pfem.verification_agent.round_al2 precheck
    python -m omar_pfem.verification_agent.round_al2 run [--workers 4] [--classes ...] [--steps N]  -> al2_runs/
    python -m omar_pfem.verification_agent.round_al2 calibrate                                     -> al2_calibration.json
    python -m omar_pfem.verification_agent.round_al2 score                                         -> al2_score.json
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from omar_pfem.verification_agent import round_al as AL

HERE = AL.HERE
OUT = os.path.join(HERE, "al2_runs")
CLASSES = AL.CLASSES
SEEDS = (0, 1, 2, 3)
START, BATCH = AL.START, AL.BATCH
ROUNDS = {"random90": 8, "certificate": 4, "certsub": 4}
K_SUB = 20
STEPS = AL.STEPS
MIN_TIMING = 20          # local reference timings needed per class
LABELS_R = [START + BATCH * k for k in range(ROUNDS["random90"] + 1)]   # 10..90
REPRO_TOL = 1e-6


def _path(cls, strategy, seed):
    if strategy == "certificate" and seed in AL.SEEDS:   # round AL's stored runs (same logic, same seeds)
        return os.path.join(AL.OUT, cls, f"certificate_seed{seed}.json")
    return os.path.join(OUT, cls, f"{strategy}_seed{seed}.json")


def jobs(classes=CLASSES):
    J = [(c, s, sd) for c in classes for sd in SEEDS for s in ("random90", "certsub")]
    J += [(c, "certificate", sd) for c in classes for sd in SEEDS if sd not in AL.SEEDS]
    # longest first (round AL's random run time of the class), so the slow classes do not finish last
    tr = {c: np.mean([json.load(open(f))["seconds"] for f in glob.glob(os.path.join(AL.OUT, c, "random_seed*.json"))]
                     or [0.0]) for c in classes}
    w = {"random90": 2.0, "certificate": 1.6, "certsub": 1.1}
    return sorted(J, key=lambda j: -tr[j[0]] * w[j[1]])


def one(cls, strategy, seed, steps=None):
    path = _path(cls, strategy, seed)
    if os.path.exists(path):
        return json.load(open(path))
    if strategy == "certificate" and seed in AL.SEEDS:
        raise SystemExit(f"STOP: round AL's stored run {path} is missing")
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import no_platform_models as PM
    from omar_pfem.verification_agent import round_ce as CE
    torch.set_num_threads(1)
    AL.STEPS = steps or STEPS
    tr = PM.prepare(cls, "train")
    te = PM.prepare(cls, "test", tr["scale"])
    ctx = tr["ctx"]
    Ztr = np.load(os.path.join(HERE, "no_runs", cls, "train.npz"))
    if strategy != "random90":   # the certificate rebuilds each training sample's level: check all 100 first
        for i in range(len(tr["u"])):
            CE.stored_level(cls, i, Ztr)
    rng = np.random.default_rng(1000 + seed)          # identical draws to round AL
    rsub = np.random.default_rng(2000 + seed)         # candidate subsample (certsub only)
    lab = list(rng.choice(len(tr["u"]), START, replace=False))
    hist = []
    # AMENDMENT 27 Dec 16:00 UTC (execution only, before any result): the container is reclaimed when idle, which
    # killed all 60 runs (none had finished). The state after every acquisition round (labels, history, both random
    # generators, elapsed seconds) is written to <run>.partial.json; a restart continues from it. Each training reseeds
    # itself (round_al._train), so a resumed run gives the same labels and errors as an uninterrupted one (tested).
    part = path + ".partial.json"
    t_prev = 0.0
    if os.path.exists(part):
        P = json.load(open(part))
        if P["steps"] != AL.STEPS or P["strategy"] != strategy or P["seed"] != seed or P["class"] != cls:
            raise SystemExit(f"STOP: {part} belongs to another run configuration")
        lab, hist, t_prev = [int(i) for i in P["lab"]], P["history"], float(P["seconds"])
        rng.bit_generator.state, rsub.bit_generator.state = P["rng"], P["rsub"]
    t0 = time.perf_counter() - t_prev
    for rnd in range(len(hist), ROUNDS[strategy] + 1):
        tt = time.perf_counter()
        model = AL._train(tr, np.array(lab), seed, ctx)
        tsec = time.perf_counter() - tt
        err = [D.rel_l2(te["nodes"][i], te["elements"][i], AL._predict(model, te, i, ctx), te["u"][i])
               for i in range(len(te["u"]))]
        h = {"n_labels": len(lab), "test_rel_L2_mean": float(np.mean(err)), "test_rel_L2_median": float(np.median(err)),
             "train_seconds": tsec, "labelled": [int(i) for i in lab]}
        if rnd == ROUNDS[strategy]:
            hist.append(h)
            break
        pool = [i for i in range(len(tr["u"])) if i not in lab]
        if strategy == "random90":
            new = list(rng.choice(pool, BATCH, replace=False))
        else:
            cand = pool if strategy == "certificate" else sorted(int(i) for i in rsub.choice(pool, K_SUB, replace=False))
            sc, cs = [], 0.0
            for i in cand:
                e, s = AL._eta(cls, Ztr, tr, i, AL._predict(model, tr, i, ctx))
                sc.append(e if np.isfinite(e) else np.inf)
                cs += s
            h["certificate_seconds"] = cs
            h["n_candidates"] = len(cand)
            h["eta_median_pool"] = float(np.median([s for s in sc if np.isfinite(s)]))
            new = [cand[j] for j in np.argsort(sc)[::-1][:BATCH]]
        hist.append(h)
        lab += [int(i) for i in new]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump({"class": cls, "strategy": strategy, "seed": seed, "steps": AL.STEPS, "lab": [int(i) for i in lab],
                   "history": hist, "rng": rng.bit_generator.state, "rsub": rsub.bit_generator.state,
                   "seconds": time.perf_counter() - t0}, open(part + ".tmp", "w"), default=float)
        os.replace(part + ".tmp", part)
    r = {"class": cls, "strategy": strategy, "seed": seed, "steps": AL.STEPS, "k_sub": K_SUB, "history": hist,
         "seconds": time.perf_counter() - t0, "host": os.uname().nodename}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path + ".tmp", "w"), indent=0, default=float)
    os.replace(path + ".tmp", path)
    if os.path.exists(part):
        os.remove(part)
    return r


def n_train(cls):
    """Training samples of the class (pool + labelled): 100, or fewer where reference solves failed (E: 98)."""
    return len(np.load(os.path.join(HERE, "no_runs", cls, "train.npz"))["seconds"])


def label_seconds(cls):
    fs = sorted(glob.glob(os.path.join(HERE, "ncqc_runs", "_timing", f"{cls}__*.json")))
    t = [json.load(open(f))["reference_seconds"] for f in fs]
    t = [x for x in t if x is not None and np.isfinite(x)]
    if len(t) < MIN_TIMING:
        raise SystemExit(f"STOP: only {len(t)} local reference timings for {cls} (need {MIN_TIMING})")
    return float(np.median(t)), len(t)


def precheck(classes=CLASSES, log=print):
    """Inputs exist and have the expected shape before any run (no training)."""
    bad = []
    for c in classes:
        for sd in AL.SEEDS:
            p = os.path.join(AL.OUT, c, f"certificate_seed{sd}.json")
            if not os.path.exists(p):
                bad.append(f"missing {p}")
                continue
            h = json.load(open(p))["history"]
            if [x["n_labels"] for x in h] != [10, 20, 30, 40, 50] or not all("certificate_seconds" in x for x in h[:4]):
                bad.append(f"unexpected history in {p}")
            p = os.path.join(AL.OUT, c, f"random_seed{sd}.json")
            if not os.path.exists(p):
                bad.append(f"missing {p}")
        n = n_train(c)
        if n < LABELS_R[-1] + 1:   # random90 needs at least 91 training samples
            bad.append(f"{c}: {n} training samples, need at least {LABELS_R[-1] + 1}")
        t, n = label_seconds(c)
        log(f"{c}: label {t:.1f} s (median of {n} local re-timed reference solves)")
    if bad:
        raise SystemExit("STOP: " + "; ".join(bad))
    log(f"precheck ok: {len(jobs(classes))} runs in all (resumable), outputs in {OUT}")


def run(workers=4, classes=CLASSES, steps=None, log=print):
    precheck(classes, log)
    J = [j for j in jobs(classes) if not os.path.exists(_path(*j))]
    log(f"{len(J)} runs left")
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(one, *j, steps): j for j in J}
        for n, fu in enumerate(as_completed(fut), 1):
            r = fu.result()
            log(f"{n}/{len(J)} ({time.time() - t:.0f} s): {r['class']} {r['strategy']} seed {r['seed']}: "
                + " ".join(f"{h['test_rel_L2_mean']:.2e}" for h in r["history"]))


CAL = os.path.join(HERE, "al2_calibration.json")
N_CAL = 8
MAX_LOAD = 1.5           # 1-minute load average allowed when calibration starts (otherwise the machine is busy)


def calibrate(classes=CLASSES, log=print):
    """Label and candidate timings in one process on an idle machine (resumable per class)."""
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import no_platform_models as PM
    from omar_pfem.verification_agent import round_ce as CE
    from omar_pfem.verification_agent import round_ncqc as NQ
    torch.set_num_threads(1)
    AL.STEPS = STEPS
    out = json.load(open(CAL)) if os.path.exists(CAL) else {}
    for c in classes:
        if c in out:
            continue
        load = os.getloadavg()[0]
        if load > MAX_LOAD:
            raise SystemExit(f"STOP: load average {load:.1f} > {MAX_LOAD}: the machine is busy, timings would be inflated")
        tr = PM.prepare(c, "train")
        ctx = tr["ctx"]
        Ztr = np.load(os.path.join(HERE, "no_runs", c, "train.npz"))
        lab = list(np.random.default_rng(1000).choice(len(tr["u"]), START, replace=False))   # seed-0 start labels
        model = AL._train(tr, np.array(lab), 0, ctx)
        idx = sorted(int(i) for i in np.random.default_rng(3000).choice(
            [i for i in range(len(tr["u"])) if i not in lab], N_CAL, replace=False))
        rows = []
        for i in idx:
            prob, lev = CE.stored_level(c, i, Ztr)
            u, ts, st = NQ._solve_level(prob, lev)
            if u is None:
                raise SystemExit(f"STOP: {c} training sample {i}: reference re-solve failed")
            diff = float(D.rel_l2(Ztr[f"nodes_{i}"], Ztr[f"elements_{i}"], u[lev["vmap"]], Ztr[f"u_{i}"]))
            e, tc = AL._eta(c, Ztr, tr, i, AL._predict(model, tr, i, ctx))
            rows.append({"i": i, "label_seconds": ts, "label_steps": st, "resolve_rel_diff": diff,
                         "candidate_seconds": tc, "eta": float(e) if np.isfinite(e) else None,
                         "label_seconds_stored": float(Ztr["seconds"][i])})
        out[c] = {"samples": rows, "label_seconds": float(np.median([r["label_seconds"] for r in rows])),
                  "candidate_seconds": float(np.median([r["candidate_seconds"] for r in rows])),
                  "max_resolve_rel_diff": max(r["resolve_rel_diff"] for r in rows), "load_at_start": load,
                  "host": os.uname().nodename}
        json.dump(out, open(CAL + ".tmp", "w"), indent=1)
        os.replace(CAL + ".tmp", CAL)
        log(f"{c}: label {out[c]['label_seconds']:.2f} s, candidate {out[c]['candidate_seconds']:.3f} s "
            f"(ratio {out[c]['label_seconds'] / out[c]['candidate_seconds']:.1f}; re-solve max rel diff "
            f"{out[c]['max_resolve_rel_diff']:.1e})")
    return out


def _interp(n, x, y):
    """log-log interpolation of y(x) at n; beyond the last point: the last value (flagged by the caller)."""
    n = min(max(n, x[0]), x[-1])
    return float(10 ** np.interp(np.log10(n), np.log10(x), np.log10(y)))


def _reach(target, x, y, start=50):
    """Smallest label count >= start at which the random curve reaches target (log-log), None if not by x[-1]."""
    k0 = x.index(start)
    if y[k0] <= target:
        return float(start)
    for k in range(k0, len(x) - 1):
        if y[k + 1] <= target:
            a, b = np.log10(y[k]), np.log10(y[k + 1])
            f = (np.log10(target) - a) / (b - a)
            return float(10 ** (np.log10(x[k]) + f * (np.log10(x[k + 1]) - np.log10(x[k]))))
    return None


def _breakeven(n_cand, gain, reach):
    """Label time / candidate time above which the selection pays at equal cost (labels saved x t_label > scoring)."""
    if reach is None:                 # random needs more than 90 labels: the threshold is below n_cand / 40
        return f"< {n_cand / (LABELS_R[-1] - 50):.3g}"
    if gain <= 0:                     # random is already as good at 50 labels: never pays
        return "never"
    return n_cand / gain


def score(log=print):
    missing = [j for j in jobs() if not os.path.exists(_path(*j))]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} runs missing")
    if not os.path.exists(CAL) or any(c not in json.load(open(CAL)) for c in CLASSES):
        raise SystemExit("STOP: calibration missing (python -m omar_pfem.verification_agent.round_al2 calibrate)")
    cal = json.load(open(CAL))
    pre = json.load(open(os.path.join(HERE, "al2_preregistration.json")))
    per, repro = {}, []
    for c in CLASSES:
        H = {s: [json.load(open(_path(c, s, sd)))["history"] for sd in SEEDS] for s in ("random90", "certificate", "certsub")}
        for k, sd in enumerate(SEEDS):   # paired design: same 10 start labels and first training in all strategies
            f0 = [H[s][k][0] for s in H]
            if len({tuple(x["labelled"]) for x in f0}) != 1 or \
                    max(abs(x["test_rel_L2_mean"] - f0[0]["test_rel_L2_mean"]) for x in f0) > REPRO_TOL * f0[0]["test_rel_L2_mean"]:
                raise SystemExit(f"STOP: {c} seed {sd}: the three strategies do not share the start labels and first model")
        for s, hh in H.items():
            want = LABELS_R if s == "random90" else LABELS_R[:5]
            for sd in SEEDS:
                st = json.load(open(_path(c, s, sd))).get("steps")
                if st != STEPS:
                    raise SystemExit(f"STOP: {c} {s} seed {sd} was trained with {st} steps, not {STEPS} (smoke output?)")
            for h in hh:
                if [x["n_labels"] for x in h] != want:
                    raise SystemExit(f"STOP: {c} {s}: label counts {[x['n_labels'] for x in h]} != {want}")
        for sd in AL.SEEDS:   # reproducibility of round AL's random runs (first five points)
            a = [x["test_rel_L2_mean"] for x in json.load(open(os.path.join(AL.OUT, c, f"random_seed{sd}.json")))["history"]]
            b = [x["test_rel_L2_mean"] for x in H["random90"][sd][:5]]
            repro.append(float(np.max(np.abs(np.array(a) - b) / np.array(a))))
        cur = {s: np.mean([[x["test_rel_L2_mean"] for x in h] for h in hh], 0) for s, hh in H.items()}
        S = {s: float(np.mean([sum(x.get("certificate_seconds", 0.0) for x in h) for h in H[s]])) for s in ("certificate", "certsub")}
        # candidates scored per run: the whole pool for the certificate (90 + 80 + 70 + 60), K_SUB per acquisition for certsub
        N = {"certificate": float(sum(n_train(c) - n for n in LABELS_R[:4])), "certsub": float(K_SUB * ROUNDS["certsub"])}
        for h in H["certsub"]:
            if [x.get("n_candidates") for x in h[:4]] != [K_SUB] * 4:
                raise SystemExit(f"STOP: {c} certsub: candidates per acquisition {[x.get('n_candidates') for x in h[:4]]}")
        tl_nq, nt = label_seconds(c)
        tl, tcand = cal[c]["label_seconds"], cal[c]["candidate_seconds"]
        R = list(cur["random90"])
        d = {"label_seconds": tl, "candidate_seconds": tcand, "label_seconds_ncqc": tl_nq, "n_timings_ncqc": nt,
             "random_curve": R, "certificate_curve": list(cur["certificate"]), "certsub_curve": list(cur["certsub"])}
        for s in ("certificate", "certsub"):
            n_eq = 50 + N[s] * tcand / tl
            n_eq_inrun = 50 + S[s] / tl_nq
            e50 = float(cur[s][-1])
            reach = _reach(e50, LABELS_R, R)
            gain = None if reach is None else reach - 50
            d[s] = {"selection_seconds": N[s] * tcand, "selection_seconds_in_run": S[s], "candidates_scored": N[s],
                    "n_eq": n_eq, "n_eq_capped": n_eq > LABELS_R[-1], "error_at_50": e50,
                    "random_at_50": float(R[4]), "random_at_n_eq": _interp(n_eq, LABELS_R, R),
                    "n_eq_in_run": n_eq_inrun, "random_at_n_eq_in_run": _interp(n_eq_inrun, LABELS_R, R),
                    "random_labels_to_match": reach, "label_gain": gain,
                    "breakeven_label_over_candidate_time": _breakeven(N[s], gain, reach),
                    "actual_label_over_candidate_time": tl / tcand,
                    "intermediate_training_seconds": float(np.mean([sum(x["train_seconds"] for x in h[:4])
                                                                    for h in H[s] if "train_seconds" in h[0]] or [np.nan]))}
        per[c] = d
    cnt = lambda f: int(sum(bool(f(per[c])) for c in CLASSES))
    summ = {"cert_lt_random_at50": cnt(lambda d: d["certificate"]["error_at_50"] < d["certificate"]["random_at_50"]),
            "certsub_lt_random_at50": cnt(lambda d: d["certsub"]["error_at_50"] < d["certsub"]["random_at_50"]),
            "cert_le_random_equal_cost": cnt(lambda d: d["certificate"]["error_at_50"] <= d["certificate"]["random_at_n_eq"]),
            "certsub_le_random_equal_cost": cnt(lambda d: d["certsub"]["error_at_50"] <= d["certsub"]["random_at_n_eq"]),
            "certsub_within_5pct_of_cert": cnt(lambda d: d["certsub"]["error_at_50"] <= 1.05 * d["certificate"]["error_at_50"]),
            "cert_le_random_equal_cost_in_run_basis": cnt(lambda d: d["certificate"]["error_at_50"] <= d["certificate"]["random_at_n_eq_in_run"]),
            "certsub_le_random_equal_cost_in_run_basis": cnt(lambda d: d["certsub"]["error_at_50"] <= d["certsub"]["random_at_n_eq_in_run"]),
            "random_reproduces_round_al_max_rel_diff": max(repro),
            "random_reproduces_round_al": max(repro) <= REPRO_TOL}
    v = {"AL5": summ["cert_lt_random_at50"] >= 4, "AL6": summ["certsub_lt_random_at50"] >= 4,
         "AL7": summ["cert_le_random_equal_cost"] >= 3, "AL8": summ["certsub_le_random_equal_cost"] >= 3,
         "AL9": summ["certsub_within_5pct_of_cert"] >= 4}
    Hy = pre["hypotheses"]
    hyp = {k: Hy[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                       "prediction_confirmed": bool(v[k]) == bool(Hy[k]["prediction"])} for k in Hy}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "per_class": per, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "al2_score.json"), "w"), indent=1, default=float)
    log("AL2: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items())
        + f"; random reproduces round AL: {summ['random_reproduces_round_al']} (max rel diff {max(repro):.1e})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("precheck", "run", "calibrate", "score"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--classes", nargs="+", default=list(CLASSES))
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "precheck":
        precheck(a.classes)
    elif a.cmd == "run":
        run(a.workers, a.classes, a.steps)
    elif a.cmd == "calibrate":
        calibrate(a.classes)
    else:
        score()


if __name__ == "__main__":
    main(sys.argv[1:])
