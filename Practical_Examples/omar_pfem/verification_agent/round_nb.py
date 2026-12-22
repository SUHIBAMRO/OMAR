"""Round NB: the platform at a larger scale, with the existing tools only (pre-registered in nb_preregistration.json
before any data of this round existed; 22 Dec 2026).

Professor Rabczuk, 22 Dec: "Are these 82 class problems really 82 classes which each class consisting of around
200-1000 different concrete sub-problems for NOs. If we have tested 82 and the full agentic loop, it is definitely
worth a paper." Until now: the agentic loop on 82 (round M2) + 1,000 (round K) generated classes; 125 samples per
class (100 training + 25 test, platform_data); operators trained on 38 classes (8 hand-made, 24 generated in round
NG, 6 in 3D). This round enlarges all three numbers with the same code:

  A. agentic loop: 5,000 further generated neo-Hookean classes X1157-X6156 (class_generator draw 5000 --seed 4),
     the pipeline of rounds M2/K (class_generator range: pilot, 10 test samples, coarse FEM with all QoIs, CPU
     timing), then the memory experiment of round K on them (knowledge.experiment_m2);
  B. data: 1,000 training (seed 0) and 200 test samples (seed 3) per class, platform_data.split (the platform's
     reference solver at the class's verified reference mesh), for 400 verified generated classes: all 82 verified
     classes of round M2 (the 82 classes named in the email), the 24 classes of round NG, and a random draw from
     the other verified neo-Hookean classes;
  C. operators: the round-NG recipe unchanged (round-Z configurations, l2h1 loss, 400 epochs, seed 0, same GPU
     node as the optimised FEM bench): deeponet on all 400 classes with 100, 250, 500 and 1,000 training samples
     (the first n of the 1,000), transolver_film on 200 of them (the M2 and NG classes and a random draw) with 100
     and 1,000. Errors on the 200 new test samples (L2, H1) and full QoIs on the 10 stored test samples, whose
     coarse-FEM QoIs give the matched FEM level; break-even per QoI as in round NG with the generation cost of n
     samples.

    python -m omar_pfem.verification_agent.round_nb select                      # lists (before the freeze)
    python -m omar_pfem.verification_agent.round_nb data <block 1-200> [--workers 8]
    python -m omar_pfem.verification_agent.round_nb gpu <task 1-200> [--device cuda]
    python -m omar_pfem.verification_agent.round_nb compact
    python -m omar_pfem.verification_agent.round_nb score
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "nb_runs")
PREREG = os.path.join(HERE, "nb_preregistration.json")
NEW_FIRST, NEW_LAST = 1157, 6156
SPLITS = (("train1000", 1000, 0), ("test200", 200, 3))
N_DON, N_FILM = (100, 250, 500, 1000), (100, 1000)
N_CLASSES_DON, N_CLASSES_FILM = 400, 200
SELECT_SEED = 20261222
DATA_BLOCK, GPU_TASKS = 2, 200
SEED = 0
QOIS = ("rel_L2", "rel_H1", "energy", "reaction", "stress_L2", "local_u", "local_vm")
LEVELS = (2, 3, 4, 6, 8)


# ================================================================== selection ======================
def select():
    """The class lists (frozen in the pre-registration; this function documents how they were drawn)."""
    from omar_pfem.verification_agent import round_ng as NG
    el = NG.eligible()                                   # verified neo-Hookean X017-X1156 with complete test data
    m2 = [c for c in el if 17 <= int(c[1:].split("_")[0]) <= 116]
    ng = json.load(open(NG.PREREG))["classes"]
    core = sorted(set(m2) | set(ng))
    rest = sorted(set(el) - set(core))
    rng = random.Random(SELECT_SEED)
    don = sorted(core + rng.sample(rest, N_CLASSES_DON - len(core)))
    film_extra = rng.sample(sorted(set(don) - set(core)), N_CLASSES_FILM - len(core))
    film = sorted(core + film_extra)
    return {"eligible": len(el), "m2": m2, "ng": ng, "deeponet": don, "transolver_film": film}


def lists():
    p = json.load(open(PREREG))
    return p["classes"]["deeponet"], p["classes"]["transolver_film"]


def _p(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ================================================================== B. data ========================
def data(block, workers=8, log=print):
    from omar_pfem.verification_agent import platform_data as PD
    don, _ = lists()
    for cls in don[(block - 1) * DATA_BLOCK: block * DATA_BLOCK]:
        for name, n, seed in SPLITS:
            try:
                PD.split(cls, name, n, seed, workers, log)
            except Exception as e:                       # noqa: BLE001
                log(f"FAILED data {cls} {name}: {type(e).__name__}: {str(e)[:200]}")


# ================================================================== C. operators ===================
def final_n(arch, cls, n, device="cuda", log=print, epochs=None):
    """The round-NG final (round-Z configuration, l2h1, seed 0) with the first n of the 1,000 training samples;
    evaluation: full QoIs on the stored test samples, L2/H1 on test200 (and test25 where present)."""
    from omar_pfem.verification_agent import no_qoi as Q
    from omar_pfem.verification_agent import no_zoo as Z
    from omar_pfem.verification_agent import round_ng as NG
    path = _p("final", cls, f"{arch}_n{n}.json")
    if os.path.exists(path):
        return json.load(open(path))
    extra = tuple(s for s in ("test200", "test25") if os.path.exists(os.path.join(HERE, "no_runs", cls, f"{s}.npz")))
    D = Z.ClassData(cls, n_train=n, train_split="train1000", extra_tests=False, extra_splits=extra)
    pred = _p("final", cls, f"{arch}_n{n}_pred.npz")
    r = Z.train_eval(D, arch, NG.CFG[arch], np.arange(len(D.samples["train"])), "test", range(len(D.samples["test"])),
                     epochs or Z.FINAL_EPOCHS, SEED, device, loss=NG.LOSS, log=log, save_pred=pred)
    if not r.get("diverged"):
        rows = Q.predictions(cls, pred)
        r["qoi_rows"] = rows
        r["qoi_summary"] = Q.summary(rows)
    r |= {"arch": arch, "class": cls, "seed": SEED, "loss": NG.LOSS, "cfg": NG.CFG[arch], "n_requested": n,
          "n_train": len(D.samples["train"]), "epochs": epochs or Z.FINAL_EPOCHS}
    json.dump(r, open(path, "w"), indent=0, default=float)
    t2 = r.get("other_meshes", {}).get("test200", {})
    log(f"FINAL {cls} {arch} n={n}: test L2 {r.get('mean_rel_L2', float('nan')):.3e}, test200 L2 "
        f"{t2.get('mean_rel_L2', float('nan')):.3e} H1 {t2.get('mean_rel_H1', float('nan')):.3e}, "
        f"{r.get('train_seconds', float('nan')):.0f} s")
    return r


def bench(cls, device="cuda", log=print):
    """round_ng.bench (optimised FEM, CPU PARDISO and cuDSS batch 1/5/10, levels 2-8) into nb_runs, so that the
    FEM is timed on the same GPU node as the operators of this task."""
    from omar_pfem.verification_agent import round_ng as NG
    old = NG.OUT
    NG.OUT = OUT
    try:
        return NG.bench(cls, device, log)
    finally:
        NG.OUT = old


def units(cls):
    don, film = lists()
    u = [("deeponet", n) for n in N_DON]
    if cls in film:
        u += [("transolver_film", n) for n in N_FILM]
    return u


def gpu(task, device="cuda", log=print, epochs=None):
    import traceback
    import torch
    don, _ = lists()
    log(f"NB task {task} on {os.uname()[1]}, {torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}")
    for cls in don[task - 1::GPU_TASKS]:
        jobs = [(bench, (cls, device), {})] + [(final_n, (a, cls, n, device), {"epochs": epochs}) for a, n in units(cls)]
        for f, a, kw in jobs:
            try:
                f(*a, log=log, **kw)
            except Exception:                                  # noqa: BLE001
                log(f"FAILED {f.__name__} {a}")
                traceback.print_exc()


# ================================================================== cost + score ===================
def _gen_per_sample(cls):
    mf = os.path.join(HERE, "ng_runs", cls, "train1000_manifest.json")
    if not os.path.exists(mf):
        return None
    m = json.load(open(mf))
    return m["cpu_seconds_total"] / max(m["n"], 1)


def unit_cost(cls, arch, n):
    """Break-even per QoI of one (arch, n) unit, as round_ng.breakeven (stored test samples, matched level)."""
    f = os.path.join(OUT, "final", cls, f"{arch}_n{n}.json")
    bf = os.path.join(OUT, cls, "bench.json")
    g = _gen_per_sample(cls)
    if not (os.path.exists(f) and os.path.exists(bf) and g):
        return None
    r = json.load(open(f))
    if r.get("diverged") or "qoi_rows" not in r:
        return {"diverged": True}
    T, T1 = {}, {}
    for row in json.load(open(bf))["rows"]:
        if row["solved"] and row["max_rel_diff"] is not None and row["max_rel_diff"] <= 1e-6:
            T[row["n"]] = min(T.get(row["n"], math.inf), row["seconds_per_sample"])
            if row["batch"] == 1:
                T1[row["n"]] = min(T1.get(row["n"], math.inf), row["seconds_per_sample"])
    fe = json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
    FE = {lv: {q: float(np.mean([x[q] for x in fe if x["n"] == lv and not x.get("failed")])) for q in QOIS}
          for lv in LEVELS}
    fixed = g * r["n_train"] + r["train_seconds"]
    inf_s = r["inference_seconds_mean"]
    Q = {}
    for q in QOIS:
        v = np.array([x.get(q, np.nan) for x in r["qoi_rows"]], float)
        if not np.all(np.isfinite(v)):
            Q[q] = {"status": "operator not finite", "nonfinite_share": float(np.mean(~np.isfinite(v)))}
            continue
        e = float(np.mean(v))
        lv = next((L for L in LEVELS if FE[L][q] <= e), None)
        nu = lv if lv is not None else 8
        t, t1 = T.get(nu, math.nan), T1.get(nu, math.nan)
        Q[q] = {"op_error": e, "level": lv if lv is not None else ">8", "fem_error": FE[nu][q],
                "break_even": fixed / (t - inf_s) if t > inf_s else math.inf,
                "break_even_batch1": fixed / (t1 - inf_s) if t1 > inf_s else math.inf, "upper_bound": lv is None}
    t2 = r.get("other_meshes", {}).get("test200", {})
    return {"n_train": r["n_train"], "generation_s": g * r["n_train"], "train_s": r["train_seconds"],
            "inf_s": inf_s, "fixed_s": fixed, "test200_L2": t2.get("mean_rel_L2"), "test200_H1": t2.get("mean_rel_H1"),
            "test200_max_L2": t2.get("max_rel_L2"), "n_param": r.get("n_param"), "qoi": Q}


def _status_new():
    st = {}
    for k in range(NEW_FIRST, NEW_LAST + 1):
        c = f"X{k:03d}_generated"
        d = os.path.join(HERE, "no_runs", c)
        pf = os.path.join(d, "pilot.json")
        if not os.path.exists(pf):
            st[c] = "no data"
        elif json.load(open(pf)).get("reference") is None:
            st[c] = "no verified reference"
        elif not os.path.exists(os.path.join(d, "qoi_fem_coarse.json")):
            st[c] = "unfinished"
        else:
            st[c] = "complete"
    return st


def score():
    pre = json.load(open(PREREG))
    H = pre["hypotheses_and_predictions"]
    don, film = lists()
    C = {c: {a: {n: unit_cost(c, a, n) for n in (N_DON if a == "deeponet" else N_FILM)}
             for a in (("deeponet", "transolver_film") if c in film else ("deeponet",))} for c in don}

    def ok(u):
        return u is not None and not u.get("diverged") and u.get("test200_L2") is not None

    ud = [c for c in don if all(ok(C[c]["deeponet"][n]) for n in N_DON)]
    uf = [c for c in film if all(ok(C[c]["transolver_film"][n]) for n in N_FILM)]
    ufd = [c for c in uf if ok(C[c]["deeponet"][N_DON[-1]])]
    out = {"preregistration_frozen": pre["frozen_utc"], "usable": {"deeponet": len(ud), "transolver_film": len(uf)},
           "hypotheses": {}, "per_class": C}

    def put(name, k, n, num, den, need, pool):
        enough = n >= need
        res = (k * den >= num * n) if enough else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}", "pool": pool,
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}

    md, mf = pre["min_usable"]["deeponet"], pre["min_usable"]["transolver_film"]
    L = lambda c, a, n: C[c][a][n]["test200_L2"]                       # noqa: E731
    put("NB1_deeponet_monotone", sum(all(L(c, "deeponet", a) > L(c, "deeponet", b) for a, b in zip(N_DON, N_DON[1:]))
                                     for c in ud), len(ud), 2, 3, md, "deeponet")
    put("NB2_deeponet_gain", sum(L(c, "deeponet", N_DON[-1]) <= 0.5 * L(c, "deeponet", N_DON[0]) for c in ud), len(ud), 2, 3,
        md, "deeponet")
    put("NB3_film_gain", sum(L(c, "transolver_film", N_FILM[-1]) <= 0.5 * L(c, "transolver_film", N_FILM[0]) for c in uf),
        len(uf), 2, 3, mf, "transolver_film")

    def be(c, n):
        q = C[c]["transolver_film"][n]["qoi"]["rel_L2"]
        return q.get("break_even_batch1", math.inf) if not q.get("status") else math.inf
    put("NB4_film_breakeven_grows", sum(be(c, N_FILM[-1]) > be(c, N_FILM[0]) for c in uf), len(uf), 2, 3, mf, "transolver_film")
    put("NB5_film_vs_deeponet_H1", sum(C[c]["transolver_film"][N_FILM[-1]]["test200_H1"] < C[c]["deeponet"][N_DON[-1]]["test200_H1"]
                                       for c in ufd), len(ufd), 2, 3, mf, "transolver_film and deeponet at 1000")
    put("NB6_film_L2_1e-3", sum(L(c, "transolver_film", N_FILM[-1]) <= 1e-3 for c in uf), len(uf), 1, 2, mf,
        "transolver_film")
    # A. the agentic loop on the 5,000 new classes (round K's hypotheses and thresholds)
    st = _status_new()
    n = {s: sum(v == s for v in st.values()) for s in ("complete", "no verified reference", "unfinished", "no data")}
    out["new_classes"] = n
    dec = n["complete"] + n["no verified reference"]
    out["hypotheses"]["NBK1_reliability"] = {
        "fraction": n["complete"] / max(dec, 1), "decided": dec,
        "verdict": "INCONCLUSIVE" if dec < len(st) else ("TRUE" if n["complete"] / dec >= 0.75 else "FALSE")}
    ef = os.path.join(HERE, "knowledge_experiment_nb.json")
    if os.path.exists(ef) and n["complete"] >= pre["min_usable"]["new_classes_complete"]:
        E = json.load(open(ef))
        g, f, o = (E[k]["all"]["miss_rate"] for k in ("improved_growing", "improved_frozen", "original_growing"))
        pos = sorted({r["position"] for r in E["rows"]})
        q = max(len(pos) // 4, 1)
        first, last = set(pos[:q]), set(pos[-q:])
        m1 = float(np.mean([r["improved_growing_miss"] for r in E["rows"] if r["position"] in first]))
        m4 = float(np.mean([r["improved_growing_miss"] for r in E["rows"] if r["position"] in last]))
        out["hypotheses"]["NBK2_misses"] = {"value": g, "verdict": "TRUE" if g <= 0.10 else "FALSE"}
        out["hypotheses"]["NBK3_learning"] = {"first_quarter": m1, "last_quarter": m4,
                                              "verdict": "TRUE" if m4 <= m1 else "FALSE"}
        out["hypotheses"]["NBK4_growing_vs_frozen"] = {"growing": g, "frozen": f, "verdict": "TRUE" if g <= f else "FALSE"}
        out["hypotheses"]["NBK5_original"] = {"value": o, "verdict": "TRUE" if o >= 0.5 else "FALSE"}
    else:
        for h in ("NBK2_misses", "NBK3_learning", "NBK4_growing_vs_frozen", "NBK5_original"):
            out["hypotheses"][h] = {"verdict": "INCONCLUSIVE", "reason": "too few complete classes or no experiment file"}
    for h, v in out["hypotheses"].items():
        p = H[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    json.dump(out, open(os.path.join(HERE, "nb_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, {k: v[k] for k in v if k in ("count", "fraction", "value", "verdict", "prediction")})
    return out


def compact():
    """One line per class (data, FEM bench, operators), to paste back."""
    don, _ = lists()
    for c in don:
        line = [c]
        for name, n, _ in SPLITS:
            mf = os.path.join(HERE, "ng_runs", c, f"{name}_manifest.json")
            line.append(f"{name} {json.load(open(mf))['n']}" if os.path.exists(mf) else f"{name} -")
        line.append("bench" if os.path.exists(os.path.join(OUT, c, "bench.json")) else "no bench")
        for a, n in units(c):
            f = os.path.join(OUT, "final", c, f"{a}_n{n}.json")
            if os.path.exists(f):
                r = json.load(open(f))
                t2 = r.get("other_meshes", {}).get("test200", {})
                line.append(f"{a[:4]}{n} " + ("DIVERGED" if r.get("diverged") else
                                              f"{t2.get('mean_rel_L2', float('nan')):.2e} {r['train_seconds']:.0f}s"))
        print(" | ".join(line))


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
    if a.cmd == "select":
        s = select()
        print(json.dumps({k: (v if isinstance(v, int) else len(v)) for k, v in s.items()}))
    elif a.cmd == "data":
        data(int(a.arg), a.workers)
    elif a.cmd == "gpu":
        gpu(int(a.arg), a.device, epochs=a.epochs)
    elif a.cmd == "compact":
        compact()
    elif a.cmd == "score":
        score()
