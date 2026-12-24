"""Round PH2 (pre-registered in ph2_preregistration.json before any run of this round): admissible physics-informed
training and three seeds for the learning baselines of round PH.

Round PH found that every model trained on the discrete energy alone, and every model trained on the data L2 error,
predicts an inverted deformation (det F <= 0, so the energy is not finite) somewhere in 20 to 25 of 25 test samples.
The barrier of round PH acts through the energy, weighted by the quadrature weight: a few inverted points in the
smallest corner elements of a graded mesh cost almost nothing. PH2 adds an admissibility penalty that weighs every
quadrature point equally,
    V_i(u) = sum_q max(J_MIN - det F_q(u), 0) / J_MIN        (training mesh of sample i, J_MIN = 0.05),
so that one inverted point costs at least 1, independent of the size of its element. No labels are needed.

Modes (same backbones, configuration, split, budget as round PH; seeds 0, 1, 2):
  l2, l2h1, physics            as round PH (round_phys.energy, label-free scale |f|^2/mu)
  physics_adm                  physics + V_i
  l2h1_adm                     data L2 + H1 + V_i
Index 1..12 of the GPU array = class (4) x seed (3); each task trains 2 architectures x 5 modes.
Outputs: ph2_runs/<class>/<arch>_<mode>_seed<s>.json (+ _pred.npz). round_phys is imported, not changed.

    python -m omar_pfem.verification_agent.round_ph2 gpu <task 1-12> [--device cuda] [--epochs N (smoke only)]
    python -m omar_pfem.verification_agent.round_ph2 precheck
    python -m omar_pfem.verification_agent.round_ph2 score
"""
import argparse
import json
import math
import os

import numpy as np

from omar_pfem.verification_agent import round_phys as PH

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ph2_runs")
PREREG = os.path.join(HERE, "ph2_preregistration.json")
CLASSES = PH.CLASSES
ARCHS = PH.ARCHS
MODES = ("l2", "l2h1", "physics", "physics_adm", "l2h1_adm")
SEEDS = (0, 1, 2)
EPOCHS, J_MIN, W_ADM = PH.EPOCHS, PH.J_MIN, 1.0
TASKS = len(CLASSES) * len(SEEDS)


def task_of(task):
    if not 1 <= task <= TASKS:
        raise ValueError(f"task {task} outside 1..{TASKS}")
    return CLASSES[(task - 1) // len(SEEDS)], SEEDS[(task - 1) % len(SEEDS)]


def _p(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def violation(D, uf):
    """Admissibility penalty: sum over the quadrature points of max(J_MIN - det F, 0) / J_MIN."""
    import torch
    _, Jd, _ = D._kin(uf)
    return torch.relu(J_MIN - Jd).sum() / J_MIN


def run(cls, arch, mode, seed, device="cuda", log=print, epochs=None):
    import time
    import torch
    from omar_pfem.verification_agent import no_qoi as Q
    from omar_pfem.verification_agent import no_zoo as Z
    from omar_pfem.verification_agent import round_ng as NG
    path = _p(cls, f"{arch}_{mode}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = Z.ClassData(cls, extra_tests=True)
    tr = D.samples["train"]
    extra, info = None, {}
    if mode != "l2" and mode != "l2h1":
        t0 = time.perf_counter()
        Ds = PH.discretisations(cls, tr, device)            # stored meshes, identity checked (round PH fix)
        uf_ref = [torch.tensor(s["u"].reshape(-1), dtype=torch.float64, device=device)[d.free_t] for s, d in zip(tr, Ds)]
        res = [float(torch.linalg.norm(d.residual(u)) / (torch.linalg.norm(d.fext) + 1e-300)) for d, u in zip(Ds, uf_ref)]
        if max(res) > 1e-6:
            raise RuntimeError(f"{cls}: label residual {max(res):.2e} at training sample {int(np.argmax(res))}")
        v_ref = [float(violation(d, u)) for d, u in zip(Ds, uf_ref)]
        if max(v_ref) > 0:
            raise RuntimeError(f"{cls}: a label violates det F >= {J_MIN} (penalty {max(v_ref):.3e}); the penalty "
                               "would push away from the reference solution")
        c = [float(d.fext @ d.fext) / d.mu + 1e-30 for d in Ds]
        info = {"setup_seconds": time.perf_counter() - t0, "label_residual_max": max(res),
                "label_violation_max": max(v_ref), "j_min": J_MIN, "w_adm": W_ADM}

        def extra(i, pr):
            uf = (pr.double() * D.scale).reshape(-1)[Ds[i].free_t]
            if mode == "physics":
                return PH.energy(Ds[i], uf) / c[i]
            if mode == "physics_adm":
                return PH.energy(Ds[i], uf) / c[i] + W_ADM * violation(Ds[i], uf)
            return W_ADM * violation(Ds[i], uf)              # l2h1_adm: added to the data loss
    loss = "l2" if mode == "l2" else "l2h1"
    pred = _p(cls, f"{arch}_{mode}_seed{seed}_pred.npz")
    r = Z.train_eval(D, arch, NG.CFG[arch], np.arange(len(tr)), "test", range(len(D.samples["test"])),
                     epochs or EPOCHS, seed, device, loss=loss, log=log, save_pred=pred, extra_loss=extra,
                     data_weight=0.0 if mode.startswith("physics") else 1.0)
    if not r.get("diverged"):
        rows = Q.predictions(cls, pred)
        r["qoi_rows"] = rows
        r["qoi_summary"] = Q.summary(rows)
    r |= {"class": cls, "arch": arch, "mode": mode, "seed": seed, "cfg": NG.CFG[arch], "epochs": epochs or EPOCHS,
          "host": os.uname()[1], **info}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"PH2 {cls} {arch} {mode} seed{seed}: test L2 {r.get('mean_rel_L2', float('nan')):.3e} "
        f"H1 {r.get('mean_rel_H1', float('nan')):.3e}, inverted test samples {inverted(r)}")
    return r


def inverted(r):
    """Number of test samples whose predicted energy is not finite (det F <= 0 somewhere); None if diverged."""
    if r.get("diverged") or "qoi_rows" not in r:
        return None
    return int(sum(1 for x in r["qoi_rows"] if x.get("energy") is None or not np.isfinite(float(x["energy"]))))


def gpu(task, device="cuda", log=print, epochs=None):
    import traceback
    import torch
    cls, seed = task_of(task)
    log(f"PH2 task {task}: {cls} seed {seed} on {os.uname()[1]}, "
        f"{torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}")
    for a in ARCHS:
        for m in MODES:
            try:
                run(cls, a, m, seed, device, log, epochs)
            except Exception:                                  # noqa: BLE001
                log(f"FAILED run {cls} {a} {m} seed{seed}")
                traceback.print_exc()


def precheck(log=print):
    """Read-only: stored training/test sets and pilot files of the four classes present."""
    ok = True
    for c in CLASSES:
        for f in ("train.npz", "test.npz", "pilot.json"):
            if not os.path.exists(os.path.join(HERE, "no_runs", c, f)):
                log(f"MISSING no_runs/{c}/{f}")
                ok = False
    log(f"{len(CLASSES)} classes, {TASKS} tasks (class x seed), {len(ARCHS) * len(MODES)} runs each: "
        + ("ALL PRESENT" if ok else "NOT READY"))
    return ok


# ================================================================== score ===========================
def score():
    pre = json.load(open(PREREG))
    R = {}
    for c in CLASSES:
        for a in ARCHS:
            for m in MODES:
                for s in SEEDS:
                    f = os.path.join(OUT, c, f"{a}_{m}_seed{s}.json")
                    if os.path.exists(f):
                        R[(c, a, m, s)] = json.load(open(f))
    ok = lambda k: k in R and not R[k].get("diverged")                                   # noqa: E731
    base = [(c, a, s) for c in CLASSES for a in ARCHS for s in SEEDS
            if all(ok((c, a, m, s)) for m in ("l2", "l2h1", "physics"))]
    g = lambda c, a, m, s, q: R[(c, a, m, s)][f"mean_rel_{q}"]                            # noqa: E731
    out = {"preregistration_frozen": pre["frozen_utc"], "cases": len(base), "hypotheses": {}}
    need = pre["min_cases"]

    def put(name, flags, num, den):
        n, k = len(flags), int(sum(flags))
        res = (k * den >= num * n) if n >= need else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}",
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}
    # physics_adm: a missing or diverged run counts as failing (the method did not deliver a model)
    adm = [(c, a, s) for c, a, s in base if (c, a, "physics_adm", s) in R]
    inv = lambda c, a, m, s: inverted(R[(c, a, m, s)])                                    # noqa: E731
    put("PA1_adm_reduces_inversion",
        [ok((c, a, "physics_adm", s)) and inv(c, a, "physics_adm", s) * 5 <= inv(c, a, "physics", s) for c, a, s in adm], 2, 3)
    put("PA2_adm_admissible", [ok((c, a, "physics_adm", s)) and inv(c, a, "physics_adm", s) == 0 for c, a, s in adm], 2, 3)
    put("PA3_adm_accuracy",
        [ok((c, a, "physics_adm", s)) and g(c, a, "physics_adm", s, "L2") <= 1.5 * g(c, a, "physics", s, "L2") for c, a, s in adm], 2, 3)
    sob = [(c, a, s) for c, a, s in base if (c, a, "l2h1_adm", s) in R]
    put("PA4_sobolev_adm_admissible", [ok((c, a, "l2h1_adm", s)) and inv(c, a, "l2h1_adm", s) == 0 for c, a, s in sob], 2, 3)
    put("PA5_sobolev_adm_cost",
        [ok((c, a, "l2h1_adm", s)) and g(c, a, "l2h1_adm", s, "H1") <= 1.1 * g(c, a, "l2h1", s, "H1") for c, a, s in sob], 2, 3)
    put("PA6_ph1_three_seeds", [g(c, a, "physics", s, "L2") <= 2 * g(c, a, "l2", s, "L2") for c, a, s in base], 1, 2)
    put("PA7_ph4_three_seeds", [g(c, a, "l2h1", s, "H1") < g(c, a, "l2", s, "H1") for c, a, s in base], 2, 3)
    spread = []
    for c in CLASSES:
        for a in ARCHS:
            v = [g(c, a, "l2h1", s, "L2") for s in SEEDS if ok((c, a, "l2h1", s))]
            if len(v) == len(SEEDS):
                spread.append(max(v) / min(v) <= 1.5)
    n_sp = len(spread)
    k_sp = int(sum(spread))
    res = (k_sp * 3 >= 2 * n_sp) if n_sp >= 6 else None
    out["hypotheses"]["PA8_seed_spread"] = {"count": f"{k_sp}/{n_sp}", "threshold": ">= 2/3",
                                            "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}
    H = pre["hypotheses_and_predictions"]
    for h, v in out["hypotheses"].items():
        p = H[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    out["table"] = {f"{c} {a} seed{s}": {m: ({"L2": R[(c, a, m, s)].get("mean_rel_L2"), "H1": R[(c, a, m, s)].get("mean_rel_H1"),
                                             "inverted": inverted(R[(c, a, m, s)]), "diverged": bool(R[(c, a, m, s)].get("diverged")),
                                             "train_s": R[(c, a, m, s)].get("train_seconds")} if (c, a, m, s) in R else None)
                                         for m in MODES} for c in CLASSES for a in ARCHS for s in SEEDS}
    json.dump(out, open(os.path.join(HERE, "ph2_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, v["count"], v["threshold"], "->", v["verdict"], "(predicted", v["prediction"], ")")
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gpu", "precheck", "score"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None, help="local smoke tests only")
    a = ap.parse_args()
    if a.cmd == "gpu":
        gpu(int(a.arg), a.device, epochs=a.epochs)
    elif a.cmd == "precheck":
        raise SystemExit(0 if precheck() else 1)
    else:
        score()
