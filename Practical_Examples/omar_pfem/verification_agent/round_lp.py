"""Round LP (26 Dec 2026): the robust load path (robust_load_path.py) on the 918 generated classes that round NB
excluded, and on 20 control classes that round NB verified. Pre-registration: lp_preregistration.json.

The pilot is the platform's (dataset_platform.pilot): the 4 corners of the (s, load) box at mid values of the other
parameters plus 6 random points (seed 7); candidates uniform/graded at levels 16 and 32 (graded only for classes with
a singular corner); a candidate is adequate when the relative L2 difference to level 2n is at most 1e-4 at every
point. Two differences, both for the classification: every one of the 10 points is solved at every candidate tried
(the production pilot stops a candidate after the first point fails the criterion), and each solve tracks the
stability of the load path (robust_load_path.solve, track_stability=True).

Class outcome:
  recovered     an adequate candidate with all 10 points converged and stable at n and 2n;
  limited       at the first candidate, at least one point loses stability on the load path ('unstable': a negative
                tangent eigenvalue; 'collapse': the load increment falls below 1/4096, a limit point); the record
                keeps for every point and both meshes the last stable load fraction;
  no_reference  every candidate converged and stable, none adequate;
  error         anything else (message kept);
  timeout       (amendment 26 Dec, before any cluster run) the class used up its wall-time budget (--budget-min).

    python -m omar_pfem.verification_agent.round_lp run --set excluded --task K --ntasks N [--workers 3]
    python -m omar_pfem.verification_agent.round_lp run --set control  --task 0 --ntasks 1
    python -m omar_pfem.verification_agent.round_lp status
    python -m omar_pfem.verification_agent.round_lp score            (after all tasks: lp_score.json)
Output: lp_runs/<class>.json (one per class; a class with a file is skipped, so every task is resumable).
"""
import argparse
import json
import os
import socket
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "lp_runs")
NB = os.path.join(HERE, "knowledge_experiment_nb.json")
EXPECTED = {"excluded": 918, "control": 20}
# md5 of the shared modules the robust pilot uses, as tested locally on 26 Dec; run() stops if the tree differs
DEPENDENCIES = {'class_generator.py': '24a11aa0a32ee0a993da31ecb35d5905', 'dataset_platform.py': '7df6353289919be1cce6ab802cfa6f89', 'geometry2d.py': 'd5992b4235c11d9eabdc97e8c738e5ed', 'gpu_fem_assessment.py': 'd17e7aacff1af65b450e0a2324b663a3', 'no_data.py': 'b3238b357261c2ba4ec81c9f4b00256c', 'pipeline2d_nh.py': 'ee8cfbf5cfdef8a81eca0d2749de0f37', 'materials2d.py': '26664fde7fe740f114a9d2a5b545a496', 'kinn.py': '46ba6c90134d1f8bcd6f11e3e2389742', 'pipeline2d.py': '943b37343b2d3c105157ee5dcf6c977e', 'remedy.py': '6c7a361f8491ee58a98d11dab817c806', 'corners_ext.py': '2674d727d544515eeb9cad017282eb93'}
CONTROL_SEED = 26


def classes(which):
    d = json.load(open(NB))
    if which == "excluded":
        out = sorted(d["excluded"])
    elif which == "control":
        verified = sorted({r["class"] for r in d["rows"]})
        rng = np.random.default_rng(CONTROL_SEED)
        out = sorted(rng.choice(verified, EXPECTED["control"], replace=False).tolist())
    else:
        raise SystemExit(f"unknown set {which}")
    if len(out) != EXPECTED[which]:
        raise SystemExit(f"STOP: {len(out)} classes in set {which}, expected {EXPECTED[which]}")
    return out


def reason(cls):
    d = json.load(open(NB))["excluded"]
    e = d.get(cls)
    if e is None:
        return "control"
    if "J <= 0" in e:
        return "J<=0"
    if "Newton not converged" in e:
        return "newton"
    return "no_reference"


def points(cls):
    """The production pilot's 10 points (dataset_platform.pilot, same order)."""
    from omar_pfem.verification_agent import dataset_platform as P
    C = P.CLASSES[cls]
    mid = {k: float(np.mean(C["box"][k])) for k in C["names"]}
    pts = []
    m1, m2 = C["main"]
    for a in C["box"][m1]:
        for b in C["box"][m2]:
            q = dict(mid, **{m1: a, m2: b})
            pts.append([q[k] for k in C["names"]])
    pts += [list(x) for x in P.sample(cls, 6, 7)]
    return pts


def _one(args):
    """Worker: one point at levels n and 2n with the robust path (spawned process)."""
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import class_generator  # noqa: F401  (registers the generated classes)
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import robust_load_path as RL
    cls, k, p, n, mesh = args
    row = {"point": k, "params": [float(x) for x in p], "mesh": mesh, "level": n}
    sol = {}
    for lev in (n, 2 * n):
        t = time.perf_counter()
        try:
            s = RL.solve(cls, p, lev, mesh)
            r = s["robust"]
            row[f"L{lev}"] = {"status": "ok", "seconds": time.perf_counter() - t, "increments": r["n_increments"],
                              "rejected": r["n_rejected"], "backtracks": r["backtracks"],
                              "non_descent": r["non_descent_steps"], "min_detF": r["min_detF"],
                              "qois": s["qois"]}
            sol[lev] = s
        except RL.LoadPathError as e:
            row[f"L{lev}"] = {"status": e.kind, "lam_ok": e.lam_ok, "lam_bad": e.lam_bad, "detail": e.detail,
                              "message": str(e)[:300], "seconds": time.perf_counter() - t}
        except Exception as e:                                   # noqa: BLE001
            row[f"L{lev}"] = {"status": "error", "message": f"{type(e).__name__}: {str(e)[:300]}",
                              "seconds": time.perf_counter() - t}
    if n in sol and 2 * n in sol:
        x, e, ub = D.nodal(sol[2 * n])
        row["rel_L2_vs_2n"] = float(D.rel_l2(x, e, D.on_nodes(sol[n], x), ub))
    return row


def pilot(cls, workers=3, log=print, budget_s=None):
    """The robust pilot of one class. budget_s (amendment of 26 Dec, before any cluster run): wall-time budget of the
    class; when it is used up the worker processes are killed and the class is recorded as outcome 'timeout' with
    the rows finished so far (a 'timeout' class counts as neither recovered nor limited)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    C = P.CLASSES[cls]
    pts = points(cls)
    singular = P.grading_plan(G2.make(C["description"](pts[0]))) is not None
    res = {"class": cls, "reason_nb": reason(cls), "criterion": P.CRITERION, "singular": singular, "tried": [],
           "rows": [], "budget_s": budget_s}
    t0 = time.time()
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
    try:
        for mesh, n in P.CANDIDATES:
            if mesh == "graded" and not singular:
                continue
            futs = [ex.submit(_one, (cls, k, p, n, mesh)) for k, p in enumerate(pts)]
            left = None if budget_s is None else max(1.0, budget_s - (time.time() - t0))
            done, pending = wait(futs, timeout=left)
            if pending:
                res["rows"] += [f.result() for f in futs if f in done]
                res["tried"].append({"mesh": mesh, "level": n, "timeout_points": len(pending)})
                res["outcome"], res["reference"] = "timeout", None
                log(f"{cls} {mesh} n={n}: TIMEOUT after {time.time() - t0:.0f} s ({len(pending)} points unfinished)")
                for pr in list(getattr(ex, "_processes", {}).values()):
                    pr.kill()
                return res
            rows = [f.result() for f in futs]
            res["rows"] += rows
            bad = [r for r in rows if r.get(f"L{n}", {}).get("status") != "ok" or r.get(f"L{2 * n}", {}).get("status") != "ok"]
            worst = max((r["rel_L2_vs_2n"] for r in rows if "rel_L2_vs_2n" in r), default=None)
            res["tried"].append({"mesh": mesh, "level": n, "failed_points": len(bad), "worst": worst,
                                 "adequate": (not bad) and worst is not None and worst <= P.CRITERION})
            log(f"{cls} {mesh} n={n}: failed points {len(bad)}, worst {worst}")
            if bad:
                kinds = sorted({r[f"L{lev}"]["status"] for r in bad for lev in (n, 2 * n) if r[f"L{lev}"]["status"] != "ok"})
                res["outcome"] = "error" if kinds == ["error"] else "limited"
                res["failure_kinds"] = kinds
                res["reference"] = None
                return res
            if worst <= P.CRITERION:
                res["outcome"], res["reference"] = "recovered", {"mesh": mesh, "level": n}
                return res
        res["outcome"], res["reference"] = "no_reference", None
        return res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def run(which, task, ntasks, workers, log=print, budget_min=None):
    import gmsh                                              # noqa: F401  (fail early on a node without libGLU)
    import pypardiso                                         # noqa: F401
    from omar_pfem.verification_agent import class_generator  # noqa: F401
    from omar_pfem.verification_agent import robust_load_path as RL
    import hashlib
    bad = {f: h for f, h in DEPENDENCIES.items()
           if hashlib.md5(open(os.path.join(HERE, f), "rb").read()).hexdigest() != h}
    if bad:
        raise SystemExit(f"STOP: shared modules differ from the tested ones: {sorted(bad)}; nothing run")
    os.makedirs(OUT, exist_ok=True)
    mine = classes(which)[task::ntasks]
    log(f"host {socket.gethostname()}; set {which}, task {task}/{ntasks}: {len(mine)} classes; "
        f"robust_load_path {RL.fingerprint()[:12]}; budget per class {budget_min} min")
    for cls in mine:
        f = os.path.join(OUT, f"{cls}.json")
        if os.path.exists(f):
            log(f"{cls}: done before, skipped")
            continue
        t = time.time()
        try:
            res = pilot(cls, workers, log, None if budget_min is None else 60.0 * budget_min)
        except Exception as e:                               # noqa: BLE001
            res = {"class": cls, "reason_nb": reason(cls), "outcome": "error",
                   "message": f"{type(e).__name__}: {str(e)[:300]}"}
        res.update({"set": which, "seconds": time.time() - t, "host": socket.gethostname(),
                    "robust_load_path_sha256": RL.fingerprint()})
        json.dump(res, open(f + ".tmp", "w"), indent=0)
        os.replace(f + ".tmp", f)
        log(f"{cls}: {res['outcome']} in {res['seconds']:.0f} s")
    log("DONE")


def status():
    import collections
    for which in ("excluded", "control"):
        cl = classes(which)
        done = [json.load(open(os.path.join(OUT, f"{c}.json"))) for c in cl if os.path.exists(os.path.join(OUT, f"{c}.json"))]
        c = collections.Counter((d["reason_nb"], d["outcome"]) for d in done)
        print(f"{which}: {len(done)}/{len(cl)} done", dict(sorted(c.items())))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "score"])
    ap.add_argument("--set", default="excluded")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=None, help="wall-time budget per class (outcome 'timeout')")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.set, a.task, a.ntasks, a.workers, log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True),
            budget_min=a.budget_min)
    elif a.cmd == "status":
        status()
    else:
        from omar_pfem.verification_agent import round_lp_score
        round_lp_score.score()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
