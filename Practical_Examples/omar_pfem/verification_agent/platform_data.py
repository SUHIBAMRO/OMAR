"""Training and test data for every verified generated class (21 Dec 2026).

Professor Rabczuk, 30 Nov: "an automated benchmark and dataset platform consisting of hundreds or thousands of
parametrized problem classes, each with many training and testing samples". The generated classes X001-X1156 have a
verified reference and 10 test samples (enough for the FEM decisions of rounds M2/MA/K), but no training data
except the 24 classes of round NG. This module adds, for every class with a verified reference and a test split:

  train    100 samples (seed 0, as for every platform class and round NG);
  test25   25 further test samples (seed 2), so that every class has 35 test samples in all (the existing 10 keep
           their coarse-FEM QoIs);

with the platform's reference solver at the class's verified reference mesh (dataset_platform._gen_one, the fixed
Newton of 21 Dec), timings and exclusions in ng_runs/<class>/<split>_manifest.json. Data generation only: no
hypothesis is tested. Resumable per class and split.

    python -m omar_pfem.verification_agent.platform_data block <1-58> [--workers 4]
    python -m omar_pfem.verification_agent.platform_data summary
"""
import argparse
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ng_runs")
SPLITS = (("train", 100, 0), ("test25", 25, 2))
BLOCK = 20


def classes():
    """Generated classes with a verified reference and a test split, in order (decided when the block runs)."""
    out = []
    for k in range(1, 1157):
        c = f"X{k:03d}_generated"
        d = os.path.join(HERE, "no_runs", c)
        pf = os.path.join(d, "pilot.json")
        if os.path.exists(pf) and os.path.exists(os.path.join(d, "test.npz")) and \
                (json.load(open(pf)).get("reference") is not None):
            out.append(c)
    return out


def split(cls, name, n, seed, workers=4, log=print):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from omar_pfem.verification_agent import dataset_platform as P
    d = os.path.join(HERE, "no_runs", cls)
    f = os.path.join(d, f"{name}.npz")
    mf = os.path.join(OUT, cls, f"{name}_manifest.json")
    os.makedirs(os.path.dirname(mf), exist_ok=True)
    if name == "train" and os.path.exists(os.path.join(OUT, cls, "train_manifest.json")):
        mf = os.path.join(OUT, cls, "train_manifest.json")      # round NG's manifest name
    if os.path.exists(f) and os.path.exists(mf):
        return json.load(open(mf))
    ref = json.load(open(os.path.join(d, "pilot.json")))["reference"]
    Ps = P.sample(cls, n, seed)
    t0 = time.time()
    arr, secs, steps, kept, failed = {}, [], [], [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for j, r in enumerate(ex.map(P._gen_one, [(cls, p, ref["level"], ref["mesh"]) for p in Ps])):
            if r[0] is None:
                failed.append({"index": j, "params": Ps[j].tolist(), "error": r[1]})
                continue
            x, e, u, sec, st, _ = r
            i = len(kept)
            kept.append(j)
            arr[f"nodes_{i}"], arr[f"elements_{i}"], arr[f"u_{i}"] = x, e, u
            secs.append(sec)
            steps.append(st)
    np.savez_compressed(f, params=Ps[kept], seconds=np.array(secs), load_steps=np.array(steps),
                        level=ref["level"], mesh=ref["mesh"], **arr)
    man = {"class": cls, "split": name, "reference": ref, "n": len(kept), "n_requested": n, "seed": seed,
           "excluded": failed, "cpu_seconds_total": float(sum(secs)), "wall_seconds": time.time() - t0,
           "workers": workers, "fingerprint": P.fingerprint()}
    json.dump(man, open(mf, "w"), indent=1)
    log(f"{cls} {name}: {len(kept)}/{n}, {sum(secs):.0f} CPU s")
    return man


def block(k, workers=4, log=print):
    cs = classes()[(k - 1) * BLOCK:k * BLOCK]
    log(f"block {k}: {len(cs)} classes ({cs[0] if cs else '-'} .. {cs[-1] if cs else '-'}) on {os.uname()[1]}")
    for c in cs:
        for name, n, seed in SPLITS:
            try:
                split(c, name, n, seed, workers, log)
            except Exception as e:                                # noqa: BLE001
                log(f"FAILED {c} {name}: {type(e).__name__}: {str(e)[:200]}")


def summary():
    rows = []
    for c in classes():
        r = {"class": c}
        for name, n, _ in SPLITS:
            mf = os.path.join(OUT, c, "train_manifest.json" if name == "train" else f"{name}_manifest.json")
            if os.path.exists(mf):
                m = json.load(open(mf))
                r[name] = f"{m['n']}/{m['n_requested']}"
        rows.append(r)
    done = sum(all(k in r for k, _, _ in SPLITS) for r in rows)
    print(f"{len(rows)} verified classes, {done} with all splits")
    for r in rows:
        if not all(k in r for k, _, _ in SPLITS):
            print("incomplete:", r)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "block":
        block(int(a.arg), a.workers)
    elif a.cmd == "summary":
        summary()
