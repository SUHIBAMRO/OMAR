"""Round NB, memory part (nb_preregistration.json): knowledge build on every class with data, then
knowledge.experiment_m2(first_new=1157, last=6156, out_name='knowledge_experiment_nb.json').

Only speed-up (allowed by the pre-registration: "may be made faster without changing its decisions"):
the class features (knowledge.features, unchanged) are computed in parallel and cached on disk
(knb_features.json, resumable), then served from that cache to the UNCHANGED knowledge.build(); the
records are therefore identical. Checks before anything is written:
  * 3 classes recomputed serially must give exactly the cached features;
  * the number of new classes (X1157-X6156) with verified data must equal EXPECTED_NEW (4,082, counted on
    the fetched files of 24 Dec), otherwise the cluster tree differs from the analysed one -> stop.
The knowledge base of this round is written to knowledge_base_nb.jsonl so that the knowledge_base.jsonl of
the earlier rounds stays as it was.

Entry point (cluster job knb_job.sh):
    python -m omar_pfem.verification_agent.round_knb run --workers 8
Smoke test (small scale, same path, other output names):
    python -m omar_pfem.verification_agent.round_knb run --workers 2 --max-classes 60 --last 1170 \
        --tag smoke --expected-new -1
"""
import argparse
import json
import os
import sys
import time

from omar_pfem.verification_agent import knowledge as K

HERE = K.HERE
FIRST_NEW, LAST = 1157, 6156
EXPECTED_NEW = 4082
OUT_NAME = "knowledge_experiment_nb.json"


def _paths(tag):
    sfx = "" if tag == "nb" else "_" + tag
    return (os.path.join(HERE, f"knb_features{sfx}.json"), os.path.join(HERE, f"knowledge_base_nb{sfx}.jsonl"),
            OUT_NAME if tag == "nb" else f"knowledge_experiment_nb_{tag}.json")


def _feat(cls):
    """Worker: (class, features or error text)."""
    import warnings
    warnings.filterwarnings("ignore")
    try:
        return cls, K.features(cls), None
    except Exception as e:                                       # noqa: BLE001
        return cls, None, f"{type(e).__name__}: {e}"


def features_all(classes, cache_file, workers, log=print):
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    todo = [c for c in classes if c not in cache]
    log(f"features: {len(classes)} classes, {len(classes) - len(todo)} cached, {len(todo)} to compute "
        f"with {workers} workers")
    t, errors = time.time(), {}
    if todo:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for k, (c, f, err) in enumerate(ex.map(_feat, todo, chunksize=8), 1):
                if err:
                    errors[c] = err
                else:
                    cache[c] = f
                if k % 250 == 0 or k == len(todo):
                    json.dump(cache, open(cache_file + ".tmp", "w"))
                    os.replace(cache_file + ".tmp", cache_file)
                    log(f"  {k}/{len(todo)} in {time.time() - t:.0f} s")
    if errors:
        # knowledge.build() would raise on these classes too; stop with the list instead of a partial result
        for c, e in list(errors.items())[:20]:
            log(f"  FEATURE ERROR {c}: {e}")
        raise SystemExit(f"STOP: features failed on {len(errors)} classes (first listed above); nothing built")
    return cache


def run(workers=8, max_classes=None, last=LAST, tag="nb", expected_new=EXPECTED_NEW, log=print):
    cache_file, kb_file, out_name = _paths(tag)
    out_path = os.path.join(HERE, out_name)
    if os.path.exists(out_path):
        d = json.load(open(out_path))
        log(f"ALREADY DONE: {out_name} exists ({d.get('n_classes')} classes, {d.get('n_decisions')} decisions); "
            "nothing to do")
        return d
    import gmsh                                                  # noqa: F401  (features need it; fail early)
    classes = K.all_classes()
    drawn = [c["name"] for c in json.load(open(os.path.join(HERE, "generated_classes.json")))]
    if max_classes:                                              # smoke test only: first classes + the new range
        rng = set(drawn[FIRST_NEW - 1:last])
        classes = classes[:max_classes] + [c for c in classes[max_classes:] if c in rng]
        K.all_classes = lambda: list(classes)
    new_with_data = [c for c in drawn[FIRST_NEW - 1:last] if c in set(classes)]
    log(f"host {os.uname()[1]}; {len(classes)} classes with data, of them {len(new_with_data)} in "
        f"X{FIRST_NEW:04d}-X{last:04d}")
    if expected_new >= 0 and len(new_with_data) != expected_new:
        raise SystemExit(f"STOP: {len(new_with_data)} new classes with data, expected {expected_new} "
                         "(the tree differs from the one analysed on 24 Dec)")
    cache = features_all(classes, cache_file, workers, log)
    for c in (classes[0], classes[len(classes) // 2], classes[-1]):       # serial check of the cache
        if K.features(c) != cache[c]:
            raise SystemExit(f"STOP: cached features of {c} differ from a serial computation")
    log("serial check of 3 classes: identical")
    orig_feat, orig_kb = K.features, K.KB
    K.features = lambda c, p=None: cache[c] if (p is None and c in cache) else orig_feat(c, p)
    K.KB = kb_file
    try:
        t = time.time()
        recs = K.build()
        log(f"build {time.time() - t:.0f} s -> {os.path.basename(kb_file)} ({len(recs)} records)")
        K.features = orig_feat
        have = {r["class"] for r in recs if r["kind"] == "fem"}
        if set(classes) - have:
            raise SystemExit(f"STOP: {len(set(classes) - have)} classes have no fem record after the build")
        t = time.time()
        out = K.experiment_m2(first_new=FIRST_NEW, last=last, out_name=out_name)
        log(f"experiment {time.time() - t:.0f} s: {out['n_classes']} classes, {out['n_decisions']} decisions")
        if out["n_classes"] != len(new_with_data) or out["n_decisions"] != 12 * len(new_with_data):
            raise SystemExit("STOP: experiment counts differ from the classes with data")
    finally:
        K.features, K.KB = orig_feat, orig_kb
    log("DONE")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 8) or 8))
    ap.add_argument("--max-classes", type=int, default=None)
    ap.add_argument("--last", type=int, default=LAST)
    ap.add_argument("--tag", default="nb")
    ap.add_argument("--expected-new", type=int, default=EXPECTED_NEW)
    a = ap.parse_args(argv)
    if a.tag == "nb" and (a.max_classes or a.last != LAST):
        sys.exit("a smoke test (--max-classes / --last) needs its own --tag")
    run(a.workers, a.max_classes, a.last, a.tag, a.expected_new,
        log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))


if __name__ == "__main__":
    main()
