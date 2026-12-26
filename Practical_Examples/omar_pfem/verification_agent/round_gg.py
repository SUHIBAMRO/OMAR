"""Round GG (26 Dec 2026): one neural operator for many geometries (pre-registration gg_preregistration.json).

Until now every operator of this project is trained for one problem class (one geometry family). Here ONE
Transolver-FiLM is trained on many generated classes of round NB at once and tested on classes it has never seen
(zero-shot), then fine-tuned on 100 samples of each unseen class and compared with training from scratch.

Class-agnostic inputs (every NB class: neo-Hookean, one clamped edge, one traction edge):
  nodes    x / L after shifting to the domain's lower-left corner (L = largest side of the outer boundary's box);
           flags of no_zoo.boundary_flags (support / loaded edge / other boundary);
  global   nu, log10(|t| / E), t / |t| (2), W / L, H / L   (6 numbers, the FiLM conditioning);
  target   u / u_s with u_s = |t| L / E (per sample; errors are relative, hence unchanged by the scaling).
Training loss: relative L2 with positive nodal weights (each P2 triangle split into 4 sub-triangles, area / 12 to
each of their nodes); the FE operators are NOT kept (they would need about 15 MB per sample on the GPU); evaluation
with the exact relative L2 and H1-seminorm of no_zoo.fe_errors, computed on the CPU per sample (fe_ops, numpy).
Model: no_zoo.build('transolver_film', 6, CFG) (the NB recipe's size: width 64, 5 layers, 32 slices, mlp ratio 2),
AdamW, OneCycle, batch 8, gradient clipping 1.0.

Classes (cluster data of round NB: no_runs/<class>/train1000.npz, test200.npz):
  held-out  50 classes drawn with random.Random(27) from round NB's Transolver-FiLM list (they have per-class
            FiLM and DeepONet results with 100 samples: the per-class baselines, nb_runs/final);
  train     the other classes of NB's DeepONet list (350), the first N_PER = 60 training samples of each.
Stages (resumable, each writes its own file in gg_runs/):
  pretrain   EPOCHS_PRE = 30 epochs on the pooled set (checkpoint after every epoch);
  seen       the pooled model on the 200 test samples of 50 training classes drawn with Random(28);
  zeroshot   the pooled model on the 200 test samples of each held-out class;
  finetune   per held-out class: the pooled model trained EPOCHS_FT = 100 epochs on its first 100 samples (lr 3e-4);
  scratch    per held-out class: the same model from random weights, same 100 samples and epochs (lr 1e-3).

    python -m omar_pfem.verification_agent.round_gg precheck              (read-only: data present, sizes, memory)
    python -m omar_pfem.verification_agent.round_gg run --device cuda     (all stages, resumable)
    python -m omar_pfem.verification_agent.round_gg smoke                 (local: classes B-H, tiny budgets)
    python -m omar_pfem.verification_agent.round_gg score                 -> gg_score.json
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gg_runs")
CFG = {"lr": 1e-3, "wd": 1e-5, "batch": 8, "width": 64, "layers": 5, "slices": 32, "mlp_ratio": 2}
N_HELD, N_SEEN, N_PER, N_FT = 50, 50, 60, 100
EPOCHS_PRE, EPOCHS_FT = 30, 100
LR_FT = 3e-4
TRAIN_SPLIT, TEST_SPLIT = "train1000", "test200"
N_GLOBAL = 6


def class_lists():
    p = json.load(open(os.path.join(HERE, "nb_preregistration.json")))["classes"]
    held = sorted(random.Random(27).sample(sorted(p["transolver_film"]), N_HELD))
    train = sorted(set(p["deeponet"]) - set(held))
    seen = sorted(random.Random(28).sample(train, N_SEEN))
    return train, held, seen


def _desc(cls, params):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent.no_qoi import KEY
    return P.CLASSES[KEY.get(cls, cls)]["description"](params)


def weights(nodes, elems):
    v = nodes[elems]                                        # (ne, 6, 2): v0 v1 v2 m01 m12 m20
    a = 0.5 * np.abs((v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1])
                     - (v[:, 2, 0] - v[:, 0, 0]) * (v[:, 1, 1] - v[:, 0, 1]))
    w = np.zeros(len(nodes))
    for tri in ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)):
        for k in tri:
            np.add.at(w, elems[:, k], a / 12)
    return w


def sample(cls, params, nodes, elems, u):
    from omar_pfem.verification_agent.no_zoo import boundary_flags
    d = _desc(cls, params)
    outer = np.asarray(d["domain"]["outer"], float)
    lo, hi = outer.min(0), outer.max(0)
    L = float((hi - lo).max())
    tr = [b for b in d["bcs"] if b["type"] == "traction"]
    if len(tr) != 1 or d.get("material", "neo_hookean") != "neo_hookean":
        raise SystemExit(f"STOP: {cls}: GG needs one traction edge and neo-Hookean material")
    t = np.asarray(tr[0]["t"], float)
    tm = float(np.hypot(*t))
    us = tm * L / float(d["E"])
    g = np.array([d["nu"], math.log10(tm / d["E"]), t[0] / tm, t[1] / tm, (hi - lo)[0] / L, (hi - lo)[1] / L],
                 np.float32)
    return {"x": nodes, "e": elems, "u": u / us, "us": us, "xn": ((nodes - lo) / L).astype(np.float32), "pn": g,
            "flags": boundary_flags(d, nodes, L), "w": weights(nodes, elems)}


def load(cls, split, n, first=0):
    Z = np.load(os.path.join(HERE, "no_runs", cls, f"{split}.npz"))
    m = len(Z["params"])
    if m < first + n:
        raise SystemExit(f"STOP: {cls} {split}: {m} samples, need {first + n}")
    return [sample(cls, Z["params"][i], Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]) for i in range(first, first + n)]


def fe_err(pred, s):
    from omar_pfem.verification_agent.no_zoo import fe_ops
    o = fe_ops(s["x"], s["e"])
    d = pred - s["u"]
    nrm = lambda f, M: float(((M @ f) ** 2).sum(1) @ o["w"])
    l2 = math.sqrt(nrm(d, o["N"]) / nrm(s["u"], o["N"]))
    h1 = math.sqrt((nrm(d, o["Gx"]) + nrm(d, o["Gy"])) / (nrm(s["u"], o["Gx"]) + nrm(s["u"], o["Gy"])))
    return l2, h1


def train(model, S, epochs, lr, device, seed, log=print, ckpt=None, tag=""):
    import torch
    from omar_pfem.verification_agent import no_zoo as NZ
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CFG["wd"])
    bs = CFG["batch"]
    spe = math.ceil(len(S) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * spe, pct_start=0.05)
    ep0, hist = 0, []
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        ep0, hist = st["epoch"], st["hist"]
        log(f"{tag}: resumed after epoch {ep0}")
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)
    for ep in range(ep0, epochs):
        model.train()
        sync()
        t0 = time.perf_counter()
        tot = 0.0
        for k in range(0, len(S), bs):
            ss = [S[i] for i in perm_slice(len(S), k, bs, ep, seed)]
            b = NZ.make_batch(ss, "transolver_film", device)
            preds = NZ.split_out(model(b), b, "transolver_film")
            ls = []
            for pr, s in zip(preds, ss):
                y = torch.tensor(s["u"], dtype=torch.float32, device=device)
                w = torch.tensor(s["w"], dtype=torch.float32, device=device)
                ls.append(torch.sqrt((((pr - y) ** 2).sum(1) * w).sum() / (((y ** 2).sum(1)) * w).sum()))
            lv = torch.stack(ls).mean()
            opt.zero_grad()
            lv.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(lv.detach()) * len(ss)
            if not math.isfinite(tot):
                raise RuntimeError(f"{tag}: diverged in epoch {ep}")
        sync()
        hist.append([ep + 1, tot / len(S), time.perf_counter() - t0])
        log(f"{tag} epoch {ep + 1}/{epochs}: loss {hist[-1][1]:.3e} ({hist[-1][2]:.1f} s)")
        if ckpt:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep + 1, "hist": hist}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    return hist


_PERMS = {}


def perm_slice(n, k, bs, ep, seed):
    """Batch k of epoch ep: a permutation that depends only on (n, ep, seed), so that a resumed run continues
    exactly as an uninterrupted one."""
    key = (n, ep, seed)
    if key not in _PERMS:
        _PERMS.clear()
        _PERMS[key] = np.random.default_rng(seed + 7919 * ep).permutation(n)
    return _PERMS[key][k:k + bs]


def evaluate(model, S, device):
    import torch
    from omar_pfem.verification_agent import no_zoo as NZ
    model.eval()
    rows, tms = [], []
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)
    with torch.no_grad():
        for s in S:
            b = NZ.make_batch([s], "transolver_film", device)
            sync()
            t0 = time.perf_counter()
            pr = NZ.split_out(model(b), b, "transolver_film")[0]
            sync()
            tms.append(time.perf_counter() - t0)
            l2, h1 = fe_err(pr.cpu().numpy().astype(np.float64), s)
            rows.append({"rel_L2": l2, "rel_H1": h1})
    return {"mean_rel_L2": float(np.mean([r["rel_L2"] for r in rows])),
            "mean_rel_H1": float(np.mean([r["rel_H1"] for r in rows])),
            "median_rel_L2": float(np.median([r["rel_L2"] for r in rows])), "n": len(rows),
            "inference_seconds_median": float(np.median(tms)), "rows": rows}


def _model(device, seed):
    import torch
    from omar_pfem.verification_agent import no_zoo as NZ
    torch.manual_seed(seed)
    return NZ.build("transolver_film", N_GLOBAL, CFG).to(device)


def _peak(device):
    import torch
    return float(torch.cuda.max_memory_allocated() / 2 ** 20) if device.startswith("cuda") else None


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path + ".tmp", "w"), indent=0, default=float)
    os.replace(path + ".tmp", path)


def run(device="cuda", train_c=None, held=None, seen=None, out=None, epochs_pre=None, epochs_ft=None, n_per=None,
        n_ft=None, n_test=200, log=print):
    import torch
    check_code()
    out = out or OUT
    tc, hc, sc = class_lists() if train_c is None else (train_c, held, seen)
    epochs_pre, epochs_ft = epochs_pre or EPOCHS_PRE, epochs_ft or EPOCHS_FT
    n_per, n_ft = n_per or N_PER, n_ft or N_FT
    os.makedirs(out, exist_ok=True)
    pre_json = os.path.join(out, "pretrain.json")
    model = _model(device, 0)
    if not os.path.exists(pre_json):
        t0 = time.perf_counter()
        S = []
        for c in tc:
            S += load(c, TRAIN_SPLIT, n_per)
        t_load = time.perf_counter() - t0
        log(f"pretrain: {len(S)} samples of {len(tc)} classes loaded in {t_load:.0f} s; "
            f"nodes median {int(np.median([len(s['x']) for s in S]))} max {max(len(s['x']) for s in S)}")
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        hist = train(model, S, epochs_pre, CFG["lr"], device, 0, log, os.path.join(out, "pretrain.pt"), "pretrain")
        torch.save(model.state_dict(), os.path.join(out, "pretrained_model.pt"))
        _dump(pre_json, {"classes": tc, "n_per": n_per, "n_samples": len(S), "epochs": epochs_pre, "cfg": CFG,
                         "history": hist, "load_seconds": t_load, "train_seconds": float(sum(h[2] for h in hist)),
                         "peak_gpu_mb": _peak(device), "n_param": sum(p.numel() for p in model.parameters()),
                         "host": os.uname().nodename})
        del S
    state = torch.load(os.path.join(out, "pretrained_model.pt"), map_location=device)
    model.load_state_dict(state)
    for stage, classes in (("seen", sc), ("zeroshot", hc)):
        for c in classes:
            p = os.path.join(out, stage, f"{c}.json")
            if os.path.exists(p):
                continue
            r = evaluate(model, load(c, TEST_SPLIT, n_test), device)
            _dump(p, {"class": c, "stage": stage} | r)
            log(f"{stage} {c}: L2 {r['mean_rel_L2']:.3e} H1 {r['mean_rel_H1']:.3e}")
    for c in hc:
        T = None
        for stage, lr, init in (("finetune", LR_FT, state), ("scratch", CFG["lr"], None)):
            p = os.path.join(out, stage, f"{c}.json")
            if os.path.exists(p):
                continue
            T = T or load(c, TEST_SPLIT, n_test)
            S = load(c, TRAIN_SPLIT, n_ft)
            m = _model(device, 1)
            if init is not None:
                m.load_state_dict(init)
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            hist = train(m, S, epochs_ft, lr, device, 1, lambda *a: None, None, f"{stage} {c}")
            r = evaluate(m, T, device)
            _dump(p, {"class": c, "stage": stage, "n_train": n_ft, "epochs": epochs_ft, "lr": lr, "history": hist,
                      "train_seconds": float(sum(h[2] for h in hist)), "peak_gpu_mb": _peak(device)} | r)
            log(f"{stage} {c}: L2 {r['mean_rel_L2']:.3e} H1 {r['mean_rel_H1']:.3e} "
                f"({sum(h[2] for h in hist):.0f} s)")
    log("GG run complete")


# md5 of the source of the no_zoo functions GG uses (identical in the cluster's round-NB version and the current one)
ZOO_FUNCS = {"build": "0790fff6d28c629c85c913e688f0a327", "make_batch": "1b4f5a2ecfc9d4e2a3e97ec7d810ae99",
             "split_out": "8f9d42464be5610176ebcc1c9d524b12", "boundary_flags": "042246f84a9c0a9eb82ad2ffd1fd54f1",
             "fe_ops": "ef5a8d4ce490d6e4190780d9136aacfe"}
NB_PREREG_MD5 = "415c92493ae5a85dece80b90053857a9"


def check_code():
    import hashlib
    import inspect
    from omar_pfem.verification_agent import no_zoo as NZ
    bad = [f for f, h in ZOO_FUNCS.items() if hashlib.md5(inspect.getsource(getattr(NZ, f)).encode()).hexdigest() != h]
    if NZ.DIM != 2:
        bad.append("DIM")
    if hashlib.md5(open(os.path.join(HERE, "nb_preregistration.json"), "rb").read()).hexdigest() != NB_PREREG_MD5:
        bad.append("nb_preregistration.json")
    if bad:
        raise SystemExit(f"STOP: code differs from the tested version: {bad}; nothing run")


def precheck(log=print):
    check_code()
    tc, hc, sc = class_lists()
    bad, nodes = [], []
    evaluated = set(sc) | set(hc)           # 27 Dec: test sets are read only for these (seen + held-out classes)
    for c in sorted(set(tc) | set(hc)):
        for split, need in ((TRAIN_SPLIT, max(N_PER, N_FT)),) + (((TEST_SPLIT, 200),) if c in evaluated else ()):
            f = os.path.join(HERE, "no_runs", c, f"{split}.npz")
            if not os.path.exists(f):
                bad.append(f"{c}/{split} missing")
                continue
            Z = np.load(f)
            if len(Z["params"]) < need:
                bad.append(f"{c}/{split} has {len(Z['params'])} < {need}")
            elif split == TRAIN_SPLIT:
                nodes.append(len(Z["nodes_0"]))
    log(f"train classes {len(tc)}, held-out {len(hc)}, seen-eval {len(sc)}; problems {len(bad)}")
    for b in bad[:20]:
        log("  " + b)
    if nodes:
        mem = len(tc) * N_PER * np.mean(nodes) * (2 * 8 + 2 * 8 + 2 * 4 + 3 * 4 + 8 + 3 * 8) / 2 ** 30
        log(f"nodes per sample: median {int(np.median(nodes))} max {max(nodes)}; host memory of the pooled set "
            f"about {mem:.1f} GB")
    log("ALL PRESENT" if not bad else "STOP: data incomplete")
    return not bad


def smoke(log=print):
    """Local check of the exact code path on the hand-made classes (split names train/test), tiny budgets."""
    global TRAIN_SPLIT, TEST_SPLIT
    TRAIN_SPLIT, TEST_SPLIT = "train", "test"
    out = os.environ.get("GG_SMOKE_OUT", "/tmp/gg_smoke")
    run("cpu", ["B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar"],
        ["G_nh_stepped_plate", "H_nh_beam_hole"], ["B_nh_cook"], out, epochs_pre=2, epochs_ft=2, n_per=8, n_ft=8,
        n_test=4, log=log)


def score(log=print):
    tc, hc, sc = class_lists()
    J = lambda st, c: json.load(open(os.path.join(OUT, st, f"{c}.json")))
    missing = [(st, c) for st, cl in (("seen", sc), ("zeroshot", hc), ("finetune", hc), ("scratch", hc)) for c in cl
               if not os.path.exists(os.path.join(OUT, st, f"{c}.json"))]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} stage results missing")
    nb = lambda c, a: json.load(open(os.path.join(HERE, "nb_runs", "final", c, f"{a}_n100.json")))
    nbm = lambda c, a: nb(c, a)["other_meshes"]["test200"]["mean_rel_L2"]
    have = [c for c in hc if os.path.exists(os.path.join(HERE, "nb_runs", "final", c, "transolver_film_n100.json"))]
    haves = [c for c in sc if os.path.exists(os.path.join(HERE, "nb_runs", "final", c, "transolver_film_n100.json"))]
    z = {c: J("zeroshot", c)["mean_rel_L2"] for c in hc}
    f = {c: J("finetune", c)["mean_rel_L2"] for c in hc}
    s = {c: J("scratch", c)["mean_rel_L2"] for c in hc}
    se = {c: J("seen", c)["mean_rel_L2"] for c in sc}
    summ = {"n_held": len(hc), "n_held_with_nb": len(have), "n_seen_with_nb": len(haves),
            "zeroshot_median": float(np.median(list(z.values()))), "seen_median": float(np.median(list(se.values()))),
            "finetune_median": float(np.median(list(f.values()))), "scratch_median": float(np.median(list(s.values()))),
            "nb_film_n100_median_held": float(np.median([nbm(c, "transolver_film") for c in have])) if have else None,
            "finetune_beats_scratch_share": float(np.mean([f[c] < s[c] for c in hc])),
            "finetune_beats_nb_film_share": float(np.mean([f[c] < nbm(c, "transolver_film") for c in have])) if have else None,
            "seen_beats_nb_film_share": float(np.mean([se[c] < nbm(c, "transolver_film") for c in haves])) if haves else None,
            "pretrain": {k: v for k, v in json.load(open(os.path.join(OUT, "pretrain.json"))).items() if k != "classes"}}
    pre = json.load(open(os.path.join(HERE, "gg_preregistration.json")))
    H = pre["hypotheses"]
    nbh = summ["nb_film_n100_median_held"]
    v = {"GG1": nbh is not None and summ["zeroshot_median"] <= 2 * nbh,
         "GG2": summ["finetune_beats_scratch_share"] >= 0.7,
         "GG3": (summ["finetune_beats_nb_film_share"] or 0) >= 0.5,
         "GG4": (summ["seen_beats_nb_film_share"] or 0) >= 0.5,
         "GG5": summ["zeroshot_median"] <= 1.5 * summ["seen_median"]}
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "gg_score.json"), "w"), indent=1)
    log("GG: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("precheck", "run", "smoke", "score"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.cmd == "precheck":
        sys.exit(0 if precheck() else 1)
    elif a.cmd == "run":
        if a.device.startswith("cuda"):
            import torch
            if not torch.cuda.is_available():
                print("STOP: no CUDA device")
                sys.exit(3)
        run(a.device)
    elif a.cmd == "smoke":
        smoke()
    else:
        score()


if __name__ == "__main__":
    main(sys.argv[1:])
