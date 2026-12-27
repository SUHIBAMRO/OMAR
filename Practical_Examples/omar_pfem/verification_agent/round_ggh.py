"""Round GGH (27 Dec 2026): round GG's pooled operator trained with a gradient term (ggh_preregistration.json).

Round GG trained ONE Transolver-FiLM on 350 generated classes with a relative-L2 loss. Its displacement error was
moderate (fine-tuned median 0.41 %), but its gradient error was 28 to 43 % in H1, against 0.55 % for round NB's
per-class operators, which were trained with an H1 term (loss l2h1). Post hoc (round_gg_posthoc), the H1 error is
node-to-node noise concentrated on the smallest elements (graded corners), which the area-weighted L2 loss hardly
weights. GGH repeats round GG with ONE change: the training loss of every stage (pretraining, fine-tuning, training
from scratch) is relative L2 (round GG's nodal weights) + relative H1 seminorm, as round NB's per-class operators.

The H1 term is computed per batch from the element geometry: isoparametric P2 gradients at the 3 points of the
order-2 triangle rule (exact for |grad|^2 on straight-sided elements), with the formulas of no_zoo.fe_ops; the
geometric factors are formed in float64 on the CPU from coordinates relative to each element's first node (round-off
on the corner elements, 6e-6 to 7e-5 of the domain size on the probe meshes) and sent to the device per batch, so no operator is stored (round GG's reason for
an L2-only loss). Everything else is round GG's code, imported unchanged: classes (350 train, 50 held-out, 50 seen),
samples (60 per class; 100 for fine-tuning), model, optimiser, epochs (30 / 100), learning rates, seeds, evaluation
(exact relative L2 and H1 of round GG's fe_err, order-6 quadrature).

    python -m omar_pfem.verification_agent.round_ggh precheck              (read-only: round GG's precheck + loss check)
    python -m omar_pfem.verification_agent.round_ggh run --device cuda     (all stages, resumable)  -> ggh_runs/
    python -m omar_pfem.verification_agent.round_ggh smoke                 (local: classes B-H, tiny budgets)
    python -m omar_pfem.verification_agent.round_ggh score                 -> ggh_score.json
    python -m omar_pfem.verification_agent.round_ggh probe                 (local, after the fetch) -> ggh_probe/
    python -m omar_pfem.verification_agent.round_figures ggh               -> figures/ggh/
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

from omar_pfem.verification_agent import round_gg as G

HERE = G.HERE
OUT = os.path.join(HERE, "ggh_runs")
QORDER = 2
H1_CHECK_TOL = 1e-6      # loss H1 against no_zoo.fe_ops at the same order (float64), relative
# the three held-out classes of the GG post-hoc probe (gg_posthoc.json: lowest, median and highest zero-shot L2 of GG);
# their fine-tuned GGH models are stored, and GG's fine-tuning is repeated for them (models stored, and a reproducibility
# check against gg_runs/finetune), so that maps of GG against GGH can be drawn on the locally solved probe samples
PROBE = ("X748_generated", "X107_generated", "X992_generated")
GG_MODEL_MD5 = "68b209c5baf35b5236926e3d14840756"     # gg_runs/pretrained_model.pt as fetched (27 Dec)


def grad_ops(x, e, order=QORDER):
    """Per-element P2 gradient operators at the quadrature points: gx, gy (ne, 6, q) and weights w (ne, q), float64.
    Formulas of no_zoo.fe_ops (isoparametric P2, scikit-fem node order), on coordinates relative to node 0 of each
    element (the gradients are translation invariant)."""
    from skfem.quadrature import get_quadrature
    from skfem.refdom import RefTri
    Xq, Wq = get_quadrature(RefTri, order)
    s, t = Xq
    lam = 1 - s - t
    dS = np.array([-(4 * lam - 1), 4 * s - 1, 0 * s, 4 * (lam - s), 4 * t, -4 * t])
    dT = np.array([-(4 * lam - 1), 0 * s, 4 * t - 1, -4 * s, 4 * s, 4 * (lam - t)])
    Xe = x[e].astype(np.float64)
    Xe = Xe - Xe[:, :1]
    J = np.stack([np.einsum("eac,aq->ecq", Xe, dS), np.einsum("eac,aq->ecq", Xe, dT)], -1)   # (ne, 2, q, 2)
    det = J[:, 0, :, 0] * J[:, 1, :, 1] - J[:, 0, :, 1] * J[:, 1, :, 0]
    gx = (J[:, 1, :, 1][:, None] * dS[None] - J[:, 1, :, 0][:, None] * dT[None]) / det[:, None]
    gy = (-J[:, 0, :, 1][:, None] * dS[None] + J[:, 0, :, 0][:, None] * dT[None]) / det[:, None]
    return gx, gy, np.abs(det) * Wq[None]


CACHE_MAX = 2000          # training sets up to this size keep the operators on the device (fine-tuning, scratch)


def _ops(s, device, cache):
    import torch
    if cache and "_ggh_ops" in s:
        return s["_ggh_ops"]
    gx, gy, w = grad_ops(s["x"], s["e"])
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    o = (f(gx), f(gy), f(w), torch.tensor(s["e"], dtype=torch.long, device=device))
    if cache:
        s["_ggh_ops"] = o
    return o


def h1_loss(pr, y, s, device, cache=False):
    """Relative H1 seminorm of pr - y (torch, (nn, 2)) on sample s; differentiable in pr."""
    import torch
    gx, gy, w, e = _ops(s, device, cache)

    def semi(u):
        ue = u[e]                                                   # (ne, 6, 2)
        return (((torch.einsum("eaq,eac->eqc", gx, ue) ** 2).sum(-1)
                 + (torch.einsum("eaq,eac->eqc", gy, ue) ** 2).sum(-1)) * w).sum()
    return torch.sqrt(semi(pr - y) / semi(y))


def train(model, S, epochs, lr, device, seed, log=print, ckpt=None, tag=""):
    """round_gg.train with the loss relative L2 (nodal weights) + relative H1 seminorm; otherwise identical."""
    import torch
    from omar_pfem.verification_agent import no_zoo as NZ
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=G.CFG["wd"])
    bs = G.CFG["batch"]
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
    cache = len(S) <= CACHE_MAX
    for ep in range(ep0, epochs):
        model.train()
        sync()
        t0 = time.perf_counter()
        tot = tl2 = th1 = 0.0
        for k in range(0, len(S), bs):
            ss = [S[i] for i in G.perm_slice(len(S), k, bs, ep, seed)]
            b = NZ.make_batch(ss, "transolver_film", device)
            preds = NZ.split_out(model(b), b, "transolver_film")
            ls, l2s, h1s = [], [], []
            for pr, s in zip(preds, ss):
                y = torch.tensor(s["u"], dtype=torch.float32, device=device)
                w = torch.tensor(s["w"], dtype=torch.float32, device=device)
                l2 = torch.sqrt((((pr - y) ** 2).sum(1) * w).sum() / (((y ** 2).sum(1)) * w).sum())
                h1 = h1_loss(pr, y, s, device, cache)
                ls.append(l2 + h1)
                l2s.append(l2.detach())                 # logging only: summed on the device, one transfer per step
                h1s.append(h1.detach())
            lv = torch.stack(ls).mean()
            opt.zero_grad()
            lv.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(lv.detach()) * len(ss)
            tl2 += float(torch.stack(l2s).sum())
            th1 += float(torch.stack(h1s).sum())
            if not math.isfinite(tot):
                raise RuntimeError(f"{tag}: diverged in epoch {ep}")
        sync()
        hist.append([ep + 1, tot / len(S), time.perf_counter() - t0, tl2 / len(S), th1 / len(S)])
        log(f"{tag} epoch {ep + 1}/{epochs}: loss {hist[-1][1]:.3e} (L2 {hist[-1][3]:.3e}, H1 {hist[-1][4]:.3e}; "
            f"{hist[-1][2]:.1f} s)")
        if ckpt:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep + 1, "hist": hist}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    return hist


def check_loss(S, log=print):
    """The loss's H1 term equals no_zoo.fe_ops at the same quadrature order (float64) on real samples, and the
    order-2 rule agrees with round GG's order-6 evaluation (fe_err) to quadrature accuracy; STOP otherwise."""
    from omar_pfem.verification_agent.no_zoo import fe_ops
    worst, worst6 = 0.0, 0.0
    rng = np.random.default_rng(0)
    for s in S:
        d = s["u"] * (1 + 0.05 * rng.standard_normal(s["u"].shape)) - s["u"]   # a noisy error field
        gx, gy, w = grad_ops(s["x"], s["e"])
        semi = lambda u: float(((np.einsum("eaq,eac->eqc", gx, u[s["e"]]) ** 2).sum(-1)
                                + (np.einsum("eaq,eac->eqc", gy, u[s["e"]]) ** 2).sum(-1)).ravel() @ w.ravel())
        mine = math.sqrt(semi(d) / semi(s["u"]))
        o = fe_ops(s["x"], s["e"], order=QORDER)
        nrm = lambda f, M: float(((M @ f) ** 2).sum(1) @ o["w"])
        ref = math.sqrt((nrm(d, o["Gx"]) + nrm(d, o["Gy"])) / (nrm(s["u"], o["Gx"]) + nrm(s["u"], o["Gy"])))
        worst = max(worst, abs(mine - ref) / ref)
        worst6 = max(worst6, abs(mine - G.fe_err(s["u"] + d, s)[1]) / G.fe_err(s["u"] + d, s)[1])
    log(f"loss check on {len(S)} samples: H1 term vs no_zoo.fe_ops (order {QORDER}) max rel diff {worst:.1e}; "
        f"vs order-6 evaluation {worst6:.1e}")
    if worst > H1_CHECK_TOL:
        raise SystemExit(f"STOP: the loss's H1 term differs from no_zoo.fe_ops by {worst:.1e} (> {H1_CHECK_TOL})")
    if worst6 > 0.05:
        raise SystemExit(f"STOP: order-{QORDER} H1 differs from the order-6 evaluation by {worst6:.1e} (> 5 %)")
    return worst, worst6


def _md5(path):
    import hashlib
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def run(device="cuda", train_c=None, held=None, seen=None, out=None, epochs_pre=None, epochs_ft=None, n_per=None,
        n_ft=None, n_test=200, probe=PROBE, gg_out=None, gg_md5=GG_MODEL_MD5, log=print):
    """round_gg.run with this module's train (loss l2 + h1) and output directory ggh_runs; then the probe stage."""
    import torch
    G.check_code()
    out = out or OUT
    gg_out = gg_out or G.OUT
    tc, hc, sc = G.class_lists() if train_c is None else (train_c, held, seen)
    if not set(probe) <= set(hc):
        raise SystemExit(f"STOP: probe classes {sorted(set(probe) - set(hc))} are not held-out classes")
    epochs_pre, epochs_ft = epochs_pre or G.EPOCHS_PRE, epochs_ft or G.EPOCHS_FT
    n_per, n_ft = n_per or G.N_PER, n_ft or G.N_FT
    os.makedirs(out, exist_ok=True)
    pre_json = os.path.join(out, "pretrain.json")
    model = G._model(device, 0)
    if not os.path.exists(pre_json):
        t0 = time.perf_counter()
        S = []
        for c in tc:
            S += G.load(c, G.TRAIN_SPLIT, n_per)
        t_load = time.perf_counter() - t0
        log(f"pretrain: {len(S)} samples of {len(tc)} classes loaded in {t_load:.0f} s; "
            f"nodes median {int(np.median([len(s['x']) for s in S]))} max {max(len(s['x']) for s in S)}")
        check_loss(S[:: max(1, len(S) // 20)], log)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        hist = train(model, S, epochs_pre, G.CFG["lr"], device, 0, log, os.path.join(out, "pretrain.pt"), "pretrain")
        torch.save(model.state_dict(), os.path.join(out, "pretrained_model.pt"))
        G._dump(pre_json, {"classes": tc, "n_per": n_per, "n_samples": len(S), "epochs": epochs_pre, "cfg": G.CFG,
                           "loss": "l2 (nodal weights) + h1 (order-2 quadrature)", "history": hist,
                           "load_seconds": t_load, "train_seconds": float(sum(h[2] for h in hist)),
                           "peak_gpu_mb": G._peak(device), "n_param": sum(p.numel() for p in model.parameters()),
                           "host": os.uname().nodename})
        del S
    state = torch.load(os.path.join(out, "pretrained_model.pt"), map_location=device)
    model.load_state_dict(state)
    for stage, classes in (("seen", sc), ("zeroshot", hc)):
        for c in classes:
            p = os.path.join(out, stage, f"{c}.json")
            if os.path.exists(p):
                continue
            r = G.evaluate(model, G.load(c, G.TEST_SPLIT, n_test), device)
            G._dump(p, {"class": c, "stage": stage} | r)
            log(f"{stage} {c}: L2 {r['mean_rel_L2']:.3e} H1 {r['mean_rel_H1']:.3e}")
    for c in hc:
        T = None
        for stage, lr, init in (("finetune", G.LR_FT, state), ("scratch", G.CFG["lr"], None)):
            p = os.path.join(out, stage, f"{c}.json")
            if os.path.exists(p):
                continue
            T = T or G.load(c, G.TEST_SPLIT, n_test)
            S = G.load(c, G.TRAIN_SPLIT, n_ft)
            m = G._model(device, 1)
            if init is not None:
                m.load_state_dict(init)
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            hist = train(m, S, epochs_ft, lr, device, 1, lambda *a: None, None, f"{stage} {c}")
            r = G.evaluate(m, T, device)
            if c in probe and stage == "finetune":
                os.makedirs(os.path.join(out, "models"), exist_ok=True)
                torch.save(m.state_dict(), os.path.join(out, "models", f"ggh_finetune_{c}.pt"))
            G._dump(p, {"class": c, "stage": stage, "n_train": n_ft, "epochs": epochs_ft, "lr": lr, "history": hist,
                        "train_seconds": float(sum(h[2] for h in hist)), "peak_gpu_mb": G._peak(device)} | r)
            log(f"{stage} {c}: L2 {r['mean_rel_L2']:.3e} H1 {r['mean_rel_H1']:.3e} "
                f"({sum(h[2] for h in hist):.0f} s)")
    # probe stage: GG's fine-tuning repeated with round GG's own train (L2 loss) for the probe classes
    gg_model = os.path.join(gg_out, "pretrained_model.pt")
    for c in probe:
        p = os.path.join(out, "gg_finetune", f"{c}.json")
        if os.path.exists(p):
            continue
        if gg_md5 and _md5(gg_model) != gg_md5:
            raise SystemExit(f"STOP: {gg_model} is not the GG model of the paper (md5 {_md5(gg_model)})")
        m = G._model(device, 1)
        m.load_state_dict(torch.load(gg_model, map_location=device))
        S, T = G.load(c, G.TRAIN_SPLIT, n_ft), G.load(c, G.TEST_SPLIT, n_test)
        hist = G.train(m, S, epochs_ft, G.LR_FT, device, 1, lambda *a: None, None, f"gg finetune {c}")
        r = G.evaluate(m, T, device)
        os.makedirs(os.path.join(out, "models"), exist_ok=True)
        torch.save(m.state_dict(), os.path.join(out, "models", f"gg_finetune_{c}.pt"))
        orig = json.load(open(os.path.join(gg_out, "finetune", f"{c}.json")))
        rd = abs(r["mean_rel_L2"] - orig["mean_rel_L2"]) / orig["mean_rel_L2"]
        G._dump(p, {"class": c, "stage": "gg_finetune_repeated", "history": hist,
                    "train_seconds": float(sum(h[2] for h in hist)), "gg_original_mean_rel_L2": orig["mean_rel_L2"],
                    "gg_original_mean_rel_H1": orig["mean_rel_H1"], "repro_rel_diff_L2": rd} | r)
        log(f"gg finetune repeated {c}: L2 {r['mean_rel_L2']:.3e} (GG run: {orig['mean_rel_L2']:.3e}, rel diff "
            f"{rd:.1e}) H1 {r['mean_rel_H1']:.3e}")
    log("GGH run complete")


def precheck(log=print):
    ok = G.precheck(log)
    tc, hc, _ = G.class_lists()
    if not set(PROBE) <= set(hc):
        log(f"STOP: probe classes not held out: {sorted(set(PROBE) - set(hc))}")
        ok = False
    gm = os.path.join(G.OUT, "pretrained_model.pt")
    if not os.path.exists(gm) or _md5(gm) != GG_MODEL_MD5:
        log(f"STOP: {gm} missing or not the GG model of the paper")
        ok = False
    miss = [c for c in PROBE if not os.path.exists(os.path.join(G.OUT, "finetune", f"{c}.json"))]
    if miss:
        log(f"STOP: GG fine-tune results missing for {miss}")
        ok = False
    if ok:
        check_loss([s for c in tc[:: max(1, len(tc) // 10)] for s in G.load(c, G.TRAIN_SPLIT, 2)], log)
        log("GGH precheck ok")
    return ok


def smoke(log=print):
    """Local check of the exact code path on the hand-made classes (split names train/test), tiny budgets: a GG smoke
    run (round_gg.run, the GG reference of the probe stage), then GGH with G_nh_stepped_plate as the probe class."""
    G.TRAIN_SPLIT, G.TEST_SPLIT = "train", "test"
    out = os.environ.get("GGH_SMOKE_OUT", "/tmp/ggh_smoke")
    args = (["B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar"],
            ["G_nh_stepped_plate", "H_nh_beam_hole"], ["B_nh_cook"])
    kw = dict(epochs_pre=2, epochs_ft=2, n_per=8, n_ft=8, n_test=4, log=log)
    G.run("cpu", *args, os.path.join(out, "gg"), **kw)
    run("cpu", *args, os.path.join(out, "ggh"), probe=("G_nh_stepped_plate",), gg_out=os.path.join(out, "gg"),
        gg_md5=None, **kw)


PROBE_OUT = os.path.join(HERE, "ggh_probe")
PROBE_TOL = 1e-4         # GG zero-shot prediction here against the one stored by round_gg_posthoc (relative, max norm)


def von_mises(x, e, u, E, nu, o=None):
    """Von Mises stress (plane strain, neo-Hookean) at the order-6 quadrature points of the P2 mesh for the physical
    displacement u; NaN where J <= 0. Returns (vm, number of inverted quadrature points, fe_ops)."""
    from omar_pfem.verification_agent.materials2d import Material
    from omar_pfem.verification_agent.no_zoo import fe_ops
    o = o or fe_ops(x, e)
    gx, gy = o["Gx"] @ u, o["Gy"] @ u
    F = np.array([[1 + gx[:, 0], gy[:, 0]], [gx[:, 1], 1 + gy[:, 1]]])
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    ok = J > 0
    vm = np.full(len(J), np.nan)
    vm[ok] = Material("neo_hookean", E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))).von_mises(F[:, :, ok])
    return vm, int((~ok).sum()), o


def probe(out=None, gg_out=None, src=None, dst=None, classes=PROBE, log=print):
    """LOCAL, after the fetch: the locally solved probe samples of round_gg_posthoc (src, NB reference level) predicted
    by GG and GGH, zero-shot and fine-tuned (CPU). L2 and H1 (round_gg.fe_err) and the von Mises error; predictions in
    dst/<class>_<j>.npz, numbers in dst/probe.json. Checks: the sample rebuilt from the stored parameters gives the
    stored scaled reference, and the GG zero-shot prediction reproduces the stored post-hoc one."""
    import glob
    import torch
    from omar_pfem.verification_agent import no_zoo as NZ
    out, gg_out = out or OUT, gg_out or G.OUT
    src = src or os.path.join(HERE, "gg_posthoc")
    dst = dst or PROBE_OUT
    os.makedirs(dst, exist_ok=True)
    paths = {"gg_zeroshot": lambda c: os.path.join(gg_out, "pretrained_model.pt"),
             "ggh_zeroshot": lambda c: os.path.join(out, "pretrained_model.pt"),
             "gg_finetune": lambda c: os.path.join(out, "models", f"gg_finetune_{c}.pt"),
             "ggh_finetune": lambda c: os.path.join(out, "models", f"ggh_finetune_{c}.pt")}
    rows = []
    for c in classes:
        files = sorted(glob.glob(os.path.join(src, f"{c}_*.npz")))
        if not files:
            raise SystemExit(f"STOP: no probe samples of {c} in {src}")
        models = {}
        for k, f in paths.items():
            m = G._model("cpu", 0)
            m.load_state_dict(torch.load(f(c), map_location="cpu"))
            m.eval()
            models[k] = m
        for f in files:
            Z = np.load(f)
            x, e, us, prm = Z["x"], Z["e"], float(Z["us"]), Z["params"]
            s = G.sample(c, prm, x, e, Z["u"] * us)
            if abs(s["us"] - us) > 1e-12 * us or np.abs(s["u"] - Z["u"]).max() > 1e-9 * np.abs(Z["u"]).max():
                raise SystemExit(f"STOP: {f}: the sample rebuilt from its parameters differs from the stored one")
            d = G._desc(c, prm)
            vm_ref, inv_ref, o = von_mises(x, e, s["u"] * us, float(d["E"]), float(d["nu"]))
            w = o["w"]
            row = {"file": os.path.basename(f), "class": c, "nodes": len(x), "inverted_qp_reference": inv_ref}
            preds = {}
            with torch.no_grad():
                for k, m in models.items():
                    b = NZ.make_batch([s], "transolver_film", "cpu")
                    pr = NZ.split_out(m(b), b, "transolver_film")[0].numpy().astype(np.float64)
                    preds[k] = pr
                    l2, h1 = G.fe_err(pr, s)
                    vm, inv, _ = von_mises(x, e, pr * us, float(d["E"]), float(d["nu"]), o)
                    good = np.isfinite(vm) & np.isfinite(vm_ref)
                    row[k] = {"rel_L2": l2, "rel_H1": h1, "inverted_qp": inv,
                              "rel_vm_L1": float((np.abs(vm - vm_ref)[good] * w[good]).sum() / (vm_ref[good] * w[good]).sum()),
                              "vm_max_err_over_max_ref": float(np.abs(vm - vm_ref)[good].max() / vm_ref[good].max())}
            dz = np.abs(preds["gg_zeroshot"] - Z["pred"]).max() / np.abs(Z["pred"]).max()
            row["gg_zeroshot_vs_posthoc_max_rel_diff"] = float(dz)
            if dz > PROBE_TOL:
                raise SystemExit(f"STOP: {f}: GG zero-shot prediction differs from the stored post-hoc one by {dz:.1e}")
            np.savez_compressed(os.path.join(dst, os.path.basename(f)), x=x, e=e, u=s["u"], us=us, E=float(d["E"]),
                                nu=float(d["nu"]), **preds)
            rows.append(row)
            log(f"{row['file']}: " + ", ".join(f"{k} L2 {row[k]['rel_L2']:.2e} H1 {row[k]['rel_H1']:.2e} "
                                               f"vm {row[k]['rel_vm_L1']:.2e}" for k in paths))
    keys = list(paths)
    summ = {k: {q: float(np.median([r[k][q] for r in rows])) for q in ("rel_L2", "rel_H1", "rel_vm_L1")} for k in keys}
    G._dump(os.path.join(dst, "probe.json"), {"post_hoc_of_preregistered_stage": False, "rows": rows,
                                              "median": summ, "classes": list(classes)})
    log("probe medians: " + "; ".join(f"{k} H1 {summ[k]['rel_H1']:.2e} vm {summ[k]['rel_vm_L1']:.2e}" for k in keys))


def score(log=print, runs=None, out_json=None):
    """Hypotheses GGH1-GGH5 of ggh_preregistration.json against round GG's stored results (same classes, samples,
    budgets); GGH5 uses the held-out classes that have a round-NB result when scored (recorded)."""
    runs = runs or OUT
    tc, hc, sc = G.class_lists()
    stages = (("seen", sc), ("zeroshot", hc), ("finetune", hc), ("scratch", hc))
    J = lambda d, st, c: json.load(open(os.path.join(d, st, f"{c}.json")))
    for d in (runs, G.OUT):
        missing = [(st, c) for st, cl in stages for c in cl if not os.path.exists(os.path.join(d, st, f"{c}.json"))]
        if missing:
            raise SystemExit(f"STOP: {len(missing)} stage results missing in {d}")
    miss = [c for c in PROBE if not os.path.exists(os.path.join(runs, "gg_finetune", f"{c}.json"))]
    if miss:
        raise SystemExit(f"STOP: probe stage missing for {miss}")
    pre_ggh, pre_gg = (json.load(open(os.path.join(d, "pretrain.json"))) for d in (runs, G.OUT))
    if pre_ggh["n_samples"] != pre_gg["n_samples"] or pre_ggh["epochs"] != pre_gg["epochs"] or pre_ggh["cfg"] != pre_gg["cfg"]:
        raise SystemExit("STOP: GGH pretraining differs from GG's in samples, epochs or configuration")
    med = lambda v: float(np.median(v))
    res = {}
    for name, d in (("ggh", runs), ("gg", G.OUT)):
        res[name] = {st: {"median_rel_L2": med([J(d, st, c)["mean_rel_L2"] for c in cl]),
                          "median_rel_H1": med([J(d, st, c)["mean_rel_H1"] for c in cl])} for st, cl in stages}
        for st in ("finetune", "scratch"):
            res[name][st]["median_train_seconds"] = med([J(d, st, c)["train_seconds"] for c in hc])
    nbf = lambda c: os.path.join(HERE, "nb_runs", "final", c, "transolver_film_n100.json")
    have = [c for c in hc if os.path.exists(nbf(c))]
    nb_h1 = {c: json.load(open(nbf(c)))["other_meshes"]["test200"]["mean_rel_H1"] for c in have}
    fh = {c: J(runs, "finetune", c) for c in hc}
    summ = {"stages": res, "n_held_with_nb": len(have),
            "finetune_beats_scratch_share": float(np.mean([fh[c]["mean_rel_L2"] < J(runs, "scratch", c)["mean_rel_L2"]
                                                           for c in hc])),
            "finetune_h1_lower_than_gg_share": float(np.mean([fh[c]["mean_rel_H1"] < J(G.OUT, "finetune", c)["mean_rel_H1"]
                                                              for c in hc])),
            "finetune_l2_lower_than_gg_share": float(np.mean([fh[c]["mean_rel_L2"] < J(G.OUT, "finetune", c)["mean_rel_L2"]
                                                              for c in hc])),
            "nb_film_n100_median_rel_H1_held": med(list(nb_h1.values())) if have else None,
            "ggh_finetune_median_rel_H1_on_nb_classes": med([fh[c]["mean_rel_H1"] for c in have]) if have else None,
            "pretrain_seconds": {"ggh": pre_ggh["train_seconds"], "gg": pre_gg["train_seconds"],
                                 "ggh_host": pre_ggh["host"], "gg_host": pre_gg["host"]},
            "peak_gpu_mb": {"ggh": pre_ggh["peak_gpu_mb"], "gg": pre_gg["peak_gpu_mb"]},
            "probe_gg_finetune_repro_rel_diff_L2": {c: J(runs, "gg_finetune", c)["repro_rel_diff_L2"] for c in PROBE}}
    a, b = res["ggh"], res["gg"]
    v = {"GGH1": a["finetune"]["median_rel_H1"] <= 0.5 * b["finetune"]["median_rel_H1"],
         "GGH2": a["zeroshot"]["median_rel_H1"] <= 0.5 * b["zeroshot"]["median_rel_H1"],
         "GGH3": a["finetune"]["median_rel_L2"] <= 1.2 * b["finetune"]["median_rel_L2"],
         "GGH4": summ["finetune_beats_scratch_share"] >= 0.7,
         "GGH5": bool(have) and summ["ggh_finetune_median_rel_H1_on_nb_classes"] > 5 * summ["nb_film_n100_median_rel_H1_held"]}
    pre = json.load(open(os.path.join(HERE, "ggh_preregistration.json")))
    H = pre["hypotheses"]
    if set(H) != set(v):
        raise SystemExit(f"STOP: hypotheses of the pre-registration {sorted(H)} differ from the scored ones")
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "interim": len(have) < len(hc), "summary": summ,
           "hypotheses": hyp}
    json.dump(out, open(out_json or os.path.join(HERE, "ggh_score.json"), "w"), indent=1, default=float)
    log("GGH: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items())
        + (f" (GGH5 on {len(have)} of {len(hc)} held-out classes with an NB result)" if len(have) < len(hc) else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("precheck", "run", "smoke", "score", "probe"))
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
    elif a.cmd == "probe":
        probe()
    else:
        score()


if __name__ == "__main__":
    main(sys.argv[1:])
