"""POST HOC analysis of round GG (27 Dec 2026, after the results were seen; not part of the pre-registration).

Question: why is the H1-seminorm error of the pooled GG operator large (median 28-43 % per stage) while its relative L2
error is small (0.4-3 %)? Round NB's per-class Transolver-FiLM on the same classes has H1 / L2 of about 3.5. GG was
trained with a relative L2 loss only (pre-registered); NB used L2 + H1.

probe   solves N samples (dataset_platform.sample(cls, N, 3), the NB reference level and mesh of pilot.json) of three
        held-out classes locally (lowest, median and highest zero-shot error of gg_runs/zeroshot), predicts them with
        gg_runs/pretrained_model.pt (zero-shot), checks round_gg.fe_err against the shared no_zoo.fe_errors and stores
        nodes, elements, reference and prediction in gg_posthoc/<class>_<j>.npz (resumable).
noise   splits the error of each probe sample: (a) as predicted; (b) every midside error replaced by the mean of the
        two vertex errors of its edge (removes midside-only noise); (c) in addition five sweeps of neighbour averaging
        of the vertex errors (removes vertex-level noise). L2 hardly changes; the drop of H1 measures the share of
        node-to-node noise. Also the share of the squared errors in the smallest quarter of the elements (the graded
        corners, which the area-weighted L2 loss hardly sees). Also the stage medians of L2 and H1 against NB on the same classes, and training times.
        Writes gg_posthoc.json.

    python -m omar_pfem.verification_agent.round_gg_posthoc probe
    python -m omar_pfem.verification_agent.round_gg_posthoc noise
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gg_posthoc")
N_PROBE = 3
EDGES = ((3, (0, 1)), (4, (1, 2)), (5, (0, 2)))


def probe_classes():
    from omar_pfem.verification_agent import round_gg as G
    _, held, _ = G.class_lists()
    z = {c: json.load(open(os.path.join(G.OUT, "zeroshot", f"{c}.json")))["mean_rel_L2"] for c in held}
    order = sorted(held, key=z.get)
    return [order[0], order[len(order) // 2], order[-1]], z


def probe(n=N_PROBE, log=print):
    import torch
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import no_zoo as NZ
    from omar_pfem.verification_agent import round_gg as G
    os.makedirs(OUT, exist_ok=True)
    model = G._model("cpu", 0)
    model.load_state_dict(torch.load(os.path.join(G.OUT, "pretrained_model.pt"), map_location="cpu"))
    model.eval()
    classes, z = probe_classes()
    for cls in classes:
        ref = json.load(open(os.path.join(HERE, "no_runs", cls, "pilot.json")))["reference"]
        for j, p in enumerate(P.sample(cls, n, 3)):
            f = os.path.join(OUT, f"{cls}_{j}.npz")
            if os.path.exists(f):
                continue
            t0 = time.time()
            r = P._gen_one((cls, p, ref["level"], ref["mesh"]))
            if r[0] is None:
                log(f"{cls} {j}: solve failed: {r[1]}")
                continue
            x, e, u = r[0], r[1], r[2]
            s = G.sample(cls, p, x, e, u)
            with torch.no_grad():
                b = NZ.make_batch([s], "transolver_film", "cpu")
                pr = NZ.split_out(model(b), b, "transolver_film")[0].numpy().astype(np.float64)
            l2, h1 = G.fe_err(pr, s)
            a, c = NZ.fe_errors(torch.tensor(pr, dtype=torch.float32), {"ops": NZ.fe_ops(x, e), "u": s["u"]}, 1.0, "cpu")
            if abs(float(a) - l2) > 1e-4 * max(l2, 1e-12) + 1e-6 or abs(float(c) - h1) > 1e-4 * max(h1, 1e-12) + 1e-6:
                raise SystemExit(f"STOP: round_gg.fe_err differs from no_zoo.fe_errors on {cls} {j}: "
                                 f"{l2} {h1} vs {float(a)} {float(c)}")
            tmp = f[:-4] + ".tmp.npz"
            np.savez(tmp, x=x, e=e, u=s["u"], pred=pr, us=s["us"], params=p, level=ref["level"],
                     solve_seconds=time.time() - t0, cluster_class_mean_L2=z[cls])
            os.replace(tmp, f)
            log(f"{cls} {j}: L2 {l2:.4f} H1 {h1:.4f} (shared function identical; class mean on the cluster "
                f"{z[cls]:.4f})")


def _errs(d, u, o):
    n = lambda f, M: float(((M @ f) ** 2).sum(1) @ o["w"])
    return (float(np.sqrt(n(d, o["N"]) / n(u, o["N"]))),
            float(np.sqrt((n(d, o["Gx"]) + n(d, o["Gy"])) / (n(u, o["Gx"]) + n(u, o["Gy"])))))


def smoothed(d, e, nodes, sweeps=5):
    """(b) midside error = mean of its edge's vertex errors; (c) plus `sweeps` neighbour averagings of vertex errors."""
    import scipy.sparse as sp
    b = d.copy()
    for k, (i, j) in EDGES:
        b[e[:, k]] = 0.5 * (d[e[:, i]] + d[e[:, j]])
    r = np.r_[e[:, 0], e[:, 1], e[:, 2], e[:, 1], e[:, 2], e[:, 0]]
    c = np.r_[e[:, 1], e[:, 2], e[:, 0], e[:, 0], e[:, 1], e[:, 2]]
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(nodes, nodes))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1.0
    v = b.copy()
    for _ in range(sweeps):
        v = 0.5 * v + 0.5 * (A @ v) / deg[:, None]
    for k, (i, j) in EDGES:
        v[e[:, k]] = 0.5 * (v[e[:, i]] + v[e[:, j]])
    return b, v


def noise(log=print):
    from omar_pfem.verification_agent import no_zoo as NZ
    from omar_pfem.verification_agent import round_gg as G
    classes, _ = probe_classes()
    files = [os.path.join(OUT, f"{c}_{j}.npz") for c in classes for j in range(N_PROBE)]
    miss = [f for f in files if not os.path.exists(f)]
    if miss:
        raise SystemExit(f"STOP: {len(miss)} probe files missing; run probe first")
    rows = []
    for f in files:
        Z = np.load(f)
        x, e, u, pr = Z["x"], Z["e"], Z["u"], Z["pred"]
        o = NZ.fe_ops(x, e)
        d = pr - u
        b, v = smoothed(d, e, len(x))
        (l0, h0), (l1, h1), (l2, h2) = _errs(d, u, o), _errs(b, u, o), _errs(v, u, o)
        nq = o["Gx"].shape[0] // len(e)
        w = o["w"]
        g2 = (((o["Gx"] @ d) ** 2 + (o["Gy"] @ d) ** 2).sum(1) * w).reshape(-1, nq).sum(1)
        q2 = (((o["N"] @ d) ** 2).sum(1) * w).reshape(-1, nq).sum(1)
        area = w.reshape(-1, nq).sum(1)
        small = area <= np.percentile(area, 25)        # the smallest quarter of the elements (graded corners)
        conc = {"area_share": float(area[small].sum() / area.sum()), "H1sq_share": float(g2[small].sum() / g2.sum()),
                "L2sq_share": float(q2[small].sum() / q2.sum()), "max_over_min_area": float(area.max() / area.min())}
        rows.append({"file": os.path.basename(f), "class": os.path.basename(f).rsplit("_", 1)[0], "nodes": len(x),
                     "smallest_quarter_of_elements": conc,
                     "raw": {"rel_L2": l0, "rel_H1": h0}, "midside_removed": {"rel_L2": l1, "rel_H1": h1},
                     "vertex_smoothed": {"rel_L2": l2, "rel_H1": h2},
                     "cluster_class_mean_L2": float(Z["cluster_class_mean_L2"])})
        log(f"{rows[-1]['file']}: raw L2 {l0:.4f} H1 {h0:.4f} | midside removed H1 {h1:.4f} | "
            f"vertex smoothed L2 {l2:.4f} H1 {h2:.4f}")
    # stage medians against NB on the same classes
    _, held, seen = G.class_lists()
    J = lambda st, c: json.load(open(os.path.join(G.OUT, st, f"{c}.json")))
    nbp = lambda c, a: os.path.join(HERE, "nb_runs", "final", c, f"{a}_n100.json")
    have = [c for c in held if os.path.exists(nbp(c, "transolver_film"))]
    havs = [c for c in seen if os.path.exists(nbp(c, "transolver_film"))]
    med = lambda xs: float(np.median(xs))
    stages = {}
    for st, cl in (("seen", seen), ("zeroshot", held), ("finetune", held), ("scratch", held)):
        stages[st] = {"n": len(cl), "median_rel_L2": med([J(st, c)["mean_rel_L2"] for c in cl]),
                      "median_rel_H1": med([J(st, c)["mean_rel_H1"] for c in cl])}
        if st != "seen" and st != "zeroshot":
            stages[st]["median_train_seconds"] = med([J(st, c)["train_seconds"] for c in cl])
    nb = {}
    for a in ("transolver_film", "deeponet"):
        cl = [c for c in held if os.path.exists(nbp(c, a))]
        t = [json.load(open(nbp(c, a))) for c in cl]
        nb[a] = {"n_held_classes": len(cl),
                 "median_rel_L2": med([r["other_meshes"]["test200"]["mean_rel_L2"] for r in t]) if t else None,
                 "median_rel_H1": med([r["other_meshes"]["test200"]["mean_rel_H1"] for r in t]) if t else None,
                 "median_train_seconds": med([r["train_seconds"] for r in t]) if t else None,
                 "loss": "l2h1" if a == "transolver_film" else "see round NB"}
    same = {"classes": len(have),
            "finetune_median_rel_L2": med([J("finetune", c)["mean_rel_L2"] for c in have]) if have else None,
            "zeroshot_median_rel_L2": med([J("zeroshot", c)["mean_rel_L2"] for c in have]) if have else None,
            "finetune_median_rel_H1": med([J("finetune", c)["mean_rel_H1"] for c in have]) if have else None}
    h0 = [r["raw"]["rel_H1"] for r in rows]
    h2 = [r["vertex_smoothed"]["rel_H1"] for r in rows]
    out = {"label": "POST HOC (after the GG results were seen); not a pre-registered test",
           "nb_coverage": {"held_with_nb_film": len(have), "held": len(held), "seen_with_nb_film": len(havs),
                           "seen": len(seen),
                           "note": "GG1, GG3, GG4 use only classes with an NB FiLM n = 100 result; round NB is still "
                                   "running, so these three verdicts are interim until NB is complete"},
           "stages": stages, "nb_same_held_classes": nb, "gg_on_classes_with_nb": same,
           "probe": rows,
           "probe_summary": {"samples": len(rows), "raw_H1_median": med(h0), "smoothed_H1_median": med(h2),
                             "H1_drop_factor_median": med([a / b for a, b in zip(h0, h2)]),
                             "smallest_quarter_H1sq_share_range": [min(r["smallest_quarter_of_elements"]["H1sq_share"]
                                                                       for r in rows),
                                                                   max(r["smallest_quarter_of_elements"]["H1sq_share"]
                                                                       for r in rows)],
                             "smallest_quarter_L2sq_share_max": max(r["smallest_quarter_of_elements"]["L2sq_share"]
                                                                    for r in rows),
                             "smallest_quarter_area_share_max": max(r["smallest_quarter_of_elements"]["area_share"]
                                                                    for r in rows),
                             "L2_change_max_rel": float(max(abs(r["vertex_smoothed"]["rel_L2"] / r["raw"]["rel_L2"] - 1)
                                                            for r in rows))}}
    json.dump(out, open(os.path.join(HERE, "gg_posthoc.json"), "w"), indent=1)
    log(f"probe: H1 median raw {med(h0):.3f} -> smoothed {med(h2):.3f}; NB coverage {len(have)}/{len(held)} held, "
        f"{len(havs)}/{len(seen)} seen")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("probe", "noise", "all"))
    a = ap.parse_args(argv)
    if a.what in ("probe", "all"):
        probe()
    if a.what in ("noise", "all"):
        noise()


if __name__ == "__main__":
    main()
