"""Generated problem classes for the dataset platform (16 Dec 2026; reply of 5 Dec: "hundreds or thousands
of parametrized problem classes", and point 4: decisions on previously unseen problems).

A class is drawn from a small grammar: a plate W x H clamped at x = 0 and loaded on x = W (tension or
end shear), with 0-2 circular holes and an optional rectangular or V-shaped edge notch. Its four
parameters are a hole-size factor s, a notch-depth factor d (or a second hole factor), Poisson's ratio
and the load magnitude. Specifications are saved in generated_classes.json and registered in
dataset_platform.CLASSES at import, so that spawned worker processes see them too.

    python -m omar_pfem.verification_agent.class_generator draw <n> --seed S       (append n new classes)
    python -m omar_pfem.verification_agent.class_generator generate <class> [--n_test 10]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.join(HERE, "generated_classes.json")


def describe(spec):
    """description(p) of a generated class."""
    W, H = spec["W"], spec["H"]

    def description(p):
        s, d, nu, load = (float(v) for v in p)
        outer = [[0, 0], [W, 0], [W, H], [0, H]]
        n = spec.get("notch")
        if n:
            x0, w, depth = n["x0"], n["w"], n["d0"] * d
            if n["edge"] == "top":
                if n["shape"] == "rect":
                    cut = [[x0 + w, H], [x0 + w, H - depth], [x0 - w, H - depth], [x0 - w, H]]
                else:
                    cut = [[x0 + w, H], [x0, H - depth], [x0 - w, H]]
                outer = [[0, 0], [W, 0], [W, H]] + cut + [[0, H]]
            else:
                if n["shape"] == "rect":
                    cut = [[x0 - w, 0], [x0 - w, depth], [x0 + w, depth], [x0 + w, 0]]
                else:
                    cut = [[x0 - w, 0], [x0, depth], [x0 + w, 0]]
                outer = [[0, 0]] + cut + [[W, 0], [W, H], [0, H]]
        holes = [{"circle": [h["cx"], h["cy"], h["r0"] * s]} for h in spec["holes"]]
        t = [load, 0.0] if spec["load"] == "tension" else [0.0, load]
        return {"name": spec["name"], "material": spec.get("material", "neo_hookean"), "E": 50.0, "nu": nu,
                "plane": "strain",
                "domain": {"outer": outer, "holes": holes},
                "bcs": [{"segment": [[0, 0], [0, H]], "type": "clamped"},
                        {"segment": [[W, 0], [W, H]], "type": "traction", "t": t}],
                "points": {"u_tip": [W, 0, "x" if spec["load"] == "tension" else "y"]}}
    return description


# chosen from a load sweep before any MR/AB class data existed (materials2d_verification.json): at the neo-Hookean
# load box the materials agree to 0.1-0.7%; tension x8 gives 2-8% displacement difference (AB stiffer, MR softer),
# shear (cantilever bending) stays below 1% up to x15 (geometric, not material, nonlinearity), x3 keeps deflections moderate
MATERIAL_LOAD_FACTOR = {"tension": 8.0, "shear": 3.0}


def registered():
    if not os.path.exists(SPEC):
        return {}
    out = {}
    for spec in json.load(open(SPEC)):
        # tension: strains up to a few per cent; end shear: tip deflection of a slender cantilever
        # 4 t W^3 / (E H^2) up to about 0.1 W at E = 50, i.e. t <= 1.25 H^2 / W^2 (class H: 0.05)
        tmax = 1.25 * spec["H"] ** 2 / spec["W"] ** 2
        load_box = (0.3, 1.2) if spec["load"] == "tension" else (0.25 * tmax, tmax)
        f = spec.get("load_factor", 1.0)        # 20 Dec: Mooney-Rivlin / Arruda-Boyce classes at larger strain
        load_box = (load_box[0] * f, load_box[1] * f)
        out[spec["name"]] = {"names": ("s", "d", "nu", "load"),
                             "box": {"s": (0.7, 1.3), "d": (0.6, 1.4), "nu": (0.2, 0.45), "load": load_box},
                             "description": describe(spec), "main": ("s", "load"), "generated": True,
                             "text": json.dumps({k: v for k, v in spec.items() if k != "name"})}
    return out


def draw(n, seed, materials=None):
    """Append n classes drawn from the grammar (geometry checked: holes inside, apart, clear of the
    notch and of the edges at the largest size factor). materials (20 Dec): a list of material names drawn
    uniformly per class; Mooney-Rivlin and Arruda-Boyce classes get MATERIAL_LOAD_FACTOR (larger strains, where
    the materials differ: at the neo-Hookean load box the three agree to about 0.3%). Without materials the
    draw is exactly the earlier one (neo-Hookean, same random stream)."""
    rng = np.random.default_rng(seed)
    mrng = np.random.default_rng(seed + 10_000) if materials else None
    specs = json.load(open(SPEC)) if os.path.exists(SPEC) else []
    k0 = len(specs)
    while len(specs) < k0 + n:
        W, H = float(rng.choice([12, 16, 20, 24])), float(rng.choice([4, 6, 8, 10]))
        spec = {"name": f"X{len(specs) + 1:03d}_generated", "W": W, "H": H,
                "load": str(rng.choice(["tension", "shear"], p=[0.6, 0.4])), "holes": []}
        if rng.random() < 0.6:
            spec["notch"] = {"edge": str(rng.choice(["top", "bottom"])), "shape": str(rng.choice(["rect", "v"])),
                             "x0": float(rng.uniform(0.3, 0.7) * W), "w": float(rng.uniform(0.04, 0.1) * W),
                             "d0": float(rng.uniform(0.15, 0.3) * H)}
        for _ in range(int(rng.choice([0, 1, 2], p=[0.3, 0.45, 0.25]))):
            spec["holes"].append({"cx": float(rng.uniform(0.2, 0.85) * W), "cy": float(rng.uniform(0.3, 0.7) * H),
                                  "r0": float(rng.uniform(0.08, 0.16) * H)})
        if not spec["holes"] and "notch" not in spec:
            continue
        ok = True
        for i, h in enumerate(spec["holes"]):
            r = h["r0"] * 1.3
            if not (r + 0.1 * H < h["cy"] < H - r - 0.1 * H and r + 0.5 < h["cx"] < W - r - 0.5):
                ok = False
            for g in spec["holes"][:i]:
                if np.hypot(h["cx"] - g["cx"], h["cy"] - g["cy"]) < 1.3 * (h["r0"] + g["r0"]) + 0.2 * H:
                    ok = False
            nt = spec.get("notch")
            if nt and abs(h["cx"] - nt["x0"]) < nt["w"] + r + 0.15 * H:
                ok = False
        if ok:
            if materials:
                mat = str(mrng.choice(materials))
                if mat != "neo_hookean":
                    spec["material"] = mat
                    spec["load_factor"] = MATERIAL_LOAD_FACTOR[spec["load"]]
            specs.append(spec)
    json.dump(specs, open(SPEC, "w"), indent=1)
    print("classes:", [s["name"] for s in specs[k0:]])


def generate(cls, n_test=10, log=print):
    """Pilot (reference mesh by the platform's criterion), n_test test samples, full-QoI coarse FEM."""
    import time
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import no_qoi as Q
    out = os.path.join(HERE, "no_runs", cls)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    pf = os.path.join(out, "pilot.json")
    if os.path.exists(pf):
        pil = json.load(open(pf))
    else:
        try:
            pil = P.pilot(cls, log)
        except RuntimeError as e:   # 19 Dec: a pilot point that does not converge -> no verified reference, recorded
            pil = {"reference": None, "error": f"pilot failed: {str(e)[:300]}"}
    json.dump(pil, open(pf, "w"), indent=1)
    if pil["reference"] is None:
        log(f"{cls}: no verified reference ({pil.get('error', 'refinement criterion not met')})")
        return
    if not os.path.exists(os.path.join(out, "test.npz")):
        Ps = P.sample(cls, n_test, 1)
        arr, secs, steps, kept = {}, [], [], []
        for j, p in enumerate(Ps):
            r = P._gen_one((cls, p, pil["reference"]["level"], pil["reference"]["mesh"]))
            if r[0] is None:
                log(f"{cls} test {j} excluded: {r[1]}")
                continue
            x, e, u, sec, st, _ = r
            i = len(kept)
            kept.append(j)
            arr[f"nodes_{i}"], arr[f"elements_{i}"], arr[f"u_{i}"] = x, e, u
            secs.append(sec)
            steps.append(st)
        np.savez_compressed(os.path.join(out, "test.npz"), params=Ps[kept], seconds=np.array(secs),
                            load_steps=np.array(steps), level=pil["reference"]["level"],
                            mesh=pil["reference"]["mesh"], **arr)
        json.dump({"class": cls, "reference": pil["reference"], "n_test": len(kept), "seconds": time.time() - t0,
                   "cpu_seconds_per_sample": float(np.mean(secs)), "fingerprint": P.fingerprint()},
                  open(os.path.join(out, "manifest.json"), "w"), indent=1)
    if not os.path.exists(os.path.join(out, "qoi_fem_coarse.json")):
        Q.fem(cls, log=log)
    log(f"{cls}: done in {time.time() - t0:.0f} s")


def generate_range(first, last, n_test=10, log=print):
    """Round M2 cluster jobs: generate classes X<first>..X<last> and time their coarse FEM on the CPU
    (fem_coarse_cpu.json, scikit-fem + PARDISO, as for every other class); resumable."""
    from omar_pfem.verification_agent import no_platform_models as NM
    for k in range(first, last + 1):
        cls = f"X{k:03d}_generated"
        try:
            generate(cls, n_test, log)
            d = os.path.join(HERE, "no_runs", cls)
            if os.path.exists(os.path.join(d, "test.npz")) and not os.path.exists(os.path.join(d, "fem_coarse_cpu.json")):
                NM.fem_cpu(cls, log=log)
        except Exception as e:                           # noqa: BLE001
            log(f"FAILED {cls}: {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--materials", default=None, help="e.g. mooney_rivlin,arruda_boyce (20 Dec)")
    a = ap.parse_args()
    if a.cmd == "draw":
        draw(int(a.arg), a.seed, a.materials.split(",") if a.materials else None)
    elif a.cmd == "range":                               # e.g. range 17-21
        f_, l_ = (int(x) for x in a.arg.split("-"))
        generate_range(f_, l_, a.n_test)
    else:
        generate(a.arg, a.n_test)
