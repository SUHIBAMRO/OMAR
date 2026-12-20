"""Re-run of the generated classes that got no verified reference, after the solver fix of 21 Dec 2026
(gpu_fem_assessment.solve_skfem_pardiso accepted a load step that had not converged; a diverged but finite field
could then fail the pilot's refinement criterion, or make a pilot point look non-convergent).

For every class of the range whose pilot.json has no reference: the old pilot.json is kept as
pilot_before_fix.json, and the class is generated again with the fixed solver (pilot, test samples, coarse-FEM
QoIs, CPU timing; for Mooney-Rivlin / Arruda-Boyce classes also materials_effect). Classes with a verified
reference are not touched (their pilots compared two converged fields; all their stored samples have J > 0).
The registered criteria are unchanged; results are reported as "after the solver fix".

    python -m omar_pfem.verification_agent.repilot 17-116
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def repilot(first, last, log=print):
    from omar_pfem.verification_agent import class_generator as CG
    from omar_pfem.verification_agent import materials_effect as ME
    from omar_pfem.verification_agent import no_platform_models as NM
    specs = {s["name"]: s for s in json.load(open(CG.SPEC))}
    for k in range(first, last + 1):
        cls = f"X{k:03d}_generated"
        d = os.path.join(HERE, "no_runs", cls)
        pf = os.path.join(d, "pilot.json")
        if not os.path.exists(pf):
            continue
        old = json.load(open(pf))
        if old.get("reference") is not None:
            continue
        if not os.path.exists(os.path.join(d, "pilot_before_fix.json")):
            shutil.copy(pf, os.path.join(d, "pilot_before_fix.json"))
        os.remove(pf)
        try:
            CG.generate(cls, 10, log)
            if os.path.exists(os.path.join(d, "test.npz")) and not os.path.exists(os.path.join(d, "fem_coarse_cpu.json")):
                NM.fem_cpu(cls, log=log)
            if specs[cls].get("material", "neo_hookean") != "neo_hookean":
                ME.material_effect(cls)
        except Exception as e:                           # noqa: BLE001
            log(f"FAILED {cls}: {type(e).__name__}: {str(e)[:200]}")
        new = json.load(open(pf)) if os.path.exists(pf) else {}
        log(f"{cls}: before {old.get('error', 'criterion not met')} -> after "
            f"{new.get('reference') or new.get('error', 'criterion not met')}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    a, b = (int(x) for x in sys.argv[1].split("-"))
    repilot(a, b)
