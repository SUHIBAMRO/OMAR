"""Round M (knowledge_preregistration.json): CPU timing of the generated classes, memory build, the sequential
experiment and the scoring of M1-M5, in that order.

    python -m omar_pfem.verification_agent.knowledge_score            # everything
    python -m omar_pfem.verification_agent.knowledge_score score      # only the scoring of an existing run

Prepared on 18 Dec 2026 before any round-M decision was computed. Two implementation details fixed before the
run so that the code matches the registered protocol (no change of a criterion): the halves of M3 use the
position in the order drawn (classes 1-8 and 9-16), and the CPU seconds of every generated class are measured
(fem_coarse_cpu.json, scikit-fem + PARDISO on the CPU, as for the hand-written classes) so that regret is a
ratio of CPU seconds, not of DOF counts.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def timing(log=print):
    from omar_pfem.verification_agent import no_platform_models as NM
    for c in json.load(open(os.path.join(HERE, "generated_classes.json"))):
        d = os.path.join(HERE, "no_runs", c["name"])
        if os.path.exists(os.path.join(d, "test.npz")) and not os.path.exists(os.path.join(d, "fem_coarse_cpu.json")):
            log(f"CPU timing {c['name']}")
            NM.fem_cpu(c["name"], log=log)


def score():
    E = json.load(open(os.path.join(HERE, "knowledge_experiment_sequential.json")))
    g, fr, de = E["growing"], E["frozen"], E["default"]
    m = {
        "M1_misses": {"growing_miss_rate": g["all"]["miss_rate"], "ok": g["all"]["miss_rate"] <= 0.15},
        "M2_cost": {"growing_mean_regret": g["all"]["mean_regret"], "default_mean_regret": de["all"]["mean_regret"],
                    "ok": (g["all"]["mean_regret"] is not None and g["all"]["mean_regret"] <= 1.5
                           and de["all"]["mean_regret"] is not None and de["all"]["mean_regret"] >= 2)},
        "M3_learning": {"first_half": g["first_half"]["miss_rate"], "second_half": g["second_half"]["miss_rate"],
                        "ok": (g["first_half"]["miss_rate"] is not None and g["second_half"]["miss_rate"] is not None
                               and g["second_half"]["miss_rate"] <= g["first_half"]["miss_rate"])},
        "M4_growing_vs_frozen": {"growing": g["all"]["miss_rate"], "frozen": fr["all"]["miss_rate"],
                                 "ok": g["all"]["miss_rate"] <= fr["all"]["miss_rate"]},
        "M5_default": {"default_miss_rate": de["all"]["miss_rate"], "ok": de["all"]["miss_rate"] >= 0.30},
    }
    for v in m.values():
        v["outcome"] = "TRUE" if v.pop("ok") else "FALSE"
    out = {"n_classes": E["n_classes"], "n_decisions": E["n_decisions"], "excluded": E.get("excluded", {}),
           "registered_decisions": 192, **m}
    json.dump(out, open(os.path.join(HERE, "knowledge_score.json"), "w"), indent=1)
    print(f"{E['n_classes']} classes, {E['n_decisions']} decisions; excluded: {E.get('excluded')}")
    for k, v in m.items():
        print(k, v["outcome"])
    return out


def main():
    from omar_pfem.verification_agent import knowledge as K
    timing()
    K.build()
    K.experiment_sequential()
    return score()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    score() if sys.argv[1:] == ["score"] else main()
