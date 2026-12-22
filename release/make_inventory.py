"""Inventory of the released verification results: every pre-registration, score and result manifest with its
size and SHA-256, and, for each score, the command that recomputes it from the stored results.

    python release/make_inventory.py          (writes release/inventory.json and release/REPRODUCE_TABLE.md)
"""
import glob
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VA = os.path.join(ROOT, "Practical_Examples", "omar_pfem", "verification_agent")
M = "python -m omar_pfem.verification_agent."
# score file -> command (run from Practical_Examples/)
COMMANDS = {
    "ng_score.json": M + "round_ng score", "nb_score.json": M + "round_nb score", "v4_score.json": M + "round_v4 score",
    "ms_score.json": M + "round_ms score", "ms3_score.json": M + "round_ms3 score",
    "knowledge_k_score.json": M + "knowledge_k_score", "knowledge_m2_score.json": M + "knowledge_score",
    "knowledge_ma_score.json": M + "knowledge_ma_score", "gpu_timing_score.json": M + "gpu_timing_score",
    "kinn_accel_score.json": M + "kinn_accel_score", "no_zoo_score.json": M + "no_zoo_score",
    "no_zoo2_score.json": M + "no_zoo2_score", "no_zoo3d_score.json": M + "no_zoo3d_score",
    "fem_fast_score.json": M + "fem_fast_score", "warp_score.json": M + "warp_score",
    "requirements_v4.json": M + "requirements_v4", "ms_rerun_compare.json": M + "ms_rerun_compare",
}


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    groups = {"preregistrations": "*preregistration*.json", "scores": "*score*.json",
              "other_results": "*_result*.json", "class_specifications": "generated_classes.json"}
    inv = {"root": "Practical_Examples/omar_pfem/verification_agent", "groups": {}}
    for g, pat in groups.items():
        rows = []
        for f in sorted(glob.glob(os.path.join(VA, pat))):
            b = os.path.basename(f)
            rows.append({"file": b, "bytes": os.path.getsize(f), "sha256": sha(f), "command": COMMANDS.get(b)})
        inv["groups"][g] = rows
    man = sorted(glob.glob(os.path.join(VA, "*_runs", "**", "*manifest*.json"), recursive=True) +
                 glob.glob(os.path.join(VA, "no_runs", "*", "*.json")))
    inv["groups"]["data_manifests"] = {"count": len(man), "bytes": int(sum(os.path.getsize(f) for f in man))}
    json.dump(inv, open(os.path.join(ROOT, "release", "inventory.json"), "w"), indent=1)
    lines = ["# Score files and the commands that recompute them", "",
             "Run from `Practical_Examples/` after the stored results are in place.", "",
             "| Score file | Command | SHA-256 (first 12) |", "|---|---|---|"]
    for r in inv["groups"]["scores"]:
        lines.append(f"| {r['file']} | `{r['command'] or 'see the module named in the file'}` | {r['sha256'][:12]} |")
    open(os.path.join(ROOT, "release", "REPRODUCE_TABLE.md"), "w").write("\n".join(lines) + "\n")
    print({g: (len(v) if isinstance(v, list) else v) for g, v in inv["groups"].items()})


if __name__ == "__main__":
    main()
