"""The agent finds established benchmarks itself and decides whether it can carry them through
(27 Nov; pre-registered in benchmark_search_preregistration.json).

For each candidate: requirements by the LLM (autonomous decision), capability assessment by
code (predefined procedure, capabilities.assess); feasible 2D candidates are carried through by
autonomous.run; infeasible ones are reported with the missing capabilities, which are NOT
implemented.

    python -m omar_pfem.verification_agent.benchmark_search --budget-usd 2.5
"""
import argparse
import collections
import datetime
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "benchmark_search_runs")
QUERIES = [  # 3D hyperelastic with curved geometry / stress concentration first (the challenge)
    ("3D hyperelastic", 'abs:hyperelastic AND abs:"three-dimensional" AND abs:benchmark',
     "three-dimensional hyperelastic benchmark hole cylinder torsion"),
    ("3D hyperelastic", 'abs:"neo-Hookean" AND abs:"stress concentration"',
     "neo-Hookean stress concentration hole notch three-dimensional"),
    ("3D hyperelastic", 'abs:hyperelastic AND abs:"finite element" AND abs:cylinder AND abs:"numerical examples"',
     "hyperelastic cylinder hole numerical example"),
    ("2D established", 'abs:"benchmark" AND abs:"plane strain" AND abs:elasticity AND abs:"finite element"',
     "benchmark plane strain plate hole Cook membrane L-shaped"),
    ("2D established", 'abs:"Cook" AND abs:"membrane" AND abs:"finite element"',
     "Cook's membrane"),
]


def run(backend_name="claude-cli", budget_usd=2.5, per_query=12, assess_top=3, max_carry=2,
        log=print):
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    made = []
    orig = llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"started": stamp, "candidates": [], "carried": []}
    seen = set()
    try:
        for group, q, hint in QUERIES:
            try:
                found = LS.arxiv(q, per_query)
            except Exception as e:
                log(f"[bench] query failed {q!r}: {e!s:.100}")
                continue
            ok = [c for c in found if LS.code_screen(c)[0] and c["id"] not in seen]
            log(f"[bench] {group}: {q!r}: {len(found)} found, {len(ok)} pass the abstract screen")
            ranked = []
            for c in ok:
                seen.add(c["id"])
                try:
                    pdf = LS.download(c["id"], os.path.join(HERE, "literature_search_runs", "papers"))
                    text = extract_text(pdf)
                    passage, where = select_passage(text, hint)
                    ranked.append((len([w for w in hint.split() if w.lower() in passage.lower()]),
                                   c, pdf, passage, where))
                except Exception as e:
                    log(f"[bench] {c['id']}: not readable ({e!s:.80})")
            ranked.sort(key=lambda t: -t[0])
            for _, c, pdf, passage, where in ranked[:assess_top]:
                if cost() >= budget_usd:
                    break
                req = CAP.requirements(backend, passage, hint)
                a = CAP.assess(req)
                row = {"group": group, "id": c["id"], "title": c["title"], "passage_at": where,
                       "requirements": req, "assessment": a}
                rec["candidates"].append(row)
                log(f"[bench] {c['id']} ({req['example'][:60]}): {a['decision']}"
                    + ("" if a["feasible"] else ": " + "; ".join(m["need"] for m in a["missing"])))
                if a["feasible"] and req["size"].get("dimension", 2) == 2 and \
                        len(rec["carried"]) < max_carry and cost() < budget_usd:
                    res = autonomous.run(pdf=pdf, hint=req["example"], backend_name=backend_name,
                                         budget_minutes=20.0, max_experiments=4,
                                         chosen_by="the benchmark search (code + LLM requirements)")
                    rec["carried"].append({"id": c["id"], "example": req["example"],
                                           "final": res.get("final"),
                                           "run_dir": os.path.join("autonomous_runs", c["id"])})
                    log(f"[bench] carried {c['id']}: final {res.get('final')}")
    finally:
        llm_roles.make_backend = orig
        gaps = collections.Counter(m["need"] for r in rec["candidates"]
                                   for m in r["assessment"]["missing"])
        rec["missing_capabilities_ranked"] = gaps.most_common()
        rec["llm_cost_usd"] = cost()
        os.makedirs(OUT, exist_ok=True)
        json.dump(rec, open(os.path.join(OUT, f"{stamp}.json"), "w"), indent=1, default=str)
        log(f"[bench] {len(rec['candidates'])} assessed, {len(rec['carried'])} carried through; "
            f"gaps {gaps.most_common(5)}; LLM cost USD {cost():.2f}")
    return rec


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="claude-cli")
    ap.add_argument("--budget-usd", type=float, default=2.5)
    a = ap.parse_args()
    run(a.backend, a.budget_usd)


def reassess(run_file, backend_name="claude-cli", budget_usd=1.9, max_carry=2, log=print):
    """POST HOC v2 assessment of the same candidates (same passages), then carry the feasible
    2D cases through. Labelled post hoc; the first run's score stands."""
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    first = json.load(open(run_file))
    made = []
    orig = llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    hints = {g: h for g, _, h in QUERIES}
    rec = {"post_hoc": True, "first_run": os.path.basename(run_file), "candidates": [], "carried": []}
    try:
        for c in first["candidates"]:
            if cost() >= budget_usd:
                break
            pdf = LS.download(c["id"], os.path.join(HERE, "literature_search_runs", "papers"))
            hint = next(h for g, _, h in QUERIES if g == c["group"] and
                        select_passage(extract_text(pdf), h)[1] == c["passage_at"]) \
                if any(g == c["group"] for g, _, _ in QUERIES) else hints[c["group"]]
            passage, _ = select_passage(extract_text(pdf), hint)
            req = CAP.requirements_v2(backend, passage, hint)
            a = CAP.assess_v2(req)
            rec["candidates"].append({"id": c["id"], "group": c["group"], "requirements": req,
                                      "assessment": a})
            log(f"[bench v2] {c['id']}: {a['decision']}")
            dim = req["size"].get("dimension") or 2
            if a["feasible"] and dim == 2 and len(rec["carried"]) < max_carry and cost() < budget_usd:
                res = autonomous.run(pdf=pdf, hint=a["feasible_cases"][0], backend_name=backend_name,
                                     budget_minutes=20.0, max_experiments=4,
                                     chosen_by="the benchmark search v2 (code + LLM requirements)")
                rec["carried"].append({"id": c["id"], "case": a["feasible_cases"][0],
                                       "final": res.get("final")})
                log(f"[bench v2] carried {c['id']}: final {res.get('final')}")
    finally:
        llm_roles.make_backend = orig
        gaps = collections.Counter(m["need"] for r in rec["candidates"] for cs in r["assessment"]["cases"]
                                   for m in cs["missing"])
        rec["missing_capabilities_ranked"] = gaps.most_common()
        rec["llm_cost_usd"] = cost()
        json.dump(rec, open(run_file.replace(".json", "_v2_posthoc.json"), "w"), indent=1, default=str)
        log(f"[bench v2] {len(rec['candidates'])} reassessed, {len(rec['carried'])} carried; gaps "
            f"{gaps.most_common(6)}; LLM cost USD {cost():.2f}")
    return rec


QUERIES_R5 = [
    ("2D established", 'abs:"plate with a hole" AND abs:elasticity', "plate circular hole tension Kirsch"),
    ("2D established", 'abs:"Cook\'s membrane" AND abs:"linear elastic"', "Cook's membrane"),
    ("2D established", 'abs:"L-shaped domain" AND abs:"linear elasticity"', "L-shaped domain"),
    ("2D established", 'abs:"cantilever" AND abs:"plane stress" AND abs:"finite element"', "cantilever beam plane stress"),
    ("3D hyperelastic", 'abs:"neo-Hookean" AND abs:"finite element" AND abs:"three-dimensional"',
     "neo-Hookean three-dimensional block hole"),
]


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower().replace("$", "")).strip()[:80]


def previously_seen_titles():
    """27 Nov (after round 6 read the journal version of arXiv 1911.08728 under an OpenAlex id):
    duplicates are also recognised by their normalised title."""
    out = set()
    for d in (os.path.join(HERE, "literature_search_runs"), OUT):
        if os.path.isdir(d):
            for g in os.listdir(d):
                if g.endswith(".json") and g != "seen.json":
                    r = json.load(open(os.path.join(d, g)))
                    for key in ("candidates", "read"):
                        for c in r.get(key, []):
                            if isinstance(c, dict) and c.get("title"):
                                out.add(norm_title(c["title"]))
    return out


def previously_seen():
    ids = set()
    f = os.path.join(HERE, "literature_search_runs", "seen.json")
    if os.path.exists(f):
        ids |= set(json.load(open(f)))
    for d in (os.path.join(HERE, "literature_search_runs"), OUT):
        if os.path.isdir(d):
            for g in os.listdir(d):
                if g.endswith(".json") and g != "seen.json":
                    r = json.load(open(os.path.join(d, g)))
                    ids |= {c["id"] for c in r.get("candidates", []) if isinstance(c, dict) and "id" in c}
                    ids |= {c["id"] for c in r.get("read", []) if isinstance(c, dict) and "id" in c}
    ids |= {d for d in os.listdir(os.path.join(HERE, "autonomous_runs")) if re.match(r"\d{4}\.\d{4,5}$", d)}
    return ids


def run_r5(backend_name="claude-cli", budget_usd=2.0, per_query=10, assess_top=3, max_carry=2,
           log=print):
    """Round 5 (pre-registered): only papers never seen before count; v2 assessment."""
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    made, orig = [], llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    seen = previously_seen()
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"round": 5, "started": stamp, "excluded_previously_seen": len(seen), "candidates": [],
           "carried": []}
    try:
        for group, q, hint in QUERIES_R5:
            try:
                found = LS.arxiv(q, per_query)
            except Exception as e:
                log(f"[r5] query failed {q!r}: {e!s:.100}")
                continue
            new = [c for c in found if c["id"] not in seen and LS.code_screen(c)[0]]
            log(f"[r5] {q!r}: {len(found)} found, {len(new)} new and pass the abstract screen")
            ranked = []
            for c in new:
                seen.add(c["id"])
                try:
                    pdf = LS.download(c["id"], os.path.join(HERE, "literature_search_runs", "papers"))
                    passage, where = select_passage(extract_text(pdf), hint)
                    ranked.append((sum(w.lower() in passage.lower() for w in hint.split()), c, pdf,
                                   passage, where))
                except Exception as e:
                    log(f"[r5] {c['id']}: not readable ({e!s:.80})")
            ranked.sort(key=lambda t: -t[0])
            for _, c, pdf, passage, where in ranked[:assess_top]:
                if cost() >= budget_usd:
                    break
                req = CAP.requirements_v2(backend, passage, hint)
                a = CAP.assess_v2(req)
                rec["candidates"].append({"group": group, "id": c["id"], "title": c["title"],
                                          "requirements": req, "assessment": a})
                log(f"[r5] {c['id']}: {a['decision']}")
                dim = req["size"].get("dimension") or 2
                if a["feasible"] and dim == 2 and len(rec["carried"]) < max_carry and cost() < budget_usd:
                    res = autonomous.run(pdf=pdf, hint=a["feasible_cases"][0], backend_name=backend_name,
                                         budget_minutes=20.0, max_experiments=4,
                                         chosen_by="search round 5 (code + LLM requirements)")
                    refused = next((s["detail"] for s in json.load(open(os.path.join(
                        HERE, "autonomous_runs", c["id"], "run.json")))["steps"]
                        if s["status"] == "unsupported"), None) if os.path.exists(os.path.join(
                            HERE, "autonomous_runs", c["id"], "run.json")) else None
                    rec["carried"].append({"id": c["id"], "case": a["feasible_cases"][0],
                                           "final": res.get("final"), "refused": refused})
                    log(f"[r5] carried {c['id']}: final {res.get('final')} refused {refused}")
    finally:
        llm_roles.make_backend = orig
        rec["llm_cost_usd"] = cost()
        os.makedirs(OUT, exist_ok=True)
        json.dump(rec, open(os.path.join(OUT, f"round5_{stamp}.json"), "w"), indent=1, default=str)
        log(f"[r5] {len(rec['candidates'])} assessed, {len(rec['carried'])} carried; "
            f"LLM cost USD {cost():.2f}")
    return rec


QUERIES_R6 = [
    ("2D established", "benchmark problems solid mechanics finite element", "benchmark Cook's membrane plate hole"),
    ("2D established", "Cook's membrane linear elasticity finite element", "Cook's membrane"),
    ("2D established", "plate with a circular hole linear elasticity finite element convergence", "plate circular hole tension"),
    ("2D established", "L-shaped domain linear elasticity corner singularity finite element", "L-shaped domain re-entrant corner"),
    ("3D hyperelastic", "neo-Hookean three-dimensional benchmark finite element", "neo-Hookean three-dimensional benchmark"),
]


def run_r6(backend_name="claude-cli", budget_usd=1.5, per_query=10, assess_top=2, max_carry=2,
           log=print):
    """Round 6 (pre-registered): OpenAlex open-access works, unseen only, v2 assessment."""
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    made, orig = [], llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    seen = previously_seen()
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"round": 6, "source": "OpenAlex", "started": stamp, "candidates": [], "carried": [],
           "unreadable": []}
    try:
        for group, q, hint in QUERIES_R6:
            try:
                found = LS.openalex(q, per_query)
            except Exception as e:
                log(f"[r6] query failed {q!r}: {e!s:.100}")
                continue
            titles = previously_seen_titles()
            new = [c for c in found if c["id"] not in seen and norm_title(c["title"]) not in titles
                   and LS.code_screen(c)[0]]
            log(f"[r6] {q!r}: {len(found)} with a PDF link, {len(new)} new and pass the abstract screen")
            ranked = []
            for c in new:
                seen.add(c["id"])
                try:
                    pdf = LS.download_url(c["id"], c["pdf_url"],
                                          os.path.join(HERE, "literature_search_runs", "papers"))
                    passage, where = select_passage(extract_text(pdf), hint)
                    ranked.append((sum(w.lower() in passage.lower() for w in hint.split()), c, pdf,
                                   passage, where))
                except Exception as e:
                    rec["unreadable"].append({"id": c["id"], "reason": f"{e!s:.80}"})
            ranked.sort(key=lambda t: -t[0])
            for _, c, pdf, passage, where in ranked[:assess_top]:
                if cost() >= budget_usd:
                    break
                req = CAP.requirements_v2(backend, passage, hint)
                a = CAP.assess_v2(req)
                rec["candidates"].append({"group": group, "id": c["id"], "title": c["title"],
                                          "doi": c.get("doi"), "requirements": req, "assessment": a})
                log(f"[r6] {c['id']} {c['title'][:60]!r}: {a['decision']}")
                dim = req["size"].get("dimension") or 2
                # 27 Nov (after round 7): a case whose missing information concerns the material,
                # the loads or the supports is refused by the definition step anyway; not carried
                case = next((x for x in a["cases"] if x["case"] == (a["feasible_cases"] or [None])[0]), {})
                blocking = [m for m in case.get("missing_information", [])
                            if re.search(r"material|modulus|poisson|load|traction|pressure|support|"
                                         r"boundary condition|clamp", m.lower())]
                if blocking:
                    log(f"[r6] {c['id']}: feasible but not carried: missing {blocking[:2]}")
                    rec.setdefault("not_carried_missing_information", []).append(
                        {"id": c["id"], "missing": blocking})
                elif a["feasible"] and dim == 2 and len(rec["carried"]) < max_carry and cost() < budget_usd:
                    res = autonomous.run(pdf=pdf, hint=a["feasible_cases"][0], backend_name=backend_name,
                                         budget_minutes=20.0, max_experiments=4,
                                         chosen_by="search round 6 (OpenAlex, code + LLM requirements)")
                    rf = os.path.join(HERE, "autonomous_runs", c["id"], "run.json")
                    refused = next((s["detail"] for s in json.load(open(rf))["steps"]
                                    if s["status"] == "unsupported"), None) if os.path.exists(rf) else None
                    rec["carried"].append({"id": c["id"], "case": a["feasible_cases"][0],
                                           "final": res.get("final"), "refused": refused})
                    log(f"[r6] carried {c['id']}: final {res.get('final')} refused {refused}")
    finally:
        llm_roles.make_backend = orig
        rec["llm_cost_usd"] = cost()
        os.makedirs(OUT, exist_ok=True)
        json.dump(rec, open(os.path.join(OUT, f"round6_{stamp}.json"), "w"), indent=1, default=str)
        log(f"[r6] {len(rec['candidates'])} assessed, {len(rec['carried'])} carried, "
            f"{len(rec['unreadable'])} unreadable; LLM cost USD {cost():.2f}")
    return rec


# ------------------------------------------------------------------ round 8 (28 Nov) --------
# Change from round 7 (decided before this round, from round 7's result and a free probe that
# used no LLM): every open-access link of a work is tried, not only the best one, and arXiv is
# searched as well. The assessment, the carry rule and the definition step are unchanged.
QUERIES_R8 = [
    ("openalex", "Cook's membrane finite element", "Cook's membrane"),
    ("openalex", "neo-Hookean Cook's membrane", "Cook's membrane neo-Hookean"),
    ("openalex", "plate with a circular hole finite element elasticity", "plate circular hole tension"),
    ("openalex", "L-shaped domain elasticity finite element", "L-shaped domain re-entrant corner"),
    ("openalex", "perforated plate tension finite element benchmark", "plate hole tension"),
    ("arxiv", 'all:"Cook\'s membrane"', "Cook's membrane"),
]


def run_r8(backend_name="claude-cli", budget_usd=3.0, per_query=25, assess_top=3, max_carry=2,
           log=print):
    """Round 8 (pre-registered in search_round8_preregistration.json)."""
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    made, orig = [], llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    seen = previously_seen()
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"round": 8, "source": "OpenAlex (all open-access links) + arXiv", "started": stamp,
           "candidates": [], "carried": [], "unreadable": [], "readable": []}
    papers = os.path.join(HERE, "literature_search_runs", "papers")
    try:
        for source, q, hint in QUERIES_R8:
            try:
                found = LS.openalex_all(q, per_query) if source == "openalex" else LS.arxiv(q, per_query)
            except Exception as e:
                log(f"[r8] query failed {q!r}: {e!s:.100}")
                continue
            titles = previously_seen_titles() | {norm_title(c["title"]) for c in rec["readable"]}
            new = [c for c in found if c["id"] not in seen and norm_title(c["title"]) not in titles
                   and LS.code_screen(c)[0]]
            ranked = []
            for c in new:
                seen.add(c["id"])
                try:
                    if source == "openalex":
                        pdf, used = LS.download_any(c["id"], c["pdf_urls"], papers)
                    else:
                        pdf, used = LS.download(c["id"], papers), f"https://arxiv.org/pdf/{c['id']}"
                    passage, where = select_passage(extract_text(pdf), hint)
                    rec["readable"].append({"id": c["id"], "title": c["title"], "link": used})
                    ranked.append((sum(w.lower() in passage.lower() for w in hint.split()), c, pdf,
                                   passage, where))
                except Exception as e:
                    rec["unreadable"].append({"id": c["id"], "title": c["title"], "reason": f"{e!s:.120}"})
            log(f"[r8] {q!r}: {len(found)} found, {len(new)} unseen and pass the screen, "
                f"{len(ranked)} readable")
            ranked.sort(key=lambda t: -t[0])
            for _, c, pdf, passage, where in ranked[:assess_top]:
                if cost() >= budget_usd:
                    break
                req = CAP.requirements_v2(backend, passage, hint)
                a = CAP.assess_v2(req)
                rec["candidates"].append({"query": q, "id": c["id"], "title": c["title"],
                                          "doi": c.get("doi"), "requirements": req, "assessment": a})
                log(f"[r8] {c['id']} {c['title'][:60]!r}: {a['decision']}")
                dim = req["size"].get("dimension") or 2
                case = next((x for x in a["cases"] if x["case"] == (a["feasible_cases"] or [None])[0]), {})
                blocking = [m for m in case.get("missing_information", [])
                            if re.search(r"material|modulus|poisson|load|traction|pressure|support|"
                                         r"boundary condition|clamp", m.lower())]
                if a["feasible"] and blocking:
                    log(f"[r8] {c['id']}: feasible but not carried: missing {blocking[:2]}")
                    rec.setdefault("not_carried_missing_information", []).append(
                        {"id": c["id"], "missing": blocking})
                elif a["feasible"] and dim == 2 and len(rec["carried"]) < max_carry and cost() < budget_usd:
                    res = autonomous.run(pdf=pdf, hint=a["feasible_cases"][0], backend_name=backend_name,
                                         budget_minutes=20.0, max_experiments=4,
                                         chosen_by="search round 8 (OpenAlex all links + arXiv)")
                    rf = os.path.join(HERE, "autonomous_runs", c["id"], "run.json")
                    refused = next((s["detail"] for s in json.load(open(rf))["steps"]
                                    if s["status"] == "unsupported"), None) if os.path.exists(rf) else None
                    rec["carried"].append({"id": c["id"], "case": a["feasible_cases"][0],
                                           "final": res.get("final"), "refused": refused})
                    log(f"[r8] carried {c['id']}: final {res.get('final')} refused {refused}")
    finally:
        llm_roles.make_backend = orig
        rec["llm_cost_usd"] = cost()
        os.makedirs(OUT, exist_ok=True)
        json.dump(rec, open(os.path.join(OUT, f"round8_{stamp}.json"), "w"), indent=1, default=str)
        log(f"[r8] {len(rec['readable'])} readable, {len(rec['candidates'])} assessed, "
            f"{len(rec['carried'])} carried; LLM cost USD {cost():.2f}")
    return rec


# ------------------------------------------------------------------ round 9 (28 Nov) --------
# Changes from round 8 (decided from its result and from a free probe without LLM): OpenAlex
# FULL-TEXT search; a code screen keeps only papers whose text states E and nu (round 8's closest
# case had them only in an image); symbol-font glyphs are cleaned in the passage the assessment
# reads. Assessment v2, the carry rule and the definition step are unchanged.
QUERIES_R9 = [
    ('"Cook\'s membrane"', "Cook's membrane"),
    ('"plate with a circular hole"', "plate circular hole tension"),
    ('"plate with a hole"', "plate hole tension"),
    ('"L-shaped domain" elasticity', "L-shaped domain re-entrant corner"),
]


def run_r9(backend_name="claude-cli", budget_usd=3.0, per_query=50, assess_top=3, max_carry=2,
           log=print):
    """Round 9 (pre-registered in search_round9_preregistration.json)."""
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    made, orig = [], llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    seen = previously_seen()
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"round": 9, "source": "OpenAlex full text (all open-access links)", "started": stamp,
           "candidates": [], "carried": [], "unreadable": 0, "readable": [], "data_screen_pass": []}
    papers = os.path.join(HERE, "literature_search_runs", "papers")
    try:
        for q, hint in QUERIES_R9:
            try:
                found = LS.openalex_fulltext(q, per_query)
            except Exception as e:
                log(f"[r9] query failed {q!r}: {e!s:.100}")
                continue
            titles = previously_seen_titles() | {norm_title(c["title"]) for c in rec["readable"]}
            new = [c for c in found if c["id"] not in seen and norm_title(c["title"]) not in titles]
            ranked = []
            for c in new:
                seen.add(c["id"])
                try:
                    pdf, used = LS.download_any(c["id"], c["pdf_urls"], papers)
                    text = extract_text(pdf)
                except Exception:
                    rec["unreadable"] += 1
                    continue
                rec["readable"].append({"id": c["id"], "title": c["title"], "link": used})
                phrase = q.split('"')[1].lower()
                ok, ev = LS.data_screen(text)
                if not (ok and phrase.replace("'", "'") in LS.clean_glyphs(text).lower()):
                    continue
                rec["data_screen_pass"].append({"id": c["id"], "title": c["title"], **ev})
                passage, where = select_passage(LS.clean_glyphs(text), hint)
                ranked.append((sum(w.lower() in passage.lower() for w in hint.split()), c, pdf,
                               passage, where))
            log(f"[r9] {q!r}: {len(found)} found, {len(new)} unseen, {len(ranked)} state E and nu")
            ranked.sort(key=lambda t: -t[0])
            for _, c, pdf, passage, where in ranked[:assess_top]:
                if cost() >= budget_usd:
                    break
                req = CAP.requirements_v2(backend, passage, hint)
                a = CAP.assess_v2(req)
                rec["candidates"].append({"query": q, "id": c["id"], "title": c["title"],
                                          "doi": c.get("doi"), "requirements": req, "assessment": a})
                log(f"[r9] {c['id']} {c['title'][:60]!r}: {a['decision']}")
                dim = req["size"].get("dimension") or 2
                case = next((x for x in a["cases"] if x["case"] == (a["feasible_cases"] or [None])[0]), {})
                blocking = [m for m in case.get("missing_information", [])
                            if re.search(r"material|modulus|poisson|load|traction|pressure|support|"
                                         r"boundary condition|clamp", m.lower())]
                if a["feasible"] and blocking:
                    log(f"[r9] {c['id']}: feasible but not carried: missing {blocking[:2]}")
                    rec.setdefault("not_carried_missing_information", []).append(
                        {"id": c["id"], "missing": blocking})
                elif a["feasible"] and dim == 2 and len(rec["carried"]) < max_carry and cost() < budget_usd:
                    res = autonomous.run(pdf=pdf, hint=a["feasible_cases"][0], backend_name=backend_name,
                                         budget_minutes=20.0, max_experiments=4,
                                         chosen_by="search round 9 (OpenAlex full text + data screen)")
                    rf = os.path.join(HERE, "autonomous_runs", c["id"], "run.json")
                    refused = next((s["detail"] for s in json.load(open(rf))["steps"]
                                    if s["status"] == "unsupported"), None) if os.path.exists(rf) else None
                    rec["carried"].append({"id": c["id"], "case": a["feasible_cases"][0],
                                           "final": res.get("final"), "refused": refused})
                    log(f"[r9] carried {c['id']}: final {res.get('final')} refused {refused}")
    finally:
        llm_roles.make_backend = orig
        rec["llm_cost_usd"] = cost()
        os.makedirs(OUT, exist_ok=True)
        json.dump(rec, open(os.path.join(OUT, f"round9_{stamp}.json"), "w"), indent=1, default=str)
        log(f"[r9] {len(rec['readable'])} readable, {len(rec['data_screen_pass'])} pass the data "
            f"screen, {len(rec['candidates'])} assessed, {len(rec['carried'])} carried; LLM cost USD {cost():.2f}")
    return rec


# ------------------------------------------------------------------ round 10 (29 Nov) -------
# Changes from round 9, decided from its result before this round (Omar, 29 Nov: "let it find
# another problem and carry it itself, by the rule"):
#   carry rule: every feasible 2D case is carried; the definition step decides on the data (round 9
#     showed the old rule refusing a case the definition step formulated correctly);
#   passage: when the data screen finds E and nu outside the selected passage, those sentences are
#     appended (round 9: OA_W4230910657 had its constants outside the passage);
#   novelty: a carried problem identical to an existing run (same material, plane, domain,
#     supports and loads) is recorded as a duplicate and does not count; the search goes on;
#   pages 1-3 of the OpenAlex full-text results; non-Cook queries first.
QUERIES_R10 = [
    ('"plate with a circular hole"', "plate circular hole tension"),
    ('"plate with a hole"', "plate hole tension"),
    ('"perforated plate" elasticity', "perforated plate hole"),
    ('"L-shaped domain" elasticity', "L-shaped domain re-entrant corner"),
    ('"neo-Hookean" "plate with a hole"', "neo-Hookean plate hole"),
    ('"Cook\'s membrane"', "Cook's membrane"),
]


def problem_key(d):
    """The physics of a description: numbers as rounded floats, empty hole lists dropped."""
    if not d:
        return None

    def norm(x):
        if isinstance(x, bool) or x is None or isinstance(x, str):
            return x
        if isinstance(x, (int, float)):
            return round(float(x), 9)
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items() if not (k == "holes" and not v)}
        return [norm(v) for v in x]
    pick = {k: norm(d.get(k)) for k in ("E", "nu", "plane", "material", "domain", "bcs", "thickness")}
    return json.dumps(pick, sort_keys=True)


def existing_problem_keys(exclude=()):
    keys = {}
    root = os.path.join(HERE, "autonomous_runs")
    for g in os.listdir(root):
        f = os.path.join(root, g, "run.json")
        if g in exclude or not os.path.exists(f):
            continue
        try:
            k = problem_key(json.load(open(f)).get("description"))
        except Exception:
            continue
        if k:
            keys.setdefault(k, g)
    return keys


def _with_data_sentences(text, passage):
    from omar_pfem.verification_agent import literature_search as LS
    t = LS.clean_glyphs(text)
    extra = []
    for rx in (LS._E, LS._NU):
        m = rx.search(t)
        if m and m.group(0) not in passage:
            extra.append(t[max(0, m.start() - 500):m.end() + 500])
    return passage + ("\n\n[sentences of the paper that state the constants]\n" + "\n...\n".join(extra)
                      if extra else "")


def run_r10(backend_name="claude-cli", budget_usd=4.0, per_query=50, pages=3, assess_top=3,
            max_new=1, max_runs=5, log=print):
    """Round 10 (pre-registered in search_round10_preregistration.json)."""
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    made, orig = [], llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    seen = previously_seen()
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"round": 10, "source": "OpenAlex full text, pages 1-3", "started": stamp, "candidates": [],
           "carried": [], "unreadable": 0, "readable": [], "data_screen_pass": [], "duplicates": []}
    papers = os.path.join(HERE, "literature_search_runs", "papers")
    new_ok = lambda: sum(1 for c in rec["carried"] if c.get("new_problem") and c.get("verified"))
    try:
        for q, hint in QUERIES_R10:
            if new_ok() >= max_new or len(rec["carried"]) >= max_runs or cost() >= budget_usd:
                break
            found = []
            for page in range(1, pages + 1):
                try:
                    found += _openalex_page(q, per_query, page)
                except Exception as e:
                    log(f"[r10] query failed {q!r} page {page}: {e!s:.100}")
            titles = previously_seen_titles() | {norm_title(c["title"]) for c in rec["readable"]}
            new = [c for c in found if c["id"] not in seen and norm_title(c["title"]) not in titles]
            ranked = []
            phrase = q.split('"')[1].lower()
            for c in new:
                seen.add(c["id"])
                try:
                    pdf, used = LS.download_any(c["id"], c["pdf_urls"], papers)
                    text = extract_text(pdf)
                except Exception:
                    rec["unreadable"] += 1
                    continue
                rec["readable"].append({"id": c["id"], "title": c["title"], "link": used})
                ok, ev = LS.data_screen(text)
                if not (ok and phrase in LS.clean_glyphs(text).lower()):
                    continue
                rec["data_screen_pass"].append({"id": c["id"], "title": c["title"], **ev})
                passage, where = select_passage(LS.clean_glyphs(text), hint)
                passage = _with_data_sentences(text, passage)
                ranked.append((sum(w.lower() in passage.lower() for w in hint.split()), c, pdf,
                               passage, where))
            log(f"[r10] {q!r}: {len(found)} found, {len(new)} unseen, {len(ranked)} state E and nu")
            ranked.sort(key=lambda t: -t[0])
            for _, c, pdf, passage, where in ranked[:assess_top]:
                if new_ok() >= max_new or len(rec["carried"]) >= max_runs or cost() >= budget_usd:
                    break
                req = CAP.requirements_v2(backend, passage, hint)
                a = CAP.assess_v2(req)
                rec["candidates"].append({"query": q, "id": c["id"], "title": c["title"],
                                          "doi": c.get("doi"), "requirements": req, "assessment": a})
                log(f"[r10] {c['id']} {c['title'][:60]!r}: {a['decision']}")
                dim = req["size"].get("dimension") or 2
                if not (a["feasible"] and dim == 2):
                    continue
                before = existing_problem_keys()
                res = autonomous.run(pdf=pdf, hint=a["feasible_cases"][0], backend_name=backend_name,
                                     budget_minutes=20.0, max_experiments=4,
                                     chosen_by="search round 10 (frozen rule; OpenAlex full text)")
                rf = os.path.join(HERE, "autonomous_runs", c["id"], "run.json")
                run = json.load(open(rf)) if os.path.exists(rf) else {}
                refused = next((s["detail"] for s in run.get("steps", [])
                                if s["status"] == "unsupported"), None)
                key = problem_key(run.get("description"))
                dup = before.get(key) if key else None
                final = res.get("final") or run.get("final") or {}
                ent = {"id": c["id"], "case": a["feasible_cases"][0], "final": final,
                       "refused": refused, "duplicate_of": dup, "new_problem": bool(key and not dup),
                       "verified": bool(final.get("certified")),
                       "human_interventions": len(run.get("human_points", []))}
                rec["carried"].append(ent)
                if dup:
                    rec["duplicates"].append({"id": c["id"], "same_as": dup})
                log(f"[r10] carried {c['id']}: final {final} refused {refused} duplicate_of {dup}")
    finally:
        llm_roles.make_backend = orig
        rec["llm_cost_usd"] = cost()
        os.makedirs(OUT, exist_ok=True)
        json.dump(rec, open(os.path.join(OUT, f"round10_{stamp}.json"), "w"), indent=1, default=str)
        log(f"[r10] {len(rec['readable'])} readable, {len(rec['data_screen_pass'])} pass the data "
            f"screen, {len(rec['candidates'])} assessed, {len(rec['carried'])} carried "
            f"({new_ok()} new with a verified quantity); LLM cost USD {cost():.2f}")
    return rec




# ------------------------------------------------------------------ round 11 (30 Nov) -------
# The 3D problem definition from a paper exists (definition3d.py, extruded sections). This round
# looks for 3D benchmarks with compressible neo-Hookean or linear elastic material and carries the
# first feasible 3D case by the frozen rule of round 10 (the definition step decides on the data).
QUERIES_R11 = [
    ('"Cook\'s membrane" neo-Hookean three-dimensional', "Cook's membrane three-dimensional neo-Hookean"),
    ('"plate with a hole" neo-Hookean three-dimensional', "plate hole three-dimensional neo-Hookean"),
    ('"neo-Hookean" hexahedral benchmark thickness', "neo-Hookean three-dimensional benchmark thickness"),
    ('"Cook\'s membrane" "3D"', "Cook's membrane 3D thickness"),
]


def run_r11(backend_name="claude-cli", budget_usd=4.0, per_query=50, pages=3, assess_top=3,
            max_new=1, max_runs=5, log=print, queries=None, round_no=11):
    """Round 11 (pre-registered in search_round11_preregistration.json): 3D cases only."""
    from omar_pfem.verification_agent import autonomous, capabilities as CAP, llm_roles
    from omar_pfem.verification_agent import literature_search as LS
    from omar_pfem.verification_agent.literature_agent import extract_text
    from omar_pfem.verification_agent.literature_select import select_passage
    made, orig = [], llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    backend = llm_roles.make_backend(backend_name)
    seen = previously_seen()
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"round": round_no, "source": "OpenAlex full text, pages 1-3, 3D cases", "started": stamp, "candidates": [],
           "carried": [], "unreadable": 0, "readable": [], "data_screen_pass": [], "duplicates": []}
    papers = os.path.join(HERE, "literature_search_runs", "papers")
    new_ok = lambda: sum(1 for c in rec["carried"] if c.get("new_problem") and c.get("verified"))
    try:
        for q, hint in (queries or QUERIES_R11):
            if new_ok() >= max_new or len(rec["carried"]) >= max_runs or cost() >= budget_usd:
                break
            found = []
            for page in range(1, pages + 1):
                try:
                    found += _openalex_page(q, per_query, page)
                except Exception as e:
                    log(f"[r{round_no}] query failed {q!r} page {page}: {e!s:.100}")
            titles = previously_seen_titles() | {norm_title(c["title"]) for c in rec["readable"]}
            new = [c for c in found if c["id"] not in seen and norm_title(c["title"]) not in titles]
            ranked = []
            phrase = q.split('"')[1].lower()
            for c in new:
                seen.add(c["id"])
                try:
                    pdf, used = LS.download_any(c["id"], c["pdf_urls"], papers)
                    text = extract_text(pdf)
                except Exception:
                    rec["unreadable"] += 1
                    continue
                rec["readable"].append({"id": c["id"], "title": c["title"], "link": used})
                ok, ev = LS.data_screen(text)
                if not (ok and phrase in LS.clean_glyphs(text).lower()):
                    continue
                rec["data_screen_pass"].append({"id": c["id"], "title": c["title"], **ev})
                passage, where = select_passage(LS.clean_glyphs(text), hint)
                passage = _with_data_sentences(text, passage)
                ranked.append((sum(w.lower() in passage.lower() for w in hint.split()), c, pdf,
                               passage, where))
            log(f"[r{round_no}] {q!r}: {len(found)} found, {len(new)} unseen, {len(ranked)} state E and nu")
            ranked.sort(key=lambda t: -t[0])
            for _, c, pdf, passage, where in ranked[:assess_top]:
                if new_ok() >= max_new or len(rec["carried"]) >= max_runs or cost() >= budget_usd:
                    break
                req = CAP.requirements_v2(backend, passage, hint)
                a = CAP.assess_v2(req)
                rec["candidates"].append({"query": q, "id": c["id"], "title": c["title"],
                                          "doi": c.get("doi"), "requirements": req, "assessment": a})
                log(f"[r{round_no}] {c['id']} {c['title'][:60]!r}: {a['decision']}")
                dim = req["size"].get("dimension") or 2
                if not (a["feasible"] and dim == 3):
                    continue
                before = existing_problem_keys()
                res = autonomous.run(pdf=pdf, hint=a["feasible_cases"][0], backend_name=backend_name,
                                     budget_minutes=20.0, max_experiments=4,
                                     chosen_by=f"search round {round_no} (frozen rule; 3D cases)", dim=3)
                rf = os.path.join(HERE, "autonomous_runs", c["id"], "run.json")
                run = json.load(open(rf)) if os.path.exists(rf) else {}
                refused = next((s["detail"] for s in run.get("steps", [])
                                if s["status"] == "unsupported"), None)
                key = problem_key(run.get("description"))
                dup = before.get(key) if key else None
                final = res.get("final") or run.get("final") or {}
                ent = {"id": c["id"], "case": a["feasible_cases"][0], "final": final,
                       "refused": refused, "duplicate_of": dup, "new_problem": bool(key and not dup),
                       "verified": bool(final.get("certified")),
                       "human_interventions": len(run.get("human_points", []))}
                rec["carried"].append(ent)
                if dup:
                    rec["duplicates"].append({"id": c["id"], "same_as": dup})
                log(f"[r{round_no}] carried {c['id']}: final {final} refused {refused} duplicate_of {dup}")
    finally:
        llm_roles.make_backend = orig
        rec["llm_cost_usd"] = cost()
        os.makedirs(OUT, exist_ok=True)
        json.dump(rec, open(os.path.join(OUT, f"round{round_no}_{stamp}.json"), "w"), indent=1, default=str)
        log(f"[r{round_no}] {len(rec['readable'])} readable, {len(rec['data_screen_pass'])} pass the data "
            f"screen, {len(rec['candidates'])} assessed, {len(rec['carried'])} carried "
            f"({new_ok()} new with a verified quantity); LLM cost USD {cost():.2f}")
    return rec


# 4 Dec (approved by Omar, about USD 1): the general-body (CSG) 3D definition on real papers. Queries
# for 3D benchmarks whose bodies are boxes, cylinders and spheres combined; same rule as round 11.
QUERIES_R12 = [
    ('"cantilever" neo-Hookean three-dimensional', "cantilever three-dimensional neo-Hookean block"),
    ('"block" "cylindrical hole" hyperelastic', "block cylindrical hole hyperelastic three-dimensional"),
    ('"spherical cavity" hyperelastic', "spherical cavity hyperelastic block"),
    ('"plate with a hole" three-dimensional hyperelastic', "plate hole three-dimensional hyperelastic"),
]


def run_r12(backend_name="claude-cli", budget_usd=1.0, log=print):
    """Round 12 (pre-registered in search_round12_preregistration.json): general 3D bodies."""
    return run_r11(backend_name, budget_usd=budget_usd, log=log, queries=QUERIES_R12, round_no=12)


def _openalex_page(query, n, page):
    import urllib.parse
    import urllib.request
    from omar_pfem.verification_agent import literature_search as LS
    url = (f"{LS.OPENALEX}?filter=fulltext.search:{urllib.parse.quote(query)},open_access.is_oa:true"
           f"&per-page={n}&page={page}")
    d = json.load(urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "verification-agent/0.1"}), timeout=60))
    out = []
    for w in d["results"]:
        urls = []
        for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or []):
            u = loc.get("pdf_url")
            if u and u not in urls:
                urls.append(u)
        if urls:
            out.append({"id": "OA_" + w["id"].rsplit("/", 1)[-1], "title": w.get("title") or "",
                        "abstract": "", "pdf_urls": urls, "query": query, "doi": w.get("doi")})
    return out
