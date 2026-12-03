"""3D problem definition from a paper (30 Nov 2026; reply of 30 Nov, point b: "focus on the automatic
problem formulation from the literature, followed by robust general 3D geometry and meshing. We can
initially retain compressible neo-Hookean elasticity").

Scope: what the 3D solvers already support, EXTRUDED SECTIONS (geometry3d.py): a straight-edged
2D section with circular or polygonal holes, extruded along z to a thickness T, with its own
condition on each side segment and on the two faces z = 0 and z = T; linear elastic or compressible
neo-Hookean. General 3D bodies remain unsupported and are refused with the reason.

The 2D definition step (autonomous.define) is unchanged; this module adds a 3D modeler schema and
prompt, the conversion to the geometry3d description and the same code checks: validation and
construction by geometry3d, the tracing of every number to the paper (now including the
thickness), the refusal of nu > 0.49 by code, and the standard-geometry rule (Cook's membrane).
"""
import copy

from omar_pfem.verification_agent import autonomous as A

_D2 = A.MODELER_SCHEMA["properties"]["description"]

MODELER3D_SCHEMA = copy.deepcopy(A.MODELER_SCHEMA)
_d = MODELER3D_SCHEMA["properties"]["description"]
_d["required"] = ["name", "material", "outer", "holes", "thickness", "E", "nu", "bcs", "faces",
                  "points"]
_d["properties"] = {
    "name": {"type": "string"},
    "material": {"type": "string", "enum": ["linear_elastic", "neo_hookean"]},
    "outer": _D2["properties"]["outer"],
    "holes": _D2["properties"]["holes"],
    "thickness": {"type": "number"},
    "E": {"type": "number"}, "nu": {"type": "number"},
    "bcs": copy.deepcopy(_D2["properties"]["bcs"]),
    "faces": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["face", "type", "t"],
        "properties": {"face": {"type": "string", "enum": ["z0", "z1"]},
                       "type": {"type": "string", "enum": ["free", "symmetry", "clamped", "traction"]},
                       "t": {"type": "array", "items": {"type": "number"}}}}},
    "points": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["name", "x", "y", "z", "component"],
        "properties": {"name": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"},
                       "z": {"type": "number"},
                       "component": {"type": "string", "enum": ["x", "y", "z"]}}}}}
_d["properties"]["bcs"]["items"]["properties"]["type"]["enum"] = ["clamped", "symmetry", "traction"]

MODELER3D_PROMPT = (
    "You are the modeler of a verification framework. Turn the THREE-DIMENSIONAL problem below "
    "into an input description for a 3D finite element pipeline, or say it is not supported. "
    "The pipeline represents only EXTRUDED SECTIONS: a body whose cross-section in the x-y plane "
    "is constant along z, from z = 0 to z = thickness. The section has a straight-edged outer "
    "boundary (`outer`, vertices in order; inclined edges allowed) and circular or polygonal "
    "holes (`holes`, kind='circle' with circle=[cx, cy, r] and polygon=[], or kind='polygon' "
    "with circle=[] and polygon=[[x, y], ...]); holes through the whole thickness only. "
    "Materials: linear_elastic (small strain) or neo_hookean (compressible neo-Hookean, "
    "W = mu/2 (tr C - 3 - 2 ln J) + lam/2 (ln J)^2, mu and lam from E and nu; dead loads only). "
    "Another hyperelastic model (Mooney-Rivlin, Ogden, incompressible) is NOT supported. "
    "Boundary conditions on the side faces are given by the section edge (a segment of the "
    "outer boundary in x-y, hole=-1) or a whole hole (hole=<index>, segment=[]) and hold over "
    "the full thickness: clamped (u = 0), symmetry (normal displacement zero; only on segments "
    "parallel to an axis), traction (constant t = [tx, ty, tz] per unit AREA). The two faces "
    "z0 and z1 each get one condition in `faces`: free, symmetry (u_z = 0; use it on both faces "
    "for plane strain), clamped, or traction (t = [tx, ty, tz]). Use t = [], p = 0, u = [] where "
    "a field does not apply. Points of interest: [x, y, z] with z = 0 or z = thickness, on the "
    "section boundary or inside, component x, y or z; give each a short snake_case name. "
    "Rules: (1) use ONLY numbers stated in the problem, each with a `sources` entry quoting it "
    "verbatim; (2) a value the problem does not state goes to `assumptions` with the reason; "
    "(3) if the body is not an extruded section (revolved, curved outer surface, a hole not "
    "through the thickness, varying thickness), or a load cannot be represented exactly (a "
    "point load, a non-constant distribution, a follower pressure, contact), set "
    "supported=false and explain; never approximate silently. (4) Cook's membrane may use its "
    "standard section outer [[0, 0], [48, 44], [48, 60], [0, 44]] (clamped edge x = 0, loaded "
    "edge x = 48) if the text names it and gives the coordinates only in a figure; a load given "
    "as a total force F on the loaded face is the traction F / (16 * thickness) per unit area. "
    "(5) If the problem states several cases, model one the pipeline supports (Poisson ratio at "
    "most 0.49) and name it in `name`.\n\n"
    "PROBLEM:\n")


def to_pipeline3d(desc):
    holes = [{"circle": h["circle"]} if h["kind"] == "circle" else {"polygon": h["polygon"]}
             for h in desc.get("holes", [])]
    out = {"name": desc["name"], "dim": 3, "domain": {"outer": desc["outer"], "holes": holes},
           "thickness": desc["thickness"], "E": desc["E"], "nu": desc["nu"],
           "material": desc.get("material", "linear_elastic"), "bcs": []}
    for b in desc["bcs"]:
        d = ({"hole": b["hole"], "type": b["type"]} if b.get("hole", -1) is not None
             and b.get("hole", -1) >= 0 else {"segment": b["segment"], "type": b["type"]})
        if b["type"] == "traction":
            t = list(b["t"])
            d["t"] = t if len(t) == 3 else t + [0.0]
        out["bcs"].append(d)
    for f in desc.get("faces", []):
        d = {"face": f["face"], "type": f["type"]}
        if f["type"] == "traction":
            d["t"] = list(f["t"])
        out["bcs"].append(d)
    out["points"] = {p["name"]: [p["x"], p["y"], p["z"], p["component"]] for p in desc["points"]}
    return out


def define3d(backend, text, log, retries=2, full_text=None):
    from omar_pfem.verification_agent import geometry3d as G3
    from omar_pfem.verification_agent import llm_roles

    spec, problems = llm_roles.formalize(backend, text)
    log.step("D", "LLM", "done" if not problems else "checked",
             f"formalizer specification; code check: {problems or 'no problems'}", spec=spec)
    prompt, feedback = MODELER3D_PROMPT + text, ""
    m = None
    for attempt in range(retries + 1):
        m = backend.ask("modeler", prompt + feedback, MODELER3D_SCHEMA)
        if not m["supported"]:
            log.step("D", "LLM", "unsupported", m["unsupported_reason"], modeler=m)
            return None, m
        desc = to_pipeline3d(m["description"])
        if float(desc.get("nu", 0.0)) > A.NU_MAX:
            why = (f"nu = {desc['nu']} > {A.NU_MAX}: nearly incompressible; the pipeline's "
                   "displacement-only elements lock (no mixed formulation yet)")
            log.step("D", "code", "unsupported", why, description=desc)
            return None, dict(m, supported=False, unsupported_reason=why)
        errs = list(G3.validate(desc))
        if not errs:
            try:
                G3.make(desc)
            except ValueError as ex:
                errs = [str(ex)]
        unsup, flagged = A.trace_numbers(desc, text, m["assumptions"], full_text)
        # the thickness is a physical number too: stated, or declared as assumed
        T = float(desc["thickness"])
        src = A.numbers_in(text) + A.numbers_in(" ".join(m["assumptions"]))
        if not any(abs(T - s) <= 1e-9 * max(1.0, abs(s)) for s in src) and not (
                full_text and A.stated_in_paper("thickness", T, full_text)):
            unsup = list(unsup) + [f"thickness {T:g} is not stated in the text nor declared as assumed"]
        log.step("D", "code", "checked", f"attempt {attempt + 1}: validation {errs or 'ok'}; "
                 f"untraced numbers {unsup or 'none'}; assumptions {flagged or 'none'}",
                 description=desc)
        from omar_pfem.verification_agent.standard_geometries import TABLE, match
        std = match(desc, text)
        if std and not errs and not unsup:
            log.step("D", "code", "note", f"section taken from the standard-benchmark table: "
                     f"{std}: {TABLE[std]['citation']}")
            desc["geometry_source"] = {"table": std, "citation": TABLE[std]["citation"]}
        if not errs and not unsup:
            if flagged:
                from omar_pfem.verification_agent.sensitivity import param_name
                names = [param_name(f) for f in flagged]
                desc["assumed"] = sorted({n for n in names if n})
                log.step("D", "code", "deferred", "assumed inputs: " + "; ".join(flagged))
            elif m["assumptions"]:
                log.step("D", "LLM", "noted", "modeler notes (no assumed physical input): "
                         + "; ".join(m["assumptions"])[:400])
            return desc, m
        feedback = ("\n\nYOUR PREVIOUS DESCRIPTION WAS REJECTED BY CODE:\n- "
                    + "\n- ".join(errs + list(unsup)) + "\nCorrect it.")
    log.step("D", "code", "failed", "no valid description after corrections")
    return None, m


# ------------------------------------------------------------------ general bodies (3 Dec) --------
# Point b of the reply of 30 Nov, second part: bodies that are not extruded sections, built by
# constructive solid geometry (general3d.py). The same code checks as for extruded sections:
# validation and construction by the geometry kernel, the tracing of every number to the paper
# (geometry included), the refusal of nu > 0.49.
GENERAL_SCHEMA = copy.deepcopy(A.MODELER_SCHEMA)
_g = GENERAL_SCHEMA["properties"]["description"]
_g["required"] = ["name", "material", "E", "nu", "geometry", "bcs", "points"]
_g["properties"] = {
    "name": {"type": "string"},
    "material": {"type": "string", "enum": ["linear_elastic", "neo_hookean"]},
    "E": {"type": "number"}, "nu": {"type": "number"},
    "geometry": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["op", "kind", "params"],
        "properties": {"op": {"type": "string", "enum": ["add", "cut", "intersect"]},
                       "kind": {"type": "string", "enum": ["box", "cylinder", "sphere"]},
                       "params": {"type": "array", "items": {"type": "number"}}}}},
    "bcs": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["select", "params", "type", "t"],
        "properties": {"select": {"type": "string",
                                  "enum": ["plane_x", "plane_y", "plane_z", "cylinder", "sphere"]},
                       "params": {"type": "array", "items": {"type": "number"}},
                       "type": {"type": "string", "enum": ["clamped", "symmetry", "traction"]},
                       "t": {"type": "array", "items": {"type": "number"}}}}},
    "points": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["name", "x", "y", "z", "component"],
        "properties": {"name": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"},
                       "z": {"type": "number"},
                       "component": {"type": "string", "enum": ["x", "y", "z"]}}}}}

GENERAL_PROMPT = (
    "You are the modeler of a verification framework. Turn the THREE-DIMENSIONAL problem below into "
    "an input description for a 3D finite element pipeline for GENERAL BODIES, or say it is not "
    "supported. The body is built by constructive solid geometry, in order: the first entry adds a "
    "shape, every further entry adds (union), cuts (difference) or intersects a shape. Shapes and "
    "their params: box [x, y, z, dx, dy, dz] (corner and edge lengths, axis-aligned); cylinder "
    "[x, y, z, ax, ay, az, r] (centre of one end face, axis vector whose length is the cylinder "
    "length, radius); sphere [x, y, z, r]. Materials: linear_elastic or neo_hookean (compressible, "
    "W = mu/2 (tr C - 3 - 2 ln J) + lam/2 (ln J)^2, mu and lam from E and nu; dead loads only). "
    "Boundary conditions select boundary faces lying on a surface: plane_x / plane_y / plane_z "
    "(params [value]), cylinder (params as the shape), sphere (params as the shape); types clamped "
    "(u = 0), symmetry (normal displacement zero; planes only), traction (constant t = [tx, ty, tz] "
    "per unit area). Faces with no condition are traction-free. Points of interest must be corners "
    "of the body (mesh vertices), component x, y or z, short snake_case names. Rules: (1) use ONLY "
    "numbers stated in the problem, each with a `sources` entry quoting it verbatim; half or a "
    "quarter of a stated dimension is allowed for symmetry models; (2) a value the problem does not "
    "state goes to `assumptions` with the reason; (3) if the body cannot be built from boxes, "
    "cylinders and spheres, or a load cannot be represented exactly (point load, non-constant "
    "distribution, follower pressure, contact), or the material is another hyperelastic model or "
    "nearly incompressible, set supported=false and explain; never approximate silently.\n\n"
    "PROBLEM:\n")


def to_general3d(m):
    out = {"name": m["name"], "dim": 3, "material": m.get("material", "linear_elastic"),
           "E": m["E"], "nu": m["nu"], "bcs": [],
           "geometry": [{"op": g["op"], "shape": {g["kind"]: list(g["params"])}} for g in m["geometry"]]}
    for b in m["bcs"]:
        sel = ({"plane": [b["select"][-1], b["params"][0]]} if b["select"].startswith("plane")
               else {b["select"]: list(b["params"])})
        d = {"select": sel, "type": b["type"]}
        if b["type"] == "traction":
            d["t"] = list(b["t"]) + [0.0] * (3 - len(b["t"]))
        out["bcs"].append(d)
    out["points"] = {p["name"]: [p["x"], p["y"], p["z"], p["component"]] for p in m["points"]}
    return out


def trace_general(desc, text, assumptions):
    """Every physical number (E, nu, tractions, shape parameters, selector positions) must be in
    the text, be 0, be half or a quarter of a stated number, or be declared as an assumption."""
    src, dec = A.numbers_in(text), A.numbers_in(" ".join(assumptions))
    near = lambda v, ss: any(abs(v - s) <= 1e-9 * max(1.0, abs(s)) for s in ss)
    items = [("E", desc["E"]), ("nu", desc["nu"])]
    for k, g in enumerate(desc["geometry"]):
        (kind, ps), = g["shape"].items()
        items += [(f"geometry[{k}].{kind}", abs(v)) for v in ps]
    for k, b in enumerate(desc["bcs"]):
        items += [(f"bcs[{k}].t", v) for v in b.get("t", [])]
        (kind, ps), = b["select"].items()
        items += [(f"bcs[{k}].select", abs(v)) for v in (ps[1:] if kind == "plane" else ps)]
    unsup, flagged = [], []
    for name, v in items:
        v = float(v)
        if v == 0 or near(v, src):
            continue
        if not name.startswith(("E", "nu", "bcs")) or name.endswith("select"):
            if any(near(v * f, src) for f in (2, 4)):
                continue
        if near(v, dec):
            flagged.append(f"{name} = {v:g} (declared assumption)")
        else:
            unsup.append(f"{name} = {v:g} is not in the source text and not declared")
    return unsup, flagged


def define3d_general(backend, text, log, retries=2):
    from omar_pfem.verification_agent import general3d as GG
    prompt, feedback, m = GENERAL_PROMPT + text, "", None
    for attempt in range(retries + 1):
        m = backend.ask("modeler", prompt + feedback, GENERAL_SCHEMA)
        if not m["supported"]:
            log.step("D", "LLM", "unsupported", m["unsupported_reason"], modeler=m)
            return None, m
        desc = to_general3d(m["description"])
        if float(desc["nu"]) > A.NU_MAX:
            why = f"nu = {desc['nu']} > {A.NU_MAX}: nearly incompressible (no mixed formulation yet)"
            log.step("D", "code", "unsupported", why, description=desc)
            return None, dict(m, supported=False, unsupported_reason=why)
        errs = list(GG.validate(desc))
        if not errs:
            try:
                GG.General3D(desc)
            except Exception as ex:                       # the geometry kernel refused the body
                errs = [f"geometry: {ex!s:.200}"]
        unsup, flagged = trace_general(desc, text, m["assumptions"])
        log.step("D", "code", "checked", f"general body, attempt {attempt + 1}: validation "
                 f"{errs or 'ok'}; untraced numbers {unsup or 'none'}; assumptions {flagged or 'none'}",
                 description=desc)
        if not errs and not unsup:
            if flagged:
                desc["assumed"] = sorted({f.split(" =")[0] for f in flagged})
            return desc, m
        feedback = ("\n\nYOUR PREVIOUS DESCRIPTION WAS REJECTED BY CODE:\n- " + "\n- ".join(errs + unsup)
                    + "\nCorrect it.")
    log.step("D", "code", "failed", "no valid general-body description after corrections")
    return None, m
