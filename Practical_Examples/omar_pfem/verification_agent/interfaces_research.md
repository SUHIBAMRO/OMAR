# Research for the agent's interfaces

Findings from the web that bear on the dashboard, the Ask the agent app and its "In words" chat mode.

- Each entry gives the source, the date it was read, what the source says, and what it means for these pages.
- Quotes are verbatim. "(summary)" marks a point that comes from a model-made summary of an unread part of the page.
- Items for the pages go into WORK_QUEUE.md as S items. They are built only through the review team.

## R1: LLM agents for finite-element work (read 30 Dec 2026)

### FEABench

N. Mudur, H. Cui, S. Venugopalan, P. Raccuglia, M. P. Brenner, P. Norgaard, "FEABench: Evaluating Language Models on
Multiphysics Reasoning Ability," arXiv:2504.06260v1, 8 Apr 2025 (NeurIPS 2024 workshops).
https://arxiv.org/abs/2504.06260

What it does:
- The LLM writes COMSOL Java API calls to build and solve a model.
- An agent iterates on the calls: a controller, a corrector and a tool-lookup sub-agent.

What it found:
- "Our best performing strategy generates executable API calls 88% of the time."
- "High executability does not guarantee alignment."
- In Table 2, with one-shot model specifications, a valid target was reached on 1 of 15 problems (Claude 3.5 Sonnet)
  and on 0 of 15 (GPT-4o).
- The multi-turn agent reached 2 of 15 (summary).
- One false match is reported: a 20 °C default value counted as a pass.

Meaning for us:
- Code that runs is not proof that the answer is right.
- An LLM's translation of a problem must be shown to the user, so that a wrong reading can be caught. → S10.

### A constrained natural-language interface for FEniCS

N. Upadhyay, W. F. Reinhart, "A Constrained Natural-Language Interface for Variational Multi-Physics Finite Element
Simulations in FEniCS," arXiv:2606.10928v1, 9 Jun 2026. https://arxiv.org/html/2606.10928

What the LLM does:
- "The LLM is used in only three places": it parses the prompt into a JSON specification, writes mesh code for
  non-catalogue geometry, and retries both on error.
- "It never writes FEniCS solver templates, never derives weak forms, and never writes the numerical solver core."
- The authors' reason: "If hallucinated FEniCS code is a central failure mode, the safest response is to remove the LLM
  from the FEniCS code path."

How it checks the LLM:
- A validator checks the specification and re-prompts the parser, "Up to three correction attempts."
- A Poisson's ratio above 0.49 triggers a warning.
- "The system does not guarantee correctness for arbitrary natural language."
- The JSON specification makes each run logged and reproducible.

Results:
- Parser, first pass: 9 of 15 prompts valid. After correction: 15 of 15.
- Field extraction accuracy: 97.1%.

Meaning for us:
- The same split as our "In words" mode: the LLM translates, deterministic code decides. That is good support for the
  design, and the paper and report can cite it.
- What they have and we lack:
  - a validator on the extracted values, with a correction round;
  - a visible, saved specification of what was understood. → S10, S11.

### FeaGPT

Y. Qi, R. Xu, X. Chu, "FeaGPT: an End-to-End agentic-AI for Finite Element Analysis," arXiv:2510.21993v1, 24 Oct 2025.
https://arxiv.org/abs/2510.21993

What it does:
- The LLM plans the analysis and writes FreeCAD geometry scripts.
- Meshing (Gmsh) and solving (CalculiX) are deterministic.
- "Generated code undergoes three-layer validation."
- Meshes are checked by "Jacobian determinant positivity and topological integrity."

What it found:
- 432 of 432 airfoil configurations converged (summary).
- Its checks are internal consistency only, with no independent reference solutions (summary).

Meaning for us:
- Most published FE agents check that runs succeed, not that answers are accurate against references.
- Our platform's distinctive point is reference-checked accuracy and a published miss rate. The dashboard should say
  this plainly. → S12.

## New S items from R1

- S10: "What Claude understood" panel in the "In words" mode. It shows the eight features, the quantity and the target
  that Claude passed to decide_level, the corner look-ups, and Claude's assumptions, with a button that opens the same
  values in the By features mode for editing. Sources: FEABench (alignment), Upadhyay and Reinhart (visible
  specification).
- S11: a validator in decide_level. Out-of-range or inconsistent features (for example, n_stress_singular > 0 with
  lambda_min = 2, or more singular corners than corners) go back to Claude once with the reason. Also a warning when
  Poisson's ratio is above 0.49 (the corner table has 0.3 and 0.45 only). Source: Upadhyay and Reinhart (validator).
- S12: one sentence on the dashboard: what is checked (accuracy against reference solutions, the miss rate of every
  decision) compared with the run-success checks common in FE agents. It cites FeaGPT and FEABench, and its wording is
  checked by the verifier.
