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

## R2: Solution verification standards and how they are reported (read 30 Dec 2026)

### ASME VVUQ introduction, Part 2: Verification

ASME Task Group on VVUQ Concepts in Engineering Education, "Introduction to VVUQ, Part 2: Verification," v. 3, draft,
2026, CC BY 4.0.
https://www.asme.org/getmedia/9327dc7a-5d64-48d4-8fd2-5f1dd7013981/VVUQ-Intro-Module-Part-2-Verification-v3-Draft2-PDF.pdf
(read in full as text).

Code verification:
- "Code verification evaluates the numerical error using a known reference solution."
- Reference solutions come from "Classical analytical solutions", "Manufactured solutions" and "Highly accurate
  numerical solutions."
- The error is evaluated "on a series of refined grids ... to determine the numerical order of accuracy."

Solution verification:
- "Solution verification estimates the numerical error of the output quantities of interest."
- Since the exact solution is unknown, the result is an uncertainty bound, written as phi_exact − phi = ±U(phi).

The module cites ASME VVUQ 1-2022 (terminology), V&V 10-2019 (solid mechanics), V&V 20-2009 (R2021), Oberkampf and
Roy (2010), and Roache (2009).

### NASA NPARC Alliance, "Examining Spatial (Grid) Convergence"

https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html (last updated 10 Feb 2021; read in full; the equations are
images, the worked example is text).

The method:
- The observed order comes from three grids with a constant refinement ratio r: p = ln[(f3 − f2)/(f2 − f1)] / ln r.
- The grid convergence index (GCI) on the fine grid is GCI12 = Fs·|(f1 − f2)/f1| / (r^p − 1).
- The safety factor is Fs = 3.0 when two grids are compared and 1.25 for three or more.
- The asymptotic range is checked with GCI23 / (r^p·GCI12) ≈ 1.

Its worked example:
- The observed order was 1.786, against a theoretical 2.
- The page attributes such gaps to "grid stretching, grid quality, non-linearities in the solution, presence of
  shocks."

What a study should report (from the example): a table of grid spacing and quantity, a plot of the quantity against grid
spacing, the observed order, the extrapolated value, the GCI and the asymptotic-range ratio.

Context from search summaries, not read in the source:
- The GCI is Roache's.
- Celik et al. (J. Fluids Eng. 130, 078001, 2008) gives the procedure used by ASME journals.
- Critics note that the GCI can be too small when the observed order is wrong, and that singularities lower the
  observed order.

### Meaning for us

- Our platform measures errors against highly accurate reference solutions. In ASME terms that is the code-verification
  kind of evidence, applied to each class.
- The agent's job is the solution-verification question: how large is the discretization error at a given level,
  before solving?
- The standard way to show this is the error against the grid size on a log-log plot, with the observed order of
  convergence. The app shows the errors as bars per level, but it shows neither the convergence plot nor the order.
  → S13.
- The pages should use the ASME terms consistently: code verification, solution verification, discretization error,
  reference solution. → S14.

## New S items from R2

- S13: a convergence view in the From memory mode.
  - Plot the class's measured error per level against its number of unknowns (log-log), with the agent's corrected
    prediction beside it.
  - Show the observed order between successive levels, with the 2D mesh size taken as h proportional to unknowns^(-1/2),
    and a one-line explanation (a stress-singular corner lowers the order).
  - Use only the stored data in memory.json. The verifier checks the formula and the numbers.
  - Sources: ASME VVUQ introduction (order of accuracy on refined grids); NASA NPARC (plot and observed order).
- S14: terminology. Use the ASME terms (code verification, solution verification, discretization error, reference
  solution) on both pages and in INTERFACES.md, once and consistently. Source: ASME VVUQ introduction (VVUQ 1-2022
  terms).

## R3: Model cards and reporting standards for surrogate models (read 30 Dec 2026)

### Model Cards

M. Mitchell, S. Wu, A. Zaldivar, P. Barnes, L. Vasserman, B. Hutchinson, E. Spitzer, I. D. Raji, T. Gebru, "Model Cards
for Model Reporting," FAT* '19, doi:10.1145/3287560.3287596 (arXiv:1810.03993v2).
https://arxiv.org/abs/1810.03993

The card's fields (Figure 1):
- Model Details.
- Intended Use: primary uses, primary users, out-of-scope uses.
- Factors.
- Metrics: performance measures, decision thresholds, "Approaches to uncertainty and variability".
- Evaluation Data: datasets, motivation, preprocessing.
- Training Data.
- Quantitative Analyses.
- Ethical Considerations.
- Caveats and Recommendations.

What it asks:
- Evaluation sets should cover "anticipated test scenarios and challenging cases."
- The sections "may be tailored."

### SMRS

E. Semenova, A. Sheinkman, T. J. Hitge, S. M. Hall, J. Cockayne, "SMRS: advocating a unified reporting standard for
surrogate models in the artificial intelligence era," arXiv:2502.06753v3, 23 Oct 2025.
https://arxiv.org/html/2502.06753v3

The schema's sections:
- "Do you really need a surrogate?"
- data collection and generation;
- model class;
- learning methods;
- evaluation metrics and benchmarks;
- case studies.

What it asks:
- Authors document "how training data were obtained, the underlying assumptions, and the conditions under which the
  data are valid."
- Authors state whether predictive uncertainty is estimated, and how.
- The schema can be used "as a checklist throughout the model development cycle."

### Verification and validation for scientific machine learning

J. D. Jakeman, L. A. Barba, J. R. R. A. Martins, T. O'Leary-Roseberry, "Verification and Validation for Trustworthy
Scientific Machine Learning," arXiv:2502.15496v2, 25 Apr 2025 (SAND2025-01935O).
https://arxiv.org/abs/2502.15496

The paper makes 16 recommendations. Those relevant here:
- 2: "Specify verification, calibration, validation, and application domains". Domains are defined to avoid
  "unreliable predictions outside validated conditions."
- 6: "Verify solution accuracy with realistic benchmarks".
- 9: "Quantify prediction uncertainties".
- 10: "Document data characteristics and impact".
- 15: "Compare developed SciML model against alternatives".

### Meaning for us

- The dashboard reports results but has no card for the operators, and the app has no statement of where the agent's
  memory is valid.
- The platform already holds most of what a card needs, and recommendation 15 is our break-even comparison with
  finite elements.
- What is missing is one place that states the intended use, what is out of scope, the training and evaluation data,
  the metrics, how uncertainty is handled, and the caveats. → S15, S16.

## New S items from R3

- S15: an operator card on the dashboard, for DeepONet and Transolver-FiLM in round NB.
  - Fields: intended use (2D neo-Hookean classes of the platform's generator, the quantities measured), out-of-scope
    uses (3D, other materials, geometries outside the generator), training data (classes, samples per class, how they
    were generated), evaluation data (held-out samples, reference solutions), metrics (median relative L2 and H1 error,
    break-even number of queries), uncertainty, and caveats (upper bounds on the break-even numbers, cost assumptions).
  - Every number comes from the stored files and is asserted in dashboard_data.py. The verifier checks every field.
  - Sources: Mitchell et al. 2019; SMRS (validity conditions); Jakeman et al. 2025 (recommendations 2, 10, 15).
- S16: an "Application domain of the memory" panel in the app.
  - Show the range of each of the eight features over the 5,000 classes, computed from memory.json.
  - Show a clear warning when a problem lies outside them; the app already counts classes per value.
  - Sources: Jakeman et al. 2025 (recommendation 2); Mitchell et al. 2019 (out-of-scope uses).

## R4: Accessibility and data-visualisation standards (read 30 Dec 2026)

### What's New in WCAG 2.2

W3C WAI, "What's New in WCAG 2.2," page updated 5 Oct 2023.
https://www.w3.org/WAI/standards-guidelines/wcag/new-in-22/

- WCAG 2.2 "was published as a 'W3C Recommendation' web standard on 5 October 2023."
- It adds 9 success criteria, among them 2.4.11 Focus Not Obscured (Minimum) (AA), 2.5.7 Dragging Movements (AA) and
  2.5.8 Target Size (Minimum) (AA).
- "4.1.1 Parsing is obsolete and removed from WCAG 2.2."
- 2.4.11: "When a user interface component receives keyboard focus, the component is not entirely hidden due to
  author-created content."

### Understanding 2.5.8 Target Size (Minimum)

W3C WAI, "Understanding Success Criterion 2.5.8: Target Size (Minimum)," updated 16 Nov 2026.
https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html

- "The size of the target for pointer inputs is at least 24 by 24 CSS pixels, except when" one of these applies:
  - spacing (a 24 px circle around each small target meets no other);
  - an equivalent control exists;
  - the target is inline in text;
  - the size is set by the user agent;
  - the presentation is essential.

### Charts: a checklist

UK Government Analysis Function, "Charts: a checklist," 2 May 2023.
https://analysisfunction.civilservice.gov.uk/policy-store/charts-a-checklist/

Legends and colour:
- Legends that rely on colour alone fail WCAG 1.4.1 Use of Colour.
- "Avoid legends – label lines directly."
- "Only use colours that have the required level contrast with the background."

Text alternatives:
- "Provide a text alternative": it "may be a data table, a text description of the message the chart is presenting, or
  both."
- It should come "immediately after the chart itself."
- A description starts with the chart type ("a line chart showing ...").

Publishing:
- Titles and sources go in the body text.
- Every chart has a title stating the data and its scope.
- Data downloads are provided for each chart.

### Meaning for us

Already met:
- data tables for every chart on the dashboard (S1 round);
- the app's corrected errors in a hidden table;
- buttons at least 44 px high in the app.

Open, by the checklist:
- The dashboard's memory chart tells its three agents apart by colour alone, and the predictions chart by colour per
  segment. → S17.
- Not every chart is followed by a sentence that states its message. → S18.
- Small targets (details summaries, links in text, the range-slider thumbs, the tooltip dots) and focus that a sticky
  element could hide are unchecked against 2.5.8 and 2.4.11. → S19.

## New S items from R4

- S17: the memory chart (and any other chart where colour alone separates series) also uses marker shape or direct
  labels, with the legend showing the shapes. Source: UK Charts checklist (legends relying on colour alone fail WCAG
  1.4.1).
- S18: one sentence right after each chart that states its message, starting with the chart type, and with numbers
  taken from the data only. Source: UK Charts checklist (text alternative immediately after the chart).
- S19: target size and focus. Every pointer target on both pages is at least 24 by 24 CSS pixels or meets the spacing
  exception, and focused elements are never hidden. Measure in Chromium at 1200 and 400 px. Source: WCAG 2.2, 2.5.8
  and 2.4.11.

## R5: Showing tool calls in a chat (read 30 Dec 2026)

### Guidelines for Human-AI Interaction

Amershi, Weld, Vorvoreanu, Fourney, Nushi, Collisson, Suh, Iqbal, Bennett, Inkpen, Teevan, Kikin-Gil and Horvitz,
"Guidelines for Human-AI Interaction," CHI 2019 (Honorable Mention).
- Publication page: https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/
- The list of the 18 guidelines, from Microsoft Research's blog post:
  https://www.microsoft.com/en-us/research/blog/guidelines-for-human-ai-interaction-design/
- The camera-ready PDF linked from the publication page returned 404. The list was taken from the blog post, which
  gives all 18 guidelines.

What the sources say:
- "We propose 18 generally applicable design guidelines for human-AI interaction."
- They were validated with "a user study with 49 design practitioners who tested the guidelines against 20 popular
  AI-infused products."
- They "are not intended to be used as a simple checklist."

The guidelines that apply here:
- Initially:
  - G1 "Make clear what the system can do."
  - G2 "Make clear how well the system can do what it can do."
- When wrong:
  - G9 "Support efficient correction." ("Make it easy to edit, refine, or recover when the AI system is wrong.")
  - G10 "Scope services when in doubt."
  - G11 "Make clear why the system did what it did." ("Enable the user to access an explanation of why the AI system
    behaved as it did.")
- Over time:
  - G12 "Remember recent interactions."
  - G16 "Convey the consequences of user actions."

### Tool Calling UI in shinychat

Posit, "Tool Calling UI in shinychat," 20 Nov 2025 (Aden-Buie, Sievert, Schloerke).
https://opensource.posit.co/blog/2025-11-20_shinychat-tool-ui/

- A tool request appears as "a collapsed card"; "Expanding the card shows the arguments passed to the tool."
- On completion the request is replaced by a card with the result. An error is shown in the card and passed to the LLM.
- Stated reason: "users can see which tools are being invoked, what arguments are being passed, and what data is being
  returned."
- An optional "_intent" argument is shown in the card header, "helping users understand why the LLM is calling the
  tool."

### Frontend tool calling

LangChain, frontend tool-calling guide.
https://docs.langchain.com/oss/javascript/langchain/frontend/tool-calling

- "Always handle all four states: running, finished, error, and incomplete. Users should never see a blank card."
- "Show the tool name and args during loading."
- "Rather than dumping raw JSON, build dedicated UI components for each tool."
- For unknown tools: "Render a collapsible JSON view."

### Meaning for us: yes, the "In words" mode should show its tool calls, compactly

- One small card per call, in the chat, under the question:
  - corner_exponent: "corner 90°, free/clamped → exponent 0.7112";
  - decide_level: "features → level 6".
- States:
  - running ("Looking up the corner…");
  - finished;
  - error (the tool's message, and that Claude corrected the call).
- Collapsed by default. Expanding shows the exact inputs and result as a small table, not raw JSON.
- This makes the answer checkable against the tool output (G11) and shows what Claude understood. A button "Edit in By
  features" fills the form for correction (G9). It replaces the plain wording of S10.
- Already met:
  - G2: the agent's record for the chosen quantity and target is shown;
  - G10: Claude asks only when the geometry is unclear (rule 3);
  - G12: the conversation history is kept until "New conversation".

