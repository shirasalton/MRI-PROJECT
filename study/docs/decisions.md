# Decisions (proposed = needs the student's approval before the pilot)

- D1 (made): this study lives in `study/` so the working Colab pipeline in the repo root is untouched.
- D2 (made): frame time stamps are frame CENTRES; model fits compare frame AVERAGES of the model to the data.
- D3 (proposed): primary analysis uses one exam per patient (lower coded number). Sensitivity analysis uses
  all exams with patient-level bootstrap.
- D4 (proposed): for the optional multivariable model, move the second exam of each of the 10 leaking
  patients to the side of the first exam (or drop it from test). Report both the official and the fixed split.
- D5 (proposed): if ELITE (arms C/D) cannot be run, H1 becomes "GRASP at 2 spokes (arm B) vs GRASP at
  8 spokes (arm A)". This must be written down BEFORE any AUC is computed.
- D6 (made): the AUC direction for each metric is fixed in config/study.yaml (`higher_is_malignant`).
- D7 (proposed): the primary route is model-free (relative enhancement, no T1). PKM is secondary (H3).
