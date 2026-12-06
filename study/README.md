# Study: does ELITE-style reconstruction improve malignant-vs-benign discrimination on fastMRI Breast?

Status (2026-12-06): **Phase 0 partly done, Phase 2 code and tests done. No real-data results exist yet.**
Nothing below is a result. Do not report any number that was not produced by code in this folder.

## Pre-specified hypotheses (written before any AUC was computed)
- **H1 (primary):** AUC of maximum slope (MS) from ELITE + ResNet at ~1 s frames (arm D) is higher than
  AUC of MS from GRASP at ~4.2 s frames (arm A), malignant vs benign. If ELITE cannot be run, H1 is replaced
  by arm B (GRASP, 2 spokes) vs arm A, as written in docs/decisions.md D5, before any AUC is computed.
- **H2 (secondary):** the same for time to enhancement (TTE).
- **H3 (secondary, exploratory):** PKM parameters (Ktrans, vp, Fp, PS, ve) do not differ in AUC between arms.
- Test: paired (same patients), DeLong and paired patient bootstrap (2000), alpha 0.05 for H1 only,
  Holm for the secondary family. Differences are reported with 95% CIs. A null result is a result.
  "Not significant" does not mean "no difference".

## Cohort (verified from the labels sheet, see docs/facts.md)
300 exams: malignant 90 (72 train / 18 test), benign 159 (127 / 32), negative 51 (41 / 10).
16 patients have two exams. 10 of them are split across train and test in the official split.
The test split is small: confidence intervals will be wide.

## Layout
```
config/study.yaml        every parameter, with ASSUMPTION / VERIFY tags
docs/                    facts.md (verified), blockers.md, decisions.md, email_to_authors.md
src/cohort.py            labels, patient grouping, split-leakage check
src/metrics/             frame_times.py, signal_to_conc.py, model_free.py, pkm_fit.py (2CXM)
src/stats/auc.py         AUC, DeLong, patient bootstrap, paired bootstrap difference, Holm
src/recon/inspect_h5.py  dump h5 headers (read-only) to fill facts.md
tests/                   pytest; run:  cd study && python -m pytest -q
derived/, reports/       outputs (not committed)
```

## Assumptions (all in config/study.yaml)
Relative enhancement is the primary route, so it needs no T1. The PKM route assumes:
- r1 = 5.0 /mM/s (sensitivity 4 to 6);
- tissue T1_0 values as quoted in the ELITE paper; blood T1 1.66 s;
- hematocrit 0.42;
- either a per-patient aortic AIF or the Parker population AIF.

## Limitations known now
- One acquisition protocol.
- Only ~2 min after injection, so no clinical SER or washout typing.
- A small test split.
- The ROI source is undecided until masks arrive.
- T1 and r1 values are assumptions.
- The ResNet was trained on simulated data.
- The dataset's reference standard applies.
