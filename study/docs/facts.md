# Verified facts

Each line says HOW it was verified. "Not yet verified" items stay [VERIFY] in config/study.yaml.
Checked on 2026-12-06.

## Labels sheet (`breast_fastMRI_final.xlsx` in the repo root; read with `src/cohort.py`)

Verified by reading the sheet (300 rows, 15 columns, one sheet):

| lesion status | train (0) | test (1) | total |
|---|---|---|---|
| negative (0) | 41 | 10 | 51 |
| malignant (1) | 72 | 18 | 90 |
| benign (2) | 127 | 32 | 159 |
| total | 240 | 60 | 300 |

These match the dataset paper's numbers quoted in the plan (300 patients; 41/10, 127/32, 72/18).

- Columns present: patient code, repeated scans (0, or 1..16), data split, age, menopause (0 pre, 1 post;
  the header allows 2 = unknown but no row uses it: 226 pre, 74 post), reason for exam, lesion status,
  malignant lesion type, laterality, detection type, biomarkers (raw text), grade, ER, PR, HER2.
- Repeat exams: 32 rows = 16 patients x 2 exams.
- **Official split leaks patients: 10 of the 16 repeat patients have one exam in train and the other in test.**
  One repeat patient has a different lesion status in its two exams.
- **Laterality exists only for malignant cases** (49 right, 40 left, 1 bilateral) and 2 benign cases.
  For 157 of 159 benign cases the lesion side is unknown.
- Grade: 4 / 51 / 36 (grades 1 / 2 / 3), 209 missing. ER/PR/HER2 present for 64 cases.
- Age median 43 (range 25 to 82); median 47 malignant, 41 benign, 41 negative.
- Malignant types are free text (IDC 52, DCIS 14, ILC 10, others mixed). One row's type text says
  "biopsy was negative for in-breast malignancy" while its status is 2 (benign), so status and type agree.

## ELITE repository (github.com/eddysolo/ELITE, commit 55d103d, cloned read-only)

Verified by reading the code:
- **The ELITE reconstruction is MATLAB** (`TWIX_2_GRASP_seg_main.m`). Only the ResNet is Python (PyTorch).
  It uses `gpuArray` (Parallel Computing Toolbox), `pca` (Statistics Toolbox) and `imresize` (Image Processing
  Toolbox). It does not run in Colab, which has no MATLAB.
- The case and slice are hard-coded (`caseInx = 23`, `sliceInx = 69`). The README's example raw file is
  `fastMRI_breast_141_2.h5`, so "BC23" is an internal case number. Mapping BC numbers to fastMRI names: not verified.
- **ResNet weights are released**: `ResNet_ELITE/DCE_params_RESNET_epoch=150` (3.5 MB). Training data are not public.
  ResNet input is 160 x 160 x 144 frames (half the 320 matrix, 2 spokes per frame).
- **Masks**: one example only, `data/BC23_mask_sl69.mat`, a 320 x 320 struct with 13 fields: background,
  breast, skinROI, skin, muscleROI, heartROI, liverROI, liver, heart, muscle, malignant, benign, glandular.
  ELITE needs such a mask for every case and slice it reconstructs.
- ELITE defaults: matrix 320, 5 tissue segments, 6 principal components, 8 spokes (4.2 s, 36 frames) or
  2 spokes with ResNet (1 s, 144 frames), lambda 0.06 (low-res) / 0.01 (high-res), 3 x 7 iterations.
  ELITE grids with GROG (not NUFFT) and applies a partial-Fourier filter along kz; our pipeline does not.
- Slice numbering: ELITE does a centred inverse FFT along kz and then flips z (MATLAB, 1-based). Checked
  numerically against our `sp.fft` convention: **ELITE slice s (1-based) = our slice s (0-based)** for
  s = 1..191; our slice 0 = ELITE slice 192. In-plane orientation differs (ELITE uses rot90; we flip both
  axes): not yet mapped.

## Acquisition (h5 headers): NOT YET VERIFIED
Run `python study/src/recon/inspect_h5.py <h5 files> --json study/docs/h5_headers.json` in Colab and paste
the output here: TR, flip angle, coils, partitions, spokes, time per spoke, segment naming.

Indirect evidence so far (not proof):
- `_2` is the dynamic segment: in the student's runs on `fastMRI_breast_014_2` the lesion curve is flat
  before ~30 s and rises after it. ELITE's example case is also `_2`.
- 72 spokes/frame (37.5 s frames) leaves **no complete frame before a 30 s injection**, so no baseline
  can be measured at that frame length (seen in the sweep and in `tests/test_model_free.py`).

## Not available here
- `pk_pipeline.py` (the toy reference script mentioned in the plan) is not in this repository or this session.
- The dataset paper and the ELITE paper could not be opened from this session (network policy).
  Their numbers in the plan are therefore still [VERIFY], except the cohort counts confirmed above.
