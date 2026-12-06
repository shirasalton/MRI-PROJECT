# Blockers (each needs a decision or an action by the student)

1. **ELITE needs MATLAB with three toolboxes and a GPU** (Parallel Computing, Statistics, Image Processing).
   Colab cannot run it. Options: (a) a university MATLAB license on a machine with a GPU;
   (b) port ELITE to Python (large job, and the plan says "use it, do not re-implement");
   (c) drop arms C and D and run A, B and GRASP-LLR (already available in our SigPy pipeline).
   Decision needed from the student.
2. **Lesion slice locations and tissue masks are not public.** ELITE needs a 13-field mask per slice.
   The ROI fallback for benign lesions has no side information (laterality missing for 157 of 159).
   Action: send `email_to_authors.md`.
3. **Official train/test split leaks 10 repeat patients** across splits. Only matters for the optional
   multivariable model. Proposed handling in decisions.md D4. Needs approval.
4. **Acquisition facts not verified from headers.** Action: run `src/recon/inspect_h5.py` in Colab.
5. **The scan covers only ~2 min after injection.** The clinical SER and washout curve types need 5 to 8 min,
   so they cannot be measured. They are kept only as exploratory "window" versions. Needs acknowledgement.
6. **GRASP solver settings are not final.** The sweep showed 10 iterations has not converged.
   The convergence experiments (recon.ipynb S6) must finish before the arm A/B settings are frozen.
