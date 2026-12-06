Subject: Request for fastMRI Breast lesion slice locations and tissue segmentations (research use)

Dear Dr. Solomon and colleagues,

I am a student researcher at [university, department], working under [supervisor]. We have access to the
fastMRI Breast dataset under the data-sharing agreement, and we reconstruct it with your demo_dce_recon code
and are studying the ELITE repository.

Our study asks whether kinetic metrics taken from high-temporal-resolution reconstructions of the standard
radial DCE scan (maximum slope, time to enhancement, initial area under the curve) separate malignant from
benign lesions better than the same metrics from a standard GRASP reconstruction. The hypotheses and analysis
are pre-specified, and null results will be reported.

For this we would be grateful for, for research use only:
1. The slice index (and, if available, an in-plane location) of the index lesion for each case.
2. The tissue segmentation masks used by ELITE (the format of data/BC23_mask_sl69.mat), for the lesion slices.
3. The mapping between the internal case numbers (e.g. BC23) and the fastMRI case names (e.g. fastMRI_breast_141_2).
4. Confirmation of the slice-numbering convention (1-based, after the kz flip in loadingGraspData.m).

We will not redistribute the data, will cite the dataset and ELITE papers, and will share our code.

Thank you very much,
[name, affiliation, email]
