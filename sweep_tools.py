"""Find the slice / lesion box / air box of a parameter sweep (used by recon.ipynb S4-S6).

Order: what is set in S1  >  sweep_args.json of that slice's results  >  the ROI stored in that
slice's sweep_results.npz (results made before sweep_args.json existed)  >  auto_roi.json from S3.
So setting only SWEEP_SLICE = 89 in S1 reuses everything already on Drive for slice 89.
"""
import glob
import json
import os

import numpy as np


def _load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def resolve(sweep_out, slice_=None, roi=None, bg=None, verbose=True):
    auto = _load(os.path.join(sweep_out, 'auto_roi.json')) or {}
    src = []
    if slice_ is None:
        slice_ = auto.get('slice')
        src.append('slice from auto_roi.json (S3)')
    if slice_ is None:
        raise SystemExit('no slice: set SWEEP_SLICE in S1 (e.g. 89) or run S2-S3')
    slice_ = int(slice_)
    out = os.path.join(sweep_out, f'slice{slice_:03d}')

    saved = _load(os.path.join(out, 'sweep_args.json')) or {}
    if roi is None and saved.get('roi'):
        roi = saved['roi']; src.append('ROI from the saved results of this slice')
    if roi is None:
        for f in sorted(glob.glob(os.path.join(out, '*', 'sweep_results.npz'))):
            try:
                roi = [int(v) for v in np.load(f)['roi']]
                src.append(f'ROI from {os.path.relpath(f, out)}')
                break
            except Exception:
                pass
    if roi is None and auto.get('slice') == slice_:
        roi = auto['roi']; src.append('ROI from auto_roi.json (S3)')
    if roi is None:
        raise SystemExit(f'no lesion box for slice {slice_}: set SWEEP_ROI in S1 (or run S3)')

    if bg is None and saved.get('bg'):
        bg = saved['bg']; src.append('air box from the saved results')
    if bg is None and auto.get('bg'):
        bg = auto['bg']; src.append('air box from auto_roi.json')

    has_cache = os.path.exists(os.path.join(out, 'cache', 'ksp_slice.npy'))
    if verbose:
        print(f'slice {slice_} | ROI {roi} | air box {bg} | results: {out}')
        print('  (' + '; '.join(src or ['all set in S1']) + ')')
        print('  slice data cached on Drive: ' + ('yes, the raw .h5 is not needed' if has_cache
                                                 else 'no, the raw .h5 is needed (S1)'))
    return dict(slice=slice_, roi=[int(v) for v in roi], bg=[int(v) for v in bg] if bg else None,
                out=out, has_cache=has_cache)
