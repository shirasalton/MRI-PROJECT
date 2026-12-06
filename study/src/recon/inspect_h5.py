"""Print every header attribute and dataset shape of fastMRI Breast .h5 files, plus derived timing.
Read-only: opens the files in 'r' mode and never writes to them.

    python study/src/recon/inspect_h5.py /content/raw/fastMRI_breast_014_2/fastMRI_breast_014_2.h5 ... \
        --json study/docs/h5_headers.json

Copy the printed facts into docs/facts.md. Nothing here is guessed: values come from the file, and
derived numbers say how they were derived.
"""
import argparse
import json
import os

import h5py
import numpy as np


def _val(v):
    if isinstance(v, bytes):
        v = v.decode(errors='replace')
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, np.generic):
        v = v.item()
    return v


def inspect(path):
    info = dict(file=os.path.basename(path), size_gb=round(os.path.getsize(path) / 1e9, 2),
                file_attrs={}, datasets={})
    with h5py.File(path, 'r') as f:
        info['file_attrs'] = {k: _val(v) for k, v in f.attrs.items()}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                info['datasets'][name] = dict(shape=list(obj.shape), dtype=str(obj.dtype),
                                              attrs={k: _val(v) for k, v in obj.attrs.items()})
        f.visititems(visit)
    k = info['datasets'].get('kspace')
    if k and len(k['shape']) == 5:
        _, spokes, samples, coils, parts = k['shape']
        info['derived'] = dict(spokes=spokes, samples=samples, coils=coils, acquired_partitions=parts,
                               note='layout assumed (2 re/im, spokes, samples, coils, partitions), as in dce_recon.py')
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--json', help='also save everything to this json file')
    a = p.parse_args()
    out = [inspect(f) for f in a.files]
    for i in out:
        print(f"\n=== {i['file']} ({i['size_gb']} GB)")
        for k, v in i['file_attrs'].items():
            print(f'  file attr  {k}: {str(v)[:300]}')
        for n, d in i['datasets'].items():
            print(f"  dataset    {n}: shape {d['shape']} {d['dtype']}")
            for k, v in d['attrs'].items():
                print(f'      attr   {k}: {str(v)[:300]}')
        if 'derived' in i:
            print('  derived   ', i['derived'])
    print('\nLook for: TR, flip angle, field strength, coil count, scan duration / time per spoke, '
          'and anything that says which segment (_1 / _2) holds the injection.')
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=str)
        print('saved', a.json)
