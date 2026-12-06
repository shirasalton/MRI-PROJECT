"""Parameter sweep for the radial DCE reconstruction (one case, one slice).

Keeps the case and slice fixed and changes one reconstruction parameter at a time,
so the effect of each parameter can be judged on the images and on the lesion's
enhancement curve.

What it does
  1. Loads only the requested slice: the z-FFT is done one coil at a time, so RAM
     stays at a few hundred MB instead of loading the whole case.
  2. Computes the coil sensitivity maps ONCE (they do not depend on spokes per frame,
     lambda, iterations, rho or the regularizer) and reuses them for every run.
  3. Reconstructs a 288-spoke single-frame reference (no time information, fewest
     streaks), used for anatomy / sharpness.
  4. Runs each configuration of the chosen experiments. Every result is cached in
     <out>/cache/, so a re-run after a crash or a dead Colab runtime skips finished work.
  5. Per experiment it writes to <out>/<experiment>/:
       sweep_frames.png   reference + a few time frames + subtraction, one row per config
       sweep_curves.png   ROI enhancement curve per config, injection time marked
       sweep_metrics.csv  numbers to compare configs (see METRICS below)
       sweep_results.npz  all images, times and settings for your own analysis

Orientation: images are flipped exactly like dcm_recon.py does for the DICOMs
(np.flip over both in-plane axes), so ROI coordinates picked on the DICOM / on
the notebook's DICOM-oriented view are the same coordinates used here.

Example
  # 1) find the lesion slice and ROI (fast, writes <dir>/sweep/preview.npz)
  python param_sweep.py --dir fastMRI_breast_010_2 --preview
  # 2) run the sweeps
  python param_sweep.py --dir fastMRI_breast_010_2 --slice 100 --roi 140 170 90 120 \
      --experiments spokes lamda iters rho regu

METRICS (sweep_metrics.csv)
  frame_sec        temporal resolution (seconds per frame)
  baseline_cv      std/mean of the ROI signal over frames that end before the injection.
                   Should be ~0: anything else is streak / noise flicker (lambda too small).
  peak_enh         peak relative enhancement (S - S0) / S0
  t_half           time when the curve first reaches half of its peak enhancement (s)
  temporal_cv      std/mean of the ROI over ALL frames. On segment 1 (no contrast) this
                   is pure artifact: lower = fewer surviving streaks.
  bg_ratio         mean |background ROI| / mean lesion ROI (only with --bg): streak energy
                   in air, lower = cleaner.
  diff_vs_last     relative L2 difference to the LAST config of the same experiment, when it
                   has the same frames. For 'iters' / 'rho' this is the convergence test.
  seconds          reconstruction time
"""

import argparse
import contextlib
import csv
import io
import json
import os
import sys
import time

import h5py
import numpy as np
import sigpy as sp
from sigpy.mri import app

try:
    import cupy as cp
except ImportError:  # CPU-only machine
    cp = None


# =====================================================================================
# EXPERIMENTS: comment entries in / out to choose what is compared.
# Each entry only lists what differs from the baseline (BASE, set from the command line).
# Lambda has a different scale for every regularizer, so 'regu' sweeps lambda per type.
# =====================================================================================
LAMDAS = [0, 1e-4, 1e-3, 1e-2, 1e-1]


def build_experiments(base, args):
    exps = {}

    # 1. spokes per frame (temporal resolution), lambda fixed
    exps['spokes'] = [dict(spf=s) for s in (9, 18, 36, 72)]

    # 2. lambda, repeated for several spokes-per-frame values (they interact)
    for s in args.lamda_spokes:
        exps[f'lamda_spf{s}'] = [dict(spf=s, lamda=l) for l in LAMDAS]

    # 3. iterations: convergence check (compare diff_vs_last)
    exps['iters'] = [dict(max_iter=n) for n in (5, 10, 20, 50)]

    # 4. ADMM rho, at a high iteration count: should NOT change the converged answer
    exps['rho'] = [dict(rho=r, max_iter=50) for r in (0.01, 0.1, 1)]

    # 5. regularizer type, each with its own lambda sweep
    exps['regu_tv_t'] = [dict(regu='TV', regu_axes=[0], lamda=l) for l in LAMDAS[1:]]
    exps['regu_tv_txy'] = [dict(regu='TV', regu_axes=[0, -2, -1], lamda=l) for l in LAMDAS[1:]]
    exps['regu_llr'] = [dict(regu='LLR', lamda=l) for l in LAMDAS[1:]]

    # short aliases for the command line
    aliases = {
        'lamda': [k for k in exps if k.startswith('lamda_')],
        'regu': ['regu_tv_t', 'regu_tv_txy', 'regu_llr'],
    }

    out = {}
    for name, overrides in exps.items():
        out[name] = [{**base, **o} for o in overrides]
    return out, aliases


# =====================================================================================
# helpers (same math as dce_recon.py, copied so this script does not need cupy to import)
# =====================================================================================
def get_traj(N_spokes=13, N_time=1, base_res=320, gind=1):
    """Golden-angle radial trajectory, spokes in acquisition order -> (N_time, N_spokes, 2*base_res, 2)."""
    N_tot_spokes = N_spokes * N_time
    N_samples = base_res * 2
    base_lin = np.arange(N_samples).reshape(1, -1) - base_res
    tau = 0.5 * (1 + 5 ** 0.5)
    base_rad = np.pi / (gind + tau - 1)
    base_rot = np.arange(N_tot_spokes).reshape(-1, 1) * base_rad
    traj = np.zeros((N_tot_spokes, N_samples, 2))
    traj[..., 0] = np.cos(base_rot) @ base_lin
    traj[..., 1] = np.sin(base_rot) @ base_lin
    traj = traj / 2
    return traj.reshape(N_time, N_spokes, N_samples, 2)


def get_coil(ksp, device):
    """ESPIRiT coil maps from all spokes of one slice. ksp: (coils, spokes, samples)."""
    N_coils, N_spokes, N_samples = ksp.shape
    base_res = N_samples // 2
    traj = get_traj(N_spokes=N_spokes, N_time=1, base_res=base_res)[0]
    dcf = (traj[..., 0] ** 2 + traj[..., 1] ** 2) ** 0.5
    F = sp.linop.NUFFT([N_coils, base_res, base_res], traj)
    cim = F.H(ksp * dcf)
    cim = sp.fft(cim, axes=(-2, -1))
    with quiet():
        mps = app.EspiritCalib(cim, device=device, show_pbar=False).run()
    return sp.to_device(mps)


@contextlib.contextmanager
def quiet():
    """Hide SigPy's internal prints and progress bars (shape dumps, per-iteration output)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        yield


def pick_device():
    if cp is not None and cp.cuda.runtime.getDeviceCount() > 0:
        device = sp.Device(0)
    else:
        device = sp.cpu_device
        print('WARNING: running on CPU, this will be slow')
    print('> device', device)
    return device


def free_gpu():
    if cp is not None:
        cp.get_default_memory_pool().free_all_blocks()


def load_kz(dset, c, images_per_slab=192, center_partition=31):
    """One coil of the raw k-space after zero-fill + centred z-FFT -> (slab, spokes, samples).

    Same math as dce_recon.py. Raw layout: kspace[2 (re/im), spokes, samples, coils, partitions].
    """
    _, N_spokes, N_samples, _, partitions = dset.shape
    shift = int(images_per_slab / 2 - center_partition)
    raw = dset[:, :, :, c, :]  # (2, spokes, samples, partitions)
    k = (raw[0] + 1j * raw[1]).astype(np.complex64).transpose(2, 0, 1)
    kz = np.zeros((images_per_slab, N_spokes, N_samples), dtype=np.complex64)
    kz[shift:shift + partitions] = k
    return sp.fft(kz, axes=(0,))


def load_slice(h5_path, slice_idx, images_per_slab=192, center_partition=31):
    """k-space of one slice -> (coils, spokes, samples). One coil at a time to keep RAM low."""
    with h5py.File(h5_path, 'r') as f:
        dset = f['kspace']
        _, N_spokes, N_samples, N_coils, partitions = dset.shape
        print(f'> raw kspace {dset.shape}: {N_coils} coils, {N_spokes} spokes, '
              f'{N_samples} samples, {partitions} partitions')
        out = np.empty((N_coils, N_spokes, N_samples), dtype=np.complex64)
        for c in range(N_coils):
            out[c] = load_kz(dset, c, images_per_slab, center_partition)[slice_idx]
    return out


def preview_volume(h5_path, out_file, args, device):
    """Fast gridding of the whole slab, to find the lesion slice and ROI.

    Root-sum-of-squares NUFFT-adjoint images (no iterative recon) from
      pre : spokes acquired before the injection
      post: spokes acquired 60-120 s
    Their difference (post - pre) makes enhancing lesions stand out.
    """
    st = args.spoke_time
    with h5py.File(h5_path, 'r') as f:
        dset = f['kspace']
        _, N_spokes, N_samples, N_coils, _ = dset.shape
        base_res = N_samples // 2
        traj = get_traj(N_spokes=N_spokes, N_time=1, base_res=base_res)[0]
        dcf = np.sqrt(traj[..., 0] ** 2 + traj[..., 1] ** 2).astype(np.float32)
        inj = args.injection if args.injection > 0 else 30
        windows = {'pre': slice(0, max(1, min(N_spokes, int(inj / st)))),
                   'post': slice(min(N_spokes - 1, int(60 / st)), min(N_spokes, int(120 / st)))}
        acc = {k: np.zeros((args.images_per_slab, base_res, base_res), np.float32) for k in windows}
        for c in range(N_coils):
            print(f'\r> preview: coil {c + 1}/{N_coils}', end='', flush=True)
            kz = load_kz(dset, c, args.images_per_slab, args.center_partition)
            for name, w in windows.items():
                n = w.stop - w.start
                with device:
                    k = sp.to_device(kz[:, w] * dcf[w], device)
                    img = sp.nufft_adjoint(k, sp.to_device(traj[w], device),
                                           oshape=(args.images_per_slab, base_res, base_res))
                    acc[name] += sp.to_device(abs(img) ** 2) / n ** 2
                del k, img
                free_gpu()
    print()
    pre, post = (display(np.sqrt(acc[k])) for k in ('pre', 'post'))
    scale = np.percentile(post, 99.5)
    np.savez_compressed(out_file, pre=(pre / scale).astype(np.float16),
                        post=(post / scale).astype(np.float16),
                        pre_spokes=[windows['pre'].start, windows['pre'].stop],
                        post_spokes=[windows['post'].start, windows['post'].stop])
    print(f'> preview saved: {out_file}  (slices x rows x cols = {pre.shape})')


def display(img):
    """Same orientation as the DICOMs written by dcm_recon.py."""
    return np.flip(img, axis=(-2, -1))


def make_app(ksp, mps, cfg, device):
    """Build (don't run) the reconstruction. Returns (app, N_time, base_res)."""
    N_coils, N_spokes, N_samples = ksp.shape
    base_res = N_samples // 2
    spf = cfg['spf']
    N_time = N_spokes // spf          # leftover spokes are dropped
    n = N_time * spf

    k = ksp[:, :n].reshape(N_coils, N_time, spf, N_samples).transpose(1, 0, 2, 3)
    k = np.ascontiguousarray(k[:, None, None, :, None, :, :])  # (T,1,1,C,1,spf,S)
    traj = get_traj(N_spokes=spf, N_time=N_time, base_res=base_res)
    C = mps.reshape(1, 1, 1, N_coils, 1, base_res, base_res)

    kw = dict(lamda=cfg['lamda'], coord=traj, combine_echo=False,
              regu=cfg['regu'], max_iter=cfg['max_iter'],
              device=device, show_pbar=False, verbose=False)
    if cfg['regu'] == 'TIK':          # reference: plain least squares with CG
        kw.update(solver=None)
    else:
        kw.update(solver='ADMM', rho=cfg['rho'])
        if cfg['regu'] == 'TV':
            kw.update(regu_axes=list(cfg['regu_axes']))
        if cfg['regu'] == 'LLR':
            kw.update(blk_shape=tuple(cfg['blk_shape']), blk_strides=tuple(cfg['blk_shape']))

    with quiet():
        a = app.HighDimensionalRecon(k, C, **kw)
    return a, N_time, base_res


def recon(ksp, mps, cfg, device):
    """One reconstruction. Returns magnitude images (N_time, Ny, Nx), display orientation."""
    a, N_time, base_res = make_app(ksp, mps, cfg, device)
    with quiet():
        R = a.run()
    R = np.abs(sp.to_device(R)).reshape(N_time, base_res, base_res)
    free_gpu()
    return display(R)


def cfg_key(cfg):
    key = f"spf{cfg['spf']}_lam{cfg['lamda']:g}_it{cfg['max_iter']}_rho{cfg['rho']:g}_{cfg['regu']}"
    if cfg['regu'] == 'TV':
        key += 'ax' + '_'.join(str(a) for a in cfg['regu_axes'])
    if cfg['regu'] == 'LLR':
        key += 'blk' + 'x'.join(str(b) for b in cfg['blk_shape'])
    return key


def cfg_label(cfg, base):
    parts = [f"spf={cfg['spf']}", f"λ={cfg['lamda']:g}"]
    if cfg['max_iter'] != base['max_iter']:
        parts.append(f"it={cfg['max_iter']}")
    if cfg['rho'] != base['rho']:
        parts.append(f"ρ={cfg['rho']:g}")
    if cfg['regu'] == 'LLR':
        parts.append('LLR')
    elif list(cfg['regu_axes']) != [0]:
        parts.append('TV t+xy')
    return ', '.join(parts)


def frame_times(N_time, spf, spoke_time):
    """Centre time of each frame and its duration (s)."""
    dur = spf * spoke_time
    return (np.arange(N_time) + 0.5) * dur, dur


def roi_curve(imgs, roi):
    r0, r1, c0, c1 = roi
    return imgs[:, r0:r1, c0:c1].mean(axis=(1, 2))


def metrics(imgs, cfg, args):
    t, dur = frame_times(imgs.shape[0], cfg['spf'], args.spoke_time)
    s = roi_curve(imgs, args.roi)
    pre = (t + dur / 2) <= args.injection if args.injection >= 0 else np.ones_like(t, bool)
    s0 = s[pre].mean() if pre.any() else s[0]
    rel = (s - s0) / s0
    m = dict(frames=len(t), frame_sec=round(dur, 2))
    m['baseline_cv'] = s[pre].std() / s[pre].mean() if pre.sum() >= 2 else np.nan
    m['peak_enh'] = rel.max()
    m['t_half'] = t[np.argmax(rel >= rel.max() / 2)] if rel.max() > 0 else np.nan
    m['temporal_cv'] = s.std() / s.mean()
    if args.bg:
        m['bg_ratio'] = roi_curve(imgs, args.bg).mean() / s.mean()
    return m, t, s, rel


# =====================================================================================
# plotting
# =====================================================================================
def draw_roi(ax, roi, color):
    import matplotlib.patches as patches
    r0, r1, c0, c1 = roi
    ax.add_patch(patches.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
                                   fill=False, edgecolor=color, linewidth=1))


def plot_frames(path, ref, results, args, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n_t = len(args.times)
    ncol = 1 + n_t + 1
    fig, axes = plt.subplots(len(results), ncol, figsize=(2.3 * ncol, 2.4 * len(results)),
                             squeeze=False)
    for row, (label, cfg, imgs) in enumerate(results):
        t, _ = frame_times(imgs.shape[0], cfg['spf'], args.spoke_time)
        vmax = np.percentile(imgs, 99.5)
        ax = axes[row, 0]
        ax.imshow(ref, cmap='gray', vmin=0, vmax=np.percentile(ref, 99.5))
        ax.set_title('reference (288 spokes)' if row == 0 else '', fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        if args.bg:
            draw_roi(ax, args.bg, 'cyan')
        draw_roi(ax, args.roi, 'red')
        for j, target in enumerate(args.times):
            i = int(np.argmin(abs(t - target)))
            ax = axes[row, 1 + j]
            ax.imshow(imgs[i], cmap='gray', vmin=0, vmax=vmax)
            ax.set_title(f'frame {i}, t={t[i]:.0f}s', fontsize=8)
            draw_roi(ax, args.roi, 'red')
        # subtraction: frame closest to the 2nd-to-last requested time minus frame 0
        i = int(np.argmin(abs(t - args.times[-2]))) if n_t >= 2 else imgs.shape[0] - 1
        ax = axes[row, -1]
        ax.imshow(np.maximum(imgs[i] - imgs[0], 0), cmap='gray', vmin=0, vmax=vmax * 0.5)
        ax.set_title(f'subtraction F{i}-F0', fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_curves(path, results, args, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for label, cfg, imgs in results:
        m, t, s, rel = metrics(imgs, cfg, args)
        _, dur = frame_times(imgs.shape[0], cfg['spf'], args.spoke_time)
        # horizontal bars show how long each frame lasts (temporal blurring)
        a1.errorbar(t, s, xerr=dur / 2, marker='o', ms=3, capsize=2, label=label)
        a2.errorbar(t, rel * 100, xerr=dur / 2, marker='o', ms=3, capsize=2, label=label)
    for a in (a1, a2):
        if args.injection >= 0:
            a.axvline(args.injection, color='k', ls='--', lw=1, label='injection')
        a.set_xlabel('time (s)')
        a.grid(alpha=0.3)
    a1.set_ylabel('mean ROI signal (a.u.)')
    a1.set_title('ROI signal')
    a2.set_ylabel('relative enhancement (%)')
    a2.set_title('(S - S_baseline) / S_baseline')
    a2.legend(fontsize=7, loc='best')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# =====================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='case folder, e.g. fastMRI_breast_010_2')
    p.add_argument('--data', default=None, help='raw .h5 inside --dir [default: <dir name>.h5]')
    p.add_argument('--preview', action='store_true',
                   help='only write <out>/preview.npz (fast gridding of every slice) to find slice + ROI')
    p.add_argument('--slice', type=int, default=None,
                   help='0-based slice index in the 192-image slab (same as dce_recon.py --slice_idx)')
    p.add_argument('--roi', type=int, nargs=4, default=None, metavar=('ROW0', 'ROW1', 'COL0', 'COL1'),
                   help='lesion rectangle in DICOM orientation: rows ROW0:ROW1, columns COL0:COL1')
    p.add_argument('--bg', type=int, nargs=4, default=None, metavar=('ROW0', 'ROW1', 'COL0', 'COL1'),
                   help='optional background (air) rectangle to measure streaks')
    p.add_argument('--experiments', nargs='+', default=['spokes'],
                   help='spokes, lamda, iters, rho, regu, or exact names (lamda_spf9, regu_llr, ...), or all')
    p.add_argument('--out', default=None, help='output folder [default: <dir>/sweep_slice<N>]')
    # baseline (what is held fixed while one parameter changes)
    p.add_argument('--base-spokes', type=int, default=36)
    p.add_argument('--base-lamda', type=float, default=1e-3)
    p.add_argument('--base-iters', type=int, default=10)
    p.add_argument('--base-rho', type=float, default=0.1)
    p.add_argument('--lamda-spokes', type=int, nargs='+', default=[9, 72],
                   help='spokes-per-frame values for which the lambda sweep is repeated')
    p.add_argument('--blk', type=int, nargs=2, default=[8, 8], help='LLR block shape')
    # acquisition
    p.add_argument('--images-per-slab', type=int, default=192)
    p.add_argument('--center-partition', type=int, default=31)
    p.add_argument('--spoke-time', type=float, default=150 / 288, help='seconds per spoke [~0.52]')
    p.add_argument('--injection', type=float, default=30,
                   help='contrast injection time in s (segment 2: 30). Use -1 for segment 1')
    p.add_argument('--times', type=float, nargs='+', default=[15, 45, 90, 140],
                   help='times (s) of the frames shown in sweep_frames.png')
    p.add_argument('--ref-iters', type=int, default=30, help='CG iterations for the reference')
    p.add_argument('--conv-iters', type=int, default=200,
                   help='iterations of the long runs in the convergence experiments [200]')
    args = p.parse_args()

    data = args.data or os.path.basename(os.path.normpath(args.dir)) + '.h5'
    device = pick_device()

    if args.preview:
        out = args.out or os.path.join(args.dir, 'sweep')
        os.makedirs(out, exist_ok=True)
        preview_volume(os.path.join(args.dir, data), os.path.join(out, 'preview.npz'), args, device)
        return
    if args.slice is None or args.roi is None:
        raise SystemExit('--slice and --roi are required (run --preview first to find them)')

    out = args.out or os.path.join(args.dir, f'sweep_slice{args.slice:03d}')
    cache = os.path.join(out, 'cache')
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(out, 'sweep_args.json'), 'w') as fh:   # lets the notebook reuse this slice
        json.dump(dict(slice=args.slice, roi=args.roi, bg=args.bg, injection=args.injection), fh)

    base = dict(spf=args.base_spokes, lamda=args.base_lamda, max_iter=args.base_iters,
                rho=args.base_rho, regu='TV', regu_axes=[0], blk_shape=list(args.blk))
    experiments, aliases = build_experiments(base, args)

    conv_all = ['conv_rho', 'conv_long', 'conv_lamda']
    conv_names = [n for e in args.experiments for n in (conv_all if e == 'convergence' else [e])
                  if n in conv_all]
    names = []
    for e in args.experiments:
        if e == 'convergence' or e in conv_all:
            continue
        if e == 'all':
            names += list(experiments)
        elif e in aliases:
            names += aliases[e]
        elif e in experiments:
            names.append(e)
        else:
            raise SystemExit(f'unknown experiment {e!r}. Choose from: '
                             f'{sorted(list(experiments) + list(aliases) + conv_all + ["convergence"])}')
    names = list(dict.fromkeys(names))

    # ---- data for one slice (cached) -------------------------------------------------
    ksp_file = os.path.join(cache, 'ksp_slice.npy')
    if os.path.exists(ksp_file):
        ksp = np.load(ksp_file)
    else:
        t0 = time.time()
        ksp = load_slice(os.path.join(args.dir, data), args.slice,
                         args.images_per_slab, args.center_partition)
        np.save(ksp_file, ksp)
        print(f'> slice {args.slice} loaded in {time.time() - t0:.0f}s')
    N_spokes = ksp.shape[1]
    print('> slice k-space', ksp.shape)

    # ---- coil maps: once ----------------------------------------------------------------
    mps_file = os.path.join(cache, 'coil_maps.npy')
    if os.path.exists(mps_file):
        mps = np.load(mps_file)
    else:
        t0 = time.time()
        mps = get_coil(ksp, device=device)
        np.save(mps_file, mps)
        free_gpu()
        print(f'> coil maps computed once in {time.time() - t0:.0f}s')

    # ---- reference: all spokes in one frame ---------------------------------------------
    ref_file = os.path.join(cache, 'reference.npy')
    if os.path.exists(ref_file):
        ref = np.load(ref_file)
    else:
        t0 = time.time()
        ref = recon(ksp, mps, dict(base, spf=N_spokes, lamda=0, regu='TIK',
                                   max_iter=args.ref_iters), device)[0]
        np.save(ref_file, ref)
        print(f'> reference ({N_spokes} spokes, 1 frame) in {time.time() - t0:.0f}s')

    # ---- convergence experiments (convergence.py) ---------------------------------------
    if conv_names:
        from convergence import run_convergence
        run_convergence(list(dict.fromkeys(conv_names)), ksp, mps, ref, base, args, out, cache, device)

    # ---- experiments --------------------------------------------------------------------
    for name in names:
        cfgs = experiments[name]
        print(f'\n========== experiment {name}: {len(cfgs)} configs ==========')
        results, rows = [], []
        for cfg in cfgs:
            if N_spokes // cfg['spf'] < 1:
                print(f'  skip spf={cfg["spf"]}: more than {N_spokes} spokes')
                continue
            f = os.path.join(cache, cfg_key(cfg) + '.npz')
            if os.path.exists(f):
                d = np.load(f)
                imgs, sec = d['imgs'], float(d['seconds'])
                print(f'  {cfg_key(cfg)}: cached')
            else:
                t0 = time.time()
                imgs = recon(ksp, mps, cfg, device)
                sec = time.time() - t0
                np.savez_compressed(f, imgs=imgs, seconds=sec)
                print(f'  {cfg_key(cfg)}: {imgs.shape[0]} frames, {sec:.0f}s')
            label = cfg_label(cfg, base)
            results.append((label, cfg, imgs))
            m, _, _, _ = metrics(imgs, cfg, args)
            rows.append(dict(config=label, key=cfg_key(cfg), **m, seconds=round(sec, 1)))

        if not results:
            continue
        last = results[-1][2]
        for row, (_, _, imgs) in zip(rows, results):
            row['diff_vs_last'] = (np.linalg.norm(imgs - last) / np.linalg.norm(last)
                                   if imgs.shape == last.shape else np.nan)

        exp_dir = os.path.join(out, name)
        os.makedirs(exp_dir, exist_ok=True)
        title = f'{os.path.basename(os.path.normpath(args.dir))} | slice {args.slice} | {name}'
        plot_frames(os.path.join(exp_dir, 'sweep_frames.png'), ref, results, args, title)
        plot_curves(os.path.join(exp_dir, 'sweep_curves.png'), results, args, title)

        cols = ['config', 'frames', 'frame_sec', 'baseline_cv', 'peak_enh', 't_half',
                'temporal_cv'] + (['bg_ratio'] if args.bg else []) + ['diff_vs_last', 'seconds', 'key']
        with open(os.path.join(exp_dir, 'sweep_metrics.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f'{r[k]:.4g}' if isinstance(r[k], float) else r[k]) for k in cols})

        npz = {'reference': ref, 'roi': np.array(args.roi), 'spoke_time': args.spoke_time}
        for i, (label, cfg, imgs) in enumerate(results):
            t, _ = frame_times(imgs.shape[0], cfg['spf'], args.spoke_time)
            npz[f'cfg{i}_imgs'] = imgs
            npz[f'cfg{i}_times'] = t
            npz[f'cfg{i}_label'] = np.array(label)
        np.savez_compressed(os.path.join(exp_dir, 'sweep_results.npz'), **npz)

        print(f'\n{name}:')
        print('  ' + ' | '.join(f'{c:>12}' for c in cols[:-1]))
        for r in rows:
            print('  ' + ' | '.join(f'{r[c]:>12.4g}' if isinstance(r[c], float) else f'{str(r[c]):>12}'
                                    for c in cols[:-1]))
        print(f'  -> {exp_dir}')


if __name__ == '__main__':
    main()
