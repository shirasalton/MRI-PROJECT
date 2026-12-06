"""Convergence experiments for the temporal-TV / LLR reconstruction (called from param_sweep.py).

  conv_rho   (A) One fixed problem (TV in time, lambda=1e-3, 36 spokes/frame) solved with several
                 ADMM rho values for --conv-iters iterations. Every iteration records
                   residual  = ||G x - z|| / ||G x||        (constraint gap; 0 at the solution)
                   change    = ||x_k - x_k-1|| / ||x_k||    (the image stops moving)
                   objective = 1/2 ||A x - y||^2 + lambda ||G x||_1   (TV only)
                 and the images of the different rho values are compared at 10/20/50/100/200
                 iterations: if rho only changes the speed, their difference goes to 0.
                 The rho that converges fastest (residual and change at iteration 50) is saved
                 and used by B and C.
  conv_long  (B) The best settings of the earlier sweeps, with the chosen rho, for --conv-iters
                 iterations; metrics after 10 iterations (as before) vs after the long run.
  conv_lamda (C) lambda sweep (TV in time, 36 spokes) after 10 iterations vs after the long run.

Every run is cached in <out>/cache, so a crash or a dead runtime only loses the run in progress.
Output per experiment in <out>/<name>/: figures (*.png), sweep_metrics.csv (+ conv_traces.csv /
conv_agreement.csv for A), read by sweep_explain.py for the plain-language summary in the notebook.
"""
import csv
import json
import math
import os
import time

import numpy as np
import sigpy as sp

from param_sweep import (cfg_key, display, free_gpu, frame_times, make_app, metrics,
                         plot_frames, quiet, roi_curve)

# ===== settings: edit here =====================================================================
CONV_RHOS = [0.01, 0.03, 0.1, 0.3, 1]
CONV_PROBLEM = dict(spf=36, lamda=1e-3, regu='TV', regu_axes=[0])          # experiment A
LONG_RUNS = [                                                              # experiment B
    ('tv_t_spf36', dict(spf=36, lamda=1e-3, regu='TV', regu_axes=[0])),
    ('tv_txy_spf36', dict(spf=36, lamda=1e-3, regu='TV', regu_axes=[0, -2, -1])),
    ('llr_spf36', dict(spf=36, lamda=1e-1, regu='LLR')),
    ('tv_t_spf9', dict(spf=9, lamda=1e-3, regu='TV', regu_axes=[0])),
]
CONV_LAMDAS = [1e-4, 1e-3, 3e-3, 1e-2]                                     # experiment C
SHORT = 10   # "as before": the number of iterations used in the earlier sweeps


def snapshot_iters(n):
    return sorted(set([s for s in (SHORT, 20, 50, 100, 200) if s < n] + [n]))


# ===== one traced run ==========================================================================
def recon_traced(ksp, mps, cfg, device, snaps):
    """Run ADMM iteration by iteration, recording residual / change / objective each iteration
    and the image (display orientation) at the iterations in `snaps`."""
    a, N_time, base_res = make_app(ksp, mps, cfg, device)
    alg, xp = a.alg, device.xp
    tr = {'residual': [], 'change': [], 'objective': []}
    images = {}
    with device:
        x_prev = alg.x.copy()
        while not alg.done():
            with quiet():
                alg.update()
            x = alg.x
            Gx = a.G(x)
            n_Gx = float(xp.linalg.norm(Gx))
            tr['residual'].append(float(xp.linalg.norm(Gx - alg.z)) / max(n_Gx, 1e-30))
            tr['change'].append(float(xp.linalg.norm(x - x_prev)) / max(float(xp.linalg.norm(x)), 1e-30))
            if cfg['regu'] == 'TV':
                r = a.A(x) - a.y
                tr['objective'].append(0.5 * float(xp.linalg.norm(r)) ** 2
                                       + cfg['lamda'] * float(xp.sum(xp.abs(Gx))))
            else:   # the LLR penalty (sum of block singular values) is not tracked
                tr['objective'].append(math.nan)
            x_prev = x.copy()
            if alg.iter in snaps:
                img = np.abs(sp.to_device(x * a.scale)).reshape(N_time, base_res, base_res)
                images[alg.iter] = display(img)
    free_gpu()
    return tr, images


def get_run(ksp, mps, cfg, n, device, cache):
    """Cached traced run of `cfg` for n iterations -> (traces, {iteration: images}, seconds)."""
    cfg = dict(cfg, max_iter=n)
    snaps = snapshot_iters(n)
    f = os.path.join(cache, 'conv_' + cfg_key(cfg) + '.npz')
    if os.path.exists(f):
        d = np.load(f)
        print(f'  {cfg_key(cfg)}: cached')
        return ({k: list(d['tr_' + k]) for k in ('residual', 'change', 'objective')},
                {int(s): d[f'img_{s}'] for s in d['snaps']}, float(d['seconds']))
    t0 = time.time()
    print(f'  {cfg_key(cfg)}: running {n} iterations ...', flush=True)
    tr, images = recon_traced(ksp, mps, cfg, device, snaps)
    sec = time.time() - t0
    np.savez_compressed(f, snaps=np.array(sorted(images)), seconds=sec,
                        **{'tr_' + k: np.array(v) for k, v in tr.items()},
                        **{f'img_{s}': im for s, im in images.items()})
    print(f'  {cfg_key(cfg)}: done in {sec / 60:.1f} min ({sec / n:.1f} s/iteration)')
    return tr, images, sec


def rel_diff(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def write_csv(path, rows, cols):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{r[k]:.5g}' if isinstance(r.get(k), float) else r.get(k, '')) for k in cols})


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


# ===== experiment A ============================================================================
def exp_rho(ksp, mps, base, args, out, cache, device):
    n = args.conv_iters
    exp_dir = os.path.join(out, 'conv_rho')
    os.makedirs(exp_dir, exist_ok=True)
    print(f'\n========== conv_rho: {len(CONV_RHOS)} rho values x {n} iterations ==========')
    runs = {}
    for rho in CONV_RHOS:
        runs[rho] = get_run(ksp, mps, dict(base, **CONV_PROBLEM, rho=rho), n, device, cache)

    # best rho: smallest residual and change at iteration 50 (geometric mean of the two)
    at = min(50, n) - 1
    score = {rho: math.sqrt(r[0]['residual'][at] * r[0]['change'][at]) for rho, r in runs.items()}
    best = min(score, key=score.get)
    json.dump({'best_rho': best, 'scored_at_iteration': at + 1, 'score': score},
              open(os.path.join(exp_dir, 'best_rho.json'), 'w'), indent=1)

    # agreement between the rho values at each snapshot (largest pairwise relative difference)
    agree = []
    for s in snapshot_iters(n):
        ims = [runs[r][1][s] for r in CONV_RHOS]
        worst = max(rel_diff(ims[i], ims[j]) for i in range(len(ims)) for j in range(len(ims)) if i != j)
        agree.append(dict(iteration=s, max_diff=worst,
                          diff_to_best_final=max(rel_diff(runs[r][1][s], runs[best][1][n]) for r in CONV_RHOS)))
    write_csv(os.path.join(exp_dir, 'conv_agreement.csv'), agree, ['iteration', 'max_diff', 'diff_to_best_final'])

    rows = []
    for rho, (tr, ims, sec) in runs.items():
        m, _, _, _ = metrics(ims[n], dict(base, **CONV_PROBLEM), args)
        rows.append(dict(config=f'rho={rho:g}', rho=rho, iters=n,
                         res_50=tr['residual'][at], chg_50=tr['change'][at],
                         res_end=tr['residual'][-1], chg_end=tr['change'][-1], obj_end=tr['objective'][-1],
                         best='yes' if rho == best else '', **m, seconds=round(sec, 1),
                         key=cfg_key(dict(base, **CONV_PROBLEM, rho=rho, max_iter=n))))
    cols = ['config', 'rho', 'iters', 'res_50', 'chg_50', 'res_end', 'chg_end', 'obj_end', 'best',
            'frames', 'frame_sec', 'baseline_cv', 'peak_enh', 't_half', 'temporal_cv'] + \
           (['bg_ratio'] if args.bg else []) + ['seconds', 'key']
    write_csv(os.path.join(exp_dir, 'sweep_metrics.csv'), rows, cols)

    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    obj_min = min(min(r[0]['objective']) for r in runs.values())
    for rho, (tr, _, _) in runs.items():
        it = np.arange(1, len(tr['residual']) + 1)
        lw = 2.5 if rho == best else 1.2
        axes[0].semilogy(it, tr['residual'], lw=lw, label=f'ρ={rho:g}' + (' (best)' if rho == best else ''))
        axes[1].semilogy(it, tr['change'], lw=lw)
        obj = np.array(tr['objective'])
        axes[2].semilogy(it, (obj - obj_min) / abs(obj_min) + 1e-9, lw=lw)
    axes[0].set_title('constraint gap  ||Gx − z|| / ||Gx||')
    axes[1].set_title('image change  ||x_k − x_k−1|| / ||x_k||')
    axes[2].set_title('objective − lowest value (relative)')
    for ax in axes:
        ax.set_xlabel('iteration'); ax.grid(alpha=0.3, which='both')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'A: ADMM convergence for different ρ (TV in time, λ={CONV_PROBLEM["lamda"]:g}, '
                 f'{CONV_PROBLEM["spf"]} spokes/frame)')
    fig.tight_layout(); fig.savefig(os.path.join(exp_dir, 'A_rho_convergence.png'), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.semilogy([a['iteration'] for a in agree], [a['max_diff'] * 100 for a in agree], 'o-',
                label='largest difference between two ρ values')
    ax.axhline(2, color='g', ls='--', lw=1, label='2% (≈ the same image)')
    ax.set_xlabel('iterations'); ax.set_ylabel('relative image difference (%)')
    ax.set_title('A: do the different ρ values reach the same image?')
    ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(exp_dir, 'A_rho_agreement.png'), dpi=110); plt.close(fig)

    print(f'  best rho = {best:g}; largest difference between rho values: ' +
          ', '.join(f'{a["iteration"]} it: {a["max_diff"] * 100:.1f}%' for a in agree))
    print(f'  -> {exp_dir}')
    return best


def best_rho(ksp, mps, base, args, out, cache, device):
    f = os.path.join(out, 'conv_rho', 'best_rho.json')
    if os.path.exists(f):
        return json.load(open(f))['best_rho']
    print('(running experiment A first, to choose rho)')
    return exp_rho(ksp, mps, base, args, out, cache, device)


# ===== experiments B and C =====================================================================
def short_vs_long(name, configs, title, ksp, mps, ref, base, args, out, cache, device):
    """configs: list of (label, cfg). Runs each for --conv-iters, compares iteration 10 with the end."""
    n = args.conv_iters
    rho = best_rho(ksp, mps, base, args, out, cache, device)
    exp_dir = os.path.join(out, name)
    os.makedirs(exp_dir, exist_ok=True)
    print(f'\n========== {name}: {len(configs)} settings x {n} iterations, rho={rho:g} ==========')
    rows, frames, curves = [], [], []
    for label, c in configs:
        cfg = dict(base, **c, rho=rho)
        _, ims, sec = get_run(ksp, mps, cfg, n, device, cache)
        short, long_ = ims[min(SHORT, n)], ims[n]
        d = rel_diff(short, long_)
        for it, im in ((min(SHORT, n), short), (n, long_)):
            m, t, s, rel = metrics(im, cfg, args)
            rows.append(dict(config=f'{label}, {it} it', setting=label, iters=it, **m,
                             img_diff=d, seconds=round(sec, 1), key=cfg_key(dict(cfg, max_iter=it))))
            frames.append((f'{label}\n{it} it', cfg, im))
        curves.append((label, cfg, short, long_))
    cols = ['config', 'setting', 'iters', 'frames', 'frame_sec', 'baseline_cv', 'peak_enh', 't_half',
            'temporal_cv'] + (['bg_ratio'] if args.bg else []) + ['img_diff', 'seconds', 'key']
    write_csv(os.path.join(exp_dir, 'sweep_metrics.csv'), rows, cols)

    plt = _plt()
    ncol = min(len(curves), 4)
    nrow = math.ceil(len(curves) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.9 * nrow), squeeze=False)
    for ax, (label, cfg, short, long_) in zip(axes.flat, curves):
        for im, it, style in ((short, min(SHORT, n), 'o--'), (long_, n, 'o-')):
            m, t, s, rel = metrics(im, cfg, args)
            ax.plot(t, rel * 100, style, ms=3, label=f'{it} iterations')
        if args.injection >= 0:
            ax.axvline(args.injection, color='k', ls=':', lw=1)
        ax.set_title(label, fontsize=9); ax.set_xlabel('time (s)'); ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(curves):]:
        ax.axis('off')
    axes[0, 0].set_ylabel('relative enhancement (%)'); axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'{title}: lesion enhancement after {min(SHORT, n)} vs {n} iterations (ρ={rho:g})')
    fig.tight_layout()
    fig.savefig(os.path.join(exp_dir, f'{name}_curves.png'), dpi=110); plt.close(fig)
    plot_frames(os.path.join(exp_dir, f'{name}_frames.png'), ref, frames, args, f'{title} (ρ={rho:g})')
    print(f'  -> {exp_dir}')


def run_convergence(names, ksp, mps, ref, base, args, out, cache, device):
    if 'conv_rho' in names:
        exp_rho(ksp, mps, base, args, out, cache, device)
    if 'conv_long' in names:
        short_vs_long('conv_long', LONG_RUNS, 'B: best settings, short vs long run',
                      ksp, mps, ref, base, args, out, cache, device)
    if 'conv_lamda' in names:
        configs = [(f'λ={l:g}', dict(CONV_PROBLEM, lamda=l)) for l in CONV_LAMDAS]
        short_vs_long('conv_lamda', configs, 'C: λ after convergence',
                      ksp, mps, ref, base, args, out, cache, device)
