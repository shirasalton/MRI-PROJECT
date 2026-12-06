"""Model-free kinetic metrics from relative enhancement RE = (S - S0) / S0 (no T1 needed).

All times in seconds, measured from the start of the dynamic segment; `t` are frame CENTRES and
`frame_dur` the frame length (see frame_times.py). Definitions (each one is a choice, logged in
docs/decisions.md):

  baseline S0   mean of frames that END before the injection time (no partial frames)
  onset         first time RE crosses `onset_thr` and stays above it for `persist` frames,
                linearly interpolated between the two frames around the crossing
  BAT           lesion onset (bolus arrival time in the lesion), s after scan start
  TTE           lesion onset - aortic onset  (ultrafast-DCE "time to enhancement")
  PE            peak enhancement = max RE (biased upwards by noise, more so for short frames)
  TTP           time of max RE - lesion onset
  MS            maximum slope = max over consecutive frames of dRE/dt, from onset to peak, in %/s
  IAUC60        integral of RE from lesion onset to onset + 60 s (trapezoid), in %*s
  SER_win       RE(late window) / RE(early window); the scan covers only ~2 min after injection, so
                this is NOT the clinical SER (early ~1.5-2 min vs late ~5-8 min). Exploratory.
  washout       slope of a line fit to RE from the peak to the end, in %/min. Exploratory, same caveat.
"""
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz


def baseline(S, t, frame_dur, t_inj):
    pre = (t + frame_dur / 2) <= t_inj
    if pre.sum() < 1:
        return np.nan, 0
    return float(np.mean(S[pre])), int(pre.sum())


def relative_enhancement(S, t, frame_dur, t_inj):
    s0, n = baseline(S, t, frame_dur, t_inj)
    return (np.asarray(S, float) - s0) / s0, s0, n


def onset_time(re, t, thr, persist=2):
    above = re >= thr
    for i in range(len(re)):
        if above[i:i + persist].all() and len(above[i:i + persist]) == persist:
            if i == 0:
                return float(t[0])
            r0, r1 = re[i - 1], re[i]
            f = (thr - r0) / (r1 - r0) if r1 != r0 else 0.0
            return float(t[i - 1] + f * (t[i] - t[i - 1]))
    return np.nan


def _interp_integral(re, t, a, b):
    if not (np.isfinite(a) and np.isfinite(b)) or b > t[-1]:
        return np.nan
    grid = np.concatenate([[a], t[(t > a) & (t < b)], [b]])
    return float(_trapz(np.interp(grid, t, re), grid))


def metrics(S, t, frame_dur, t_inj, aorta=None, onset_thr=0.1, aorta_thr=0.5, persist=2,
            iauc_window=60.0, early=(60.0, 90.0), late=(None, None)):
    """Dict of model-free metrics for one lesion curve S (and optional aortic curve)."""
    S, t = np.asarray(S, float), np.asarray(t, float)
    re, s0, n_base = relative_enhancement(S, t, frame_dur, t_inj)
    out = dict(s0=s0, n_baseline_frames=n_base)
    if not np.isfinite(s0) or s0 <= 0:
        return {**out, **{k: np.nan for k in ['bat', 'aorta_onset', 'tte', 'pe', 'ttp', 'ms', 'iauc60',
                                              'ser_win', 'washout']}}
    bat = onset_time(re, t, onset_thr, persist)
    out['bat'] = bat
    if aorta is not None:
        re_a, _, _ = relative_enhancement(np.asarray(aorta, float), t, frame_dur, t_inj)
        out['aorta_onset'] = onset_time(re_a, t, aorta_thr, persist)
    else:
        out['aorta_onset'] = np.nan
    out['tte'] = bat - out['aorta_onset']
    ip = int(np.argmax(re))
    out['pe'] = float(re[ip] * 100)
    out['ttp'] = float(t[ip] - bat) if np.isfinite(bat) else np.nan
    if np.isfinite(bat):
        i0 = max(int(np.searchsorted(t, bat)) - 1, 0)
        seg = slice(i0, max(ip, i0 + 1) + 1)
        slopes = np.diff(re[seg]) / np.diff(t[seg])
        out['ms'] = float(np.max(slopes) * 100) if slopes.size else np.nan
        out['iauc60'] = _interp_integral(re * 100, t, bat, bat + iauc_window)
    else:
        out['ms'] = out['iauc60'] = np.nan
    e = (t >= t_inj + early[0]) & (t <= t_inj + early[1])
    lo = late[0] if late[0] is not None else t_inj + early[1]
    hi = late[1] if late[1] is not None else t[-1]
    l = (t > lo) & (t <= hi)
    out['ser_win'] = float(re[l].mean() / re[e].mean()) if e.any() and l.any() and re[e].mean() > 0 else np.nan
    tail = t >= t[ip]
    out['washout'] = float(np.polyfit(t[tail] / 60, re[tail] * 100, 1)[0]) if tail.sum() >= 3 else np.nan
    return out
