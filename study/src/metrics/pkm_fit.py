"""Two-compartment exchange model (2CXM) fitted to tissue concentration curves.

Parameters (internal units): Fp plasma flow [1/s], PS permeability-surface product [1/s],
vp plasma volume fraction, ve extravascular-extracellular volume fraction.
Reported: Fp and PS in mL/100 mL/min (x 6000), Ktrans = Fp (1 - exp(-PS/Fp)) in 1/min.

Impulse response (Sourbron & Buckley 2011, MRM 66:735):
    Tp = vp / (Fp + PS),  Te = ve / PS,  Tb = vp / Fp
    K+- = 1/2 [ (1/Tp + 1/Te) +- sqrt((1/Tp + 1/Te)^2 - 4 / (Te Tb)) ]
    E-  = (K+ - 1/Tb) / (K+ - K-)
    IRF(t) = Fp [ exp(-K+ t) + E- (exp(-K- t) - exp(-K+ t)) ]
Its integral equals vp + ve (central volume theorem); tests check that.

The measured frame value is modelled as the MEAN of the model over the frame's acquisition window
(frames are not instantaneous samples). The AIF is the measured (frame-averaged) arterial curve
interpolated onto a fine grid, which is exactly where long frames lose information.
"""
import numpy as np
from scipy.optimize import least_squares

PARAMS = ['Fp', 'PS', 'vp', 've']
LOWER = np.array([1e-4, 1e-5, 1e-3, 1e-2])   # Fp, PS in 1/s
UPPER = np.array([0.1, 0.05, 0.5, 0.9])
DT = 0.1                                      # s, fine simulation grid


def irf_2cxm(t, Fp, PS, vp, ve):
    Tp, Te, Tb = vp / (Fp + PS), ve / PS, vp / Fp
    s = 1 / Tp + 1 / Te
    disc = np.sqrt(max(s * s - 4 / (Te * Tb), 0.0))
    kp, km = 0.5 * (s + disc), 0.5 * (s - disc)
    em = (kp - 1 / Tb) / (kp - km) if kp != km else 0.0
    return Fp * (np.exp(-kp * t) + em * (np.exp(-km * t) - np.exp(-kp * t)))


def ktrans(Fp, PS):
    return Fp * (1 - np.exp(-PS / Fp))


def parker_aif(t, t0, hct=0.42):
    """Population AIF (Parker et al. 2006, MRM 56:993), blood concentration in mM for a standard
    0.1 mmol/kg dose, returned as PLASMA concentration; t and t0 in seconds. [ASSUMPTION] that this
    shape and amplitude apply to gadobutrol in this cohort."""
    tm = (np.asarray(t, float) - t0) / 60.0
    A1, A2, T1, T2, s1, s2 = 0.809, 0.330, 0.17046, 0.365, 0.0563, 0.132
    al, be, s, tau = 1.050, 0.1685, 38.078, 0.483
    cb = (A1 / (s1 * np.sqrt(2 * np.pi)) * np.exp(-(tm - T1) ** 2 / (2 * s1 ** 2))
          + A2 / (s2 * np.sqrt(2 * np.pi)) * np.exp(-(tm - T2) ** 2 / (2 * s2 ** 2))
          + al * np.exp(-be * tm) / (1 + np.exp(-s * (tm - tau))))
    cb = np.where(tm >= 0, cb, 0.0)
    return cb / (1 - hct)


def tissue_fine(aif_fine, p, delay=0.0):
    """Tissue concentration on the fine grid (spacing DT) for plasma AIF samples `aif_fine`."""
    n = len(aif_fine)
    t = np.arange(n) * DT
    a = np.interp(t - delay, t, aif_fine, left=0.0) if delay else aif_fine
    return np.convolve(a, irf_2cxm(t, *p))[:n] * DT


def frame_average(fine, edges):
    """Mean of a fine-grid curve over each frame window (edges: (n_frames, 2) in s)."""
    t = np.arange(len(fine)) * DT
    out = np.empty(len(edges))
    for i, (a, b) in enumerate(edges):
        m = (t >= a) & (t < b)
        out[i] = fine[m].mean() if m.any() else np.interp((a + b) / 2, t, fine)
    return out


def simulate(p, edges, aif_fn, delay=0.0):
    """Frame-averaged tissue curve for parameters p, with aif_fn(t_fine) the TRUE plasma AIF."""
    t_end = edges[-1, 1]
    t = np.arange(0, t_end + DT, DT)
    return frame_average(tissue_fine(aif_fn(t), p, delay), edges)


def fit_2cxm(ct, edges, aif_frames, fit_delay=True, max_delay=15.0, n_starts=8, seed=0):
    """Fit the 2CXM to frame-averaged tissue concentrations `ct`, given the frame-averaged plasma
    AIF `aif_frames` (same frames). Bounded least squares with multi-start (seeded).
    Returns dict with parameters in reporting units, residual RMS, success flag."""
    ct, aif_frames = np.asarray(ct, float), np.asarray(aif_frames, float)
    ok = np.isfinite(ct) & np.isfinite(aif_frames)
    if ok.sum() < 6:
        return dict(success=False, reason='fewer than 6 finite frames')
    centers = edges.mean(axis=1)
    t = np.arange(0, edges[-1, 1] + DT, DT)
    aif_fine = np.interp(t, centers[ok], aif_frames[ok], left=0.0)   # what a real fit can know

    lo = np.append(np.log(LOWER), 0.0) if fit_delay else np.log(LOWER)
    hi = np.append(np.log(UPPER), max_delay) if fit_delay else np.log(UPPER)

    def model(x):
        p = np.exp(x[:4])
        return frame_average(tissue_fine(aif_fine, p, x[4] if fit_delay else 0.0), edges)

    def resid(x):
        r = (model(x) - ct)[ok]
        p = np.exp(x[:4])
        penalty = max(p[2] + p[3] - 1.0, 0.0) * 10 * (np.abs(ct[ok]).max() + 1e-9)  # vp + ve <= 1
        return np.append(r, penalty)

    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        x0 = lo + (hi - lo) * (rng.uniform(0.2, 0.8, len(lo)) if k else 0.5)
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), method='trf', x_scale='jac')
        except (ValueError, FloatingPointError):   # keep going, report if every start fails
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return dict(success=False, reason='all starts failed')
    Fp, PS, vp, ve = np.exp(best.x[:4])
    rms = float(np.sqrt(np.mean(best.fun[:-1] ** 2)))
    tol = 1e-3 * (hi - lo)
    at_bound = bool(np.any((best.x - lo < tol) | (hi - best.x < tol)))
    return dict(success=bool(best.success), Fp=Fp * 6000, PS=PS * 6000, vp=vp, ve=ve,
                Ktrans=ktrans(Fp, PS) * 60, delay=float(best.x[4]) if fit_delay else 0.0,
                rms=rms, at_bound=at_bound)
