"""Signal <-> concentration for a spoiled gradient echo (SPGR / VIBE), steady state.

    S = M0 sin(a) (1 - E1) / (1 - cos(a) E1),   E1 = exp(-TR R1),   R1 = R1_0 + r1 C

M0 is eliminated with the pre-contrast baseline S0 and an assumed T1_0, so only the ratio S/S0 is used.
Every constant here is an ASSUMPTION that must be logged; defaults live in config/study.yaml.
"""
import numpy as np


def spgr(R1, tr, flip_deg, m0=1.0):
    a = np.deg2rad(flip_deg)
    E1 = np.exp(-tr * np.asarray(R1, float))
    return m0 * np.sin(a) * (1 - E1) / (1 - np.cos(a) * E1)


def conc_to_signal(C, t1_0, r1, tr, flip_deg, s0=1.0):
    """Signal for concentration C (mM), scaled so that C = 0 gives s0."""
    R1_0 = 1.0 / t1_0
    m0 = s0 / spgr(R1_0, tr, flip_deg)
    return spgr(R1_0 + r1 * np.asarray(C, float), tr, flip_deg, m0)


def signal_to_conc(S, s0, t1_0, r1, tr, flip_deg):
    """Concentration (mM) from signal S and baseline s0. Returns NaN where the signal is not
    reachable by the SPGR equation (noise above the saturation limit, or S <= 0)."""
    a = np.deg2rad(flip_deg)
    R1_0 = 1.0 / t1_0
    m0 = s0 / spgr(R1_0, tr, flip_deg)
    A = np.asarray(S, float) / (m0 * np.sin(a))
    with np.errstate(divide='ignore', invalid='ignore'):
        E1 = (1 - A) / (1 - A * np.cos(a))
        R1 = -np.log(E1) / tr
    C = (R1 - R1_0) / r1
    return np.where((E1 > 0) & (E1 < 1) & np.isfinite(C), C, np.nan)


def blood_to_plasma(Cb, hct):
    """Contrast agent stays in plasma: Cp = Cb / (1 - Hct)."""
    return np.asarray(Cb, float) / (1 - hct)
