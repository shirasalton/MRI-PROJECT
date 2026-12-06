import numpy as np
import pytest
from src.metrics.frame_times import frame_edges
from src.metrics.pkm_fit import irf_2cxm, ktrans, parker_aif, simulate, frame_average, fit_2cxm, DT

SPOKE = 150 / 288
TRUE = dict(Fp=0.6 / 60, PS=0.15 / 60, vp=0.08, ve=0.30)      # Fp 60, PS 15 mL/100mL/min (malignant-like)
AIF = lambda t: parker_aif(t, t0=32.0)


def test_irf_area_equals_vp_plus_ve():
    t = np.arange(0, 20000, 0.5)
    area = np.trapezoid(irf_2cxm(t, *TRUE.values()), t) if hasattr(np, 'trapezoid') else np.trapz(irf_2cxm(t, *TRUE.values()), t)
    assert abs(area - (TRUE['vp'] + TRUE['ve'])) < 1e-3


def test_irf_starts_at_Fp():
    assert np.isclose(irf_2cxm(np.array([0.0]), *TRUE.values())[0], TRUE['Fp'])


def test_ktrans_limits():
    assert np.isclose(ktrans(1.0, 1e-6), 1e-6, rtol=1e-3)     # permeability-limited: Ktrans ~ PS
    assert np.isclose(ktrans(1e-6, 1.0), 1e-6, rtol=1e-3)     # flow-limited: Ktrans ~ Fp


def _fit_at(spf, noise, seed):
    e = frame_edges(288 // spf, spf, SPOKE)
    ct = simulate(list(TRUE.values()), e, AIF)
    t = np.arange(0, e[-1, 1] + DT, DT)
    aif_frames = frame_average(AIF(t), e)
    rng = np.random.default_rng(seed)
    ct_n = ct + rng.normal(0, noise * ct.max(), ct.shape)
    return fit_2cxm(ct_n, e, aif_frames, fit_delay=False, n_starts=4, seed=seed)


def test_noise_free_recovery_fast_frames():
    r = _fit_at(2, 0.0, 0)
    assert r['success']
    assert abs(r['vp'] - TRUE['vp']) / TRUE['vp'] < 0.1
    assert abs(r['ve'] - TRUE['ve']) / TRUE['ve'] < 0.1
    assert abs(r['Ktrans'] - ktrans(TRUE['Fp'], TRUE['PS']) * 60) / (ktrans(TRUE['Fp'], TRUE['PS']) * 60) < 0.1


@pytest.mark.slow
def test_bias_grows_with_frame_length():
    """Expected pattern (plan, Phase 2): vp and Fp degrade with longer frames, because the
    frame-averaged AIF loses the first-pass peak. Median abs. relative error over noisy repeats."""
    err = {}
    for spf in (2, 8, 16):
        e_vp, e_fp = [], []
        for s in range(5):
            r = _fit_at(spf, 0.02, s)
            e_vp.append(abs(r['vp'] - TRUE['vp']) / TRUE['vp'])
            e_fp.append(abs(r['Fp'] / 6000 - TRUE['Fp']) / TRUE['Fp'])
        err[spf] = (np.median(e_vp), np.median(e_fp))
    print('median relative error (vp, Fp) per spokes/frame:', err)
    assert err[16][0] > err[2][0] and err[16][1] > err[2][1]
