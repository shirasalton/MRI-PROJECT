import numpy as np
from src.metrics.frame_times import frame_edges
from src.metrics.model_free import metrics

DT = 150 / 288


def _curves(spf, onset_lesion=45.0, onset_aorta=38.0):
    e = frame_edges(288 // spf, spf, DT)
    tf = np.arange(0, e[-1, 1], 0.01)
    les = 100 * (1 + np.clip((tf - onset_lesion) / 30, 0, 1) * 1.0)    # +100% over 30 s
    aor = 100 * (1 + np.clip((tf - onset_aorta) / 5, 0, 1) * 3.0)      # +300% over 5 s
    avg = lambda c: np.array([c[(tf >= a) & (tf < b)].mean() for a, b in e])
    return e, avg(les), avg(aor)


def test_known_ramp_fast_frames():
    e, les, aor = _curves(2)
    m = metrics(les, e.mean(1), 2 * DT, 30.0, aorta=aor, onset_thr=0.1, aorta_thr=0.5)
    assert abs(m['pe'] - 100) < 1
    assert abs(m['ms'] - 100 / 30) < 0.4                 # %/s
    assert abs(m['bat'] - (45 + 0.1 * 30)) < 1.5
    assert abs(m['aorta_onset'] - (38 + 0.5 / 3 * 5)) < 1.5
    assert abs(m['tte'] - (m['bat'] - m['aorta_onset'])) < 1e-12


def test_slow_frames_underestimate_max_slope_less_than_noise_free_truth():
    e2, les2, _ = _curves(2)
    e16, les16, _ = _curves(16)   # 72 spokes has no complete pre-injection frame
    ms2 = metrics(les2, e2.mean(1), 2 * DT, 30.0)['ms']
    ms16 = metrics(les16, e16.mean(1), 16 * DT, 30.0)["ms"]
    assert ms16 < ms2                                     # long frames smear the slope


def test_no_baseline_gives_nan_not_crash():
    e, les, _ = _curves(72)
    m = metrics(les, e.mean(1), 72 * DT, 10.0)            # injection before the first frame ends
    assert np.isnan(m['ms']) and m['n_baseline_frames'] == 0
