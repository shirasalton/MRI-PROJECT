import numpy as np
from src.metrics.frame_times import frame_centers, frame_edges, n_frames
from src.metrics import model_free

DT_SPOKE = 150 / 288


def test_centers_are_half_a_frame_after_start():
    e = frame_edges(36, 8, DT_SPOKE)
    c = frame_centers(36, 8, DT_SPOKE)
    np.testing.assert_allclose(c - e[:, 0], 4 * DT_SPOKE)
    np.testing.assert_allclose(e[1:, 0], e[:-1, 1])           # contiguous, no gaps
    assert np.isclose(e[-1, 1], 288 * DT_SPOKE)


def test_frame_counts():
    assert n_frames(288, 8) == 36 and n_frames(288, 2) == 144 and n_frames(288, 72) == 4


def test_onset_unbiased_with_centres_biased_with_starts():
    """A ramp starting at 40 s, sampled as frame averages: onset from CENTRE times is close to 40 s,
    while using frame START times is early by about half a frame."""
    spf = 8
    e = frame_edges(n_frames(288, spf), spf, DT_SPOKE)
    tf = np.arange(0, e[-1, 1], 0.01)
    curve = np.clip((tf - 40) / 20, 0, None)                  # RE rises 5%/s from 40 s
    avg = np.array([curve[(tf >= a) & (tf < b)].mean() for a, b in e])
    thr = 0.1
    true_cross = 40 + thr * 20
    on_c = model_free.onset_time(avg, e.mean(1), thr, persist=2)
    on_s = model_free.onset_time(avg, e[:, 0], thr, persist=2)
    d = spf * DT_SPOKE
    assert abs(on_c - true_cross) < 0.3 * d
    assert abs((on_c - on_s) - d / 2) < 1e-9


def test_baseline_uses_only_complete_pre_injection_frames():
    t = frame_centers(36, 8, DT_SPOKE)
    d = 8 * DT_SPOKE
    S = np.where(t + d / 2 <= 30, 100.0, 200.0)
    s0, n = model_free.baseline(S, t, d, 30.0)
    assert s0 == 100.0 and n == int(30 // d)
