import numpy as np
from src.metrics.signal_to_conc import conc_to_signal, signal_to_conc, blood_to_plasma

TR, FA, R1 = 4.87e-3, 10.0, 4.5   # test values only; study values are in config/study.yaml


def test_round_trip_conc_signal_conc():
    C = np.linspace(0, 5, 51)
    for t1 in (1.3, 1.4, 1.5, 1.66):
        S = conc_to_signal(C, t1, R1, TR, FA, s0=123.0)
        assert np.isclose(S[0], 123.0)
        back = signal_to_conc(S, 123.0, t1, R1, TR, FA)
        np.testing.assert_allclose(back, C, atol=1e-9)


def test_signal_increases_with_concentration():
    S = conc_to_signal(np.linspace(0, 5, 20), 1.5, R1, TR, FA)
    assert np.all(np.diff(S) > 0)


def test_unreachable_signal_gives_nan():
    # far above the SPGR saturation limit -> no physical concentration
    assert np.isnan(signal_to_conc(np.array([1e6]), 1.0, 1.5, R1, TR, FA)[0])


def test_blood_to_plasma():
    assert np.isclose(blood_to_plasma(1.0, 0.4), 1 / 0.6)
