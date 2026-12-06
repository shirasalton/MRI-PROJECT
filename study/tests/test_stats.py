import numpy as np
from sklearn.metrics import roc_auc_score
from src.stats.auc import auc, delong, bootstrap_auc, bootstrap_auc_diff, holm


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(bool)
    s = np.round(rng.normal(y * 0.8, 1), 1)
    assert np.isclose(auc(y, s), roc_auc_score(y, s))


def test_delong_identical_scores_no_difference():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 100).astype(bool)
    s = rng.normal(y, 1)
    r = delong(y, s, s)
    assert r['diff'] == 0


def test_delong_detects_clear_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300).astype(bool)
    good, bad = rng.normal(2 * y, 1), rng.normal(0.2 * y, 1)
    assert delong(y, good, bad)['p'] < 1e-4


def test_bootstrap_resamples_patients_and_covers():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 120).astype(bool)
    s = rng.normal(y, 1)
    groups = np.repeat(np.arange(60), 2)                       # 2 exams per patient
    r = bootstrap_auc(y, s, groups, n_boot=300)
    assert r['lo'] < r['auc'] < r['hi']
    d = bootstrap_auc_diff(y, s, s + rng.normal(0, 0.01, len(s)), groups, n_boot=300)
    assert d['lo'] <= 0.02 and d['hi'] >= -0.02


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
