"""AUC, DeLong test for two correlated AUCs, patient-level bootstrap, Holm correction.

Direction is PRE-SPECIFIED per metric (config/study.yaml: higher_is_malignant). It is never flipped
after looking at the data; an AUC below 0.5 is reported as it is.
"""
import numpy as np
from scipy import stats


def auc(y, s):
    """Mann-Whitney AUC: P(score of a malignant case > score of a benign case), ties count 1/2."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _placements(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    v10 = np.array([(np.sum(p > neg) + 0.5 * np.sum(p == neg)) / len(neg) for p in pos])
    v01 = np.array([(np.sum(pos > n) + 0.5 * np.sum(pos == n)) / len(pos) for n in neg])
    return v10, v01


def delong(y, s1, s2):
    """DeLong et al. 1988 test of AUC(s1) = AUC(s2) on the same cases.
    Returns (auc1, auc2, diff, se_diff, z, p two-sided)."""
    a1, a2 = auc(y, s1), auc(y, s2)
    v10_1, v01_1 = _placements(y, s1)
    v10_2, v01_2 = _placements(y, s2)
    S10 = np.cov(np.vstack([v10_1, v10_2]))
    S01 = np.cov(np.vstack([v01_1, v01_2]))
    m, n = len(v10_1), len(v01_1)
    S = S10 / m + S01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    se = float(np.sqrt(var)) if var > 0 else np.nan
    z = (a1 - a2) / se if se and np.isfinite(se) else np.nan
    p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    return dict(auc1=a1, auc2=a2, diff=a1 - a2, se=se, z=z, p=p)


def _resample_idx(groups, rng):
    """Bootstrap by PATIENT: draw patients with replacement, keep all their rows."""
    uniq = np.unique(groups)
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    return np.concatenate([rows[g] for g in pick])


def bootstrap_auc(y, s, groups, n_boot=2000, seed=0, alpha=0.05):
    y, s, groups = np.asarray(y, bool), np.asarray(s, float), np.asarray(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = _resample_idx(groups, rng)
        a = auc(y[i], s[i])
        if np.isfinite(a):
            vals.append(a)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(auc=auc(y, s), lo=float(lo), hi=float(hi), n_boot=len(vals))


def bootstrap_auc_diff(y, s1, s2, groups, n_boot=2000, seed=0, alpha=0.05):
    """Paired bootstrap of AUC(s1) - AUC(s2): both arms are resampled with the SAME patients."""
    y, s1, s2, groups = (np.asarray(y, bool), np.asarray(s1, float), np.asarray(s2, float),
                         np.asarray(groups))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = _resample_idx(groups, rng)
        a1, a2 = auc(y[i], s1[i]), auc(y[i], s2[i])
        if np.isfinite(a1) and np.isfinite(a2):
            d.append(a1 - a2)
    d = np.array(d)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return dict(diff=auc(y, s1) - auc(y, s2), lo=float(lo), hi=float(hi), p_boot=p, n_boot=len(d))


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj
