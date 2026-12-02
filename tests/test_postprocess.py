"""Combination and recalibration of slot quantiles (evaluation plan, section 9)."""

import numpy as np
import pandas as pd
from scipy import stats

from powercast import postprocess as pp
from powercast import scores
from powercast.scores import TAUS


def normal_q(mu, sigma, shape):
    return mu + sigma * np.broadcast_to(stats.norm.ppf(TAUS), shape + (99,))


def test_cdf_and_inverse_are_consistent():
    q = normal_q(0.0, 1.0, (3,)).copy()
    u = np.array([0.0, 0.003, 0.01, 0.37, 0.5, 0.99, 0.996, 1.0])
    x = pp.inverse(u, q)
    for row in range(3):
        back = pp.cdf(x[row], np.repeat(q[row:row + 1], len(u), axis=0))
        assert np.allclose(back, u, atol=1e-9)
    # inside the 99 levels the inverse returns the quantiles themselves
    assert np.allclose(pp.inverse(TAUS, q), q)


def test_cdf_outside_the_extended_range_and_nan():
    q = normal_q(0.0, 1.0, (2,)).copy()
    f = pp.cdf(np.array([-100.0, np.nan]), q)
    assert f[0] == 0.0 and np.isnan(f[1])
    assert pp.cdf(np.array([100.0]), q[:1])[0] == 1.0


def test_flat_quantiles_do_not_divide_by_zero():
    q = np.zeros((1, 99))
    assert pp.cdf(np.array([0.0]), q)[0] in (0.0, 1.0)
    assert np.all(pp.inverse(np.array([0.2, 0.8]), q) == 0.0)


def test_quantile_average_of_identical_members():
    q = normal_q(5.0, 2.0, (4, 24)).copy()
    assert np.allclose(pp.quantile_average([q, q, q]), q)


def test_recalibration_widens_an_overconfident_forecast():
    rng = np.random.default_rng(0)
    n = 600
    days = pd.date_range("2020-01-01", periods=n)
    y = rng.normal(0.0, 2.0, size=(n, 24))          # truth has sigma 2
    q = normal_q(0.0, 1.0, (n, 24)).copy()           # forecast says sigma 1
    r, changed = pp.recalibrate(days, q, y)
    assert not changed[:pp.MIN_DAYS].any() and changed[pp.MIN_DAYS:].all()
    late = slice(400, n)
    cov_raw = scores.inside(y[late].ravel(), q[late].reshape(-1, 99), 80).mean()
    cov_new = scores.inside(y[late].ravel(), r[late].reshape(-1, 99), 80).mean()
    assert cov_raw < 0.5 and abs(cov_new - 0.8) < 0.03
    crps_raw = scores.crps(y[late].ravel(), q[late].reshape(-1, 99)).mean()
    crps_new = scores.crps(y[late].ravel(), r[late].reshape(-1, 99)).mean()
    assert crps_new < crps_raw


def test_recalibration_uses_only_past_days():
    rng = np.random.default_rng(1)
    n = 400
    days = pd.date_range("2020-01-01", periods=n)
    y = rng.normal(size=(n, 24))
    q = normal_q(0.0, 1.0, (n, 24)).copy()
    r1, _ = pp.recalibrate(days, q, y)
    y2 = y.copy()
    y2[300:] += 50.0                                 # change the future only
    r2, _ = pp.recalibrate(days, q, y2)
    assert np.array_equal(r1[:301], r2[:301])        # day 300 sees days up to 299
    assert not np.array_equal(r1[301:], r2[301:])


def test_recalibration_leaves_a_calibrated_forecast_almost_unchanged():
    rng = np.random.default_rng(2)
    n = 500
    days = pd.date_range("2020-01-01", periods=n)
    y = rng.normal(size=(n, 24))
    q = normal_q(0.0, 1.0, (n, 24)).copy()
    r, _ = pp.recalibrate(days, q, y)
    assert np.abs(r[-1] - q[-1])[:, 9:90].max() < 0.1


def test_one_day_recalibration_matches_the_rolling_one():
    """The daily job recalibrates one day from stored u values; this must equal the
    backtest's rolling recalibration of that day."""
    rng = np.random.default_rng(3)
    n = 300
    days = pd.date_range("2021-01-01", periods=n)
    y = rng.normal(0.5, 1.5, size=(n, 24))
    q = normal_q(0.0, 1.0, (n, 24)).copy()
    r, _ = pp.recalibrate(days, q, y)
    u = pp.pit_table(q, y)
    one, used = pp.recalibrate_day(q[-1], u[-1 - pp.WINDOW_DAYS:-1])
    assert used == n - 1 and np.allclose(one, r[-1])
