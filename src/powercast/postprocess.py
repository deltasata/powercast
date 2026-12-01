"""Combination and recalibration of slot quantile forecasts (evaluation plan, section 9).

A forecast here is an array of slot quantiles, shape (days, 24, 99), at the levels
``scores.TAUS``. Both operations act on these slot quantiles; the quarter-hour layer is
applied afterwards, as for every model.

* Combination: equal-weight quantile averaging (Lichtendahl et al. 2013).
* Recalibration (Kuleshov et al. 2018): the forecast CDF F is piecewise linear between
  the 99 quantiles and continued linearly to τ = 0 and τ = 1 with the slope of the
  outermost pair of levels (0.01–0.05, 0.95–0.99). For day D the values u = F(y) of the
  slots of days D−365 … D−1 are pooled, and the recalibrated quantile at level τ is
  F⁻¹(u_(τ)), with u_(τ) the empirical τ-quantile of the pooled u.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from powercast import evaluate
from powercast.scores import TAUS

LEVELS = np.concatenate([[0.0], TAUS, [1.0]])   # knots of the extended CDF
_I01, _I05, _I95, _I99 = (int(np.argmin(np.abs(TAUS - t))) for t in (0.01, 0.05, 0.95, 0.99))
WINDOW_DAYS = 365
MIN_DAYS = 180


def prepare(days: pd.DatetimeIndex, q: np.ndarray) -> np.ndarray:
    """Clip to the auction's price limits and sort, as before every score."""
    return np.sort(evaluate.clip_to_limits(q, days), axis=-1)


def quantile_average(qs: list[np.ndarray]) -> np.ndarray:
    """Equal-weight average of the members' quantiles at each level."""
    return np.mean(np.stack(qs), axis=0)


def extend(q: np.ndarray) -> np.ndarray:
    """Quantile values at LEVELS (τ = 0, 0.01, …, 0.99, 1) for sorted quantiles q[..., 99]."""
    lo = q[..., _I01] - 0.01 * (q[..., _I05] - q[..., _I01]) / (TAUS[_I05] - TAUS[_I01])
    hi = q[..., _I99] + 0.01 * (q[..., _I99] - q[..., _I95]) / (TAUS[_I99] - TAUS[_I95])
    return np.concatenate([lo[..., None], q, hi[..., None]], axis=-1)


def cdf(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """F(y) for rows of sorted quantiles q (n, 99) and values y (n,); NaN where y is NaN."""
    v = extend(np.asarray(q, float))
    y = np.asarray(y, float)
    k = (v < y[:, None]).sum(axis=1)              # knots strictly below y
    out = np.where(k == 0, 0.0, 1.0)
    mid = (k > 0) & (k < v.shape[1])
    i = np.nonzero(mid)[0]
    a, b = v[i, k[i] - 1], v[i, k[i]]
    w = np.where(b > a, (y[i] - a) / np.where(b > a, b - a, 1.0), 1.0)
    out[i] = LEVELS[k[i] - 1] + w * (LEVELS[k[i]] - LEVELS[k[i] - 1])
    return np.where(np.isfinite(y), out, np.nan)


def inverse(u: np.ndarray, q: np.ndarray) -> np.ndarray:
    """F⁻¹ at levels u (m,) for rows of sorted quantiles q (n, 99); returns (n, m)."""
    v = extend(np.asarray(q, float))
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    j = np.clip(np.searchsorted(LEVELS, u, side="right"), 1, len(LEVELS) - 1)
    w = (u - LEVELS[j - 1]) / (LEVELS[j] - LEVELS[j - 1])
    return v[:, j - 1] * (1 - w) + v[:, j] * w


def recalibrate(days: pd.DatetimeIndex, q: np.ndarray, y: np.ndarray, window: int = WINDOW_DAYS,
                min_days: int = MIN_DAYS) -> tuple[np.ndarray, np.ndarray]:
    """Rolling recalibration of sorted slot quantiles q (days, 24, 99) with slot prices
    y (days, 24). Returns the new quantiles and a mask of the days that were changed."""
    if not (days[1:] - days[:-1] == pd.Timedelta(days=1)).all():
        raise ValueError("days must be consecutive")
    n = len(days)
    u = cdf(y.reshape(-1), q.reshape(-1, q.shape[-1])).reshape(n, -1)
    has = np.isfinite(u).any(axis=1)
    out, changed = q.copy(), np.zeros(n, bool)
    for d in range(n):
        lo = max(0, d - window)
        if has[lo:d].sum() < min_days:
            continue
        pool = u[lo:d][np.isfinite(u[lo:d])]
        lev = np.quantile(pool, TAUS)
        out[d] = inverse(lev, q[d])
        changed[d] = True
    return out, changed
