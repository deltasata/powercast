"""Robustness checks on the test period, from saved forecasts and scores only.

Usage:
    python scripts/robustness.py --snapshot 2026-11-23

Nothing is refitted. Writes results/evaluation/robustness_test.json with
1. paired battery-profit differences between the learned models (block bootstrap, DM);
2. the memorisation check for Chronos-2 (M4): CRPS of M4, M1 and both M3 on the days
   after the release of the Chronos-2 weights (1 Nov 2025 – 31 Oct 2026), with DM tests;
3. the spread over the five seeds of each M3 network (EVALUATION_PLAN section 4): CRPS
   and 80 % coverage of every seed, scored exactly like the ensemble in
   scripts/evaluate_models.py (quarter-hour layer, clipping to the price limits);
4. checks added in Dec 2026 after a review of the claims: the lead of M4 over M1 by period,
   before and after the release; DM p-values with 7, 14 and 28 lags after the release
   and in the quarter-hour period R3; battery-profit differences after the release.
Reads data/scores/test/*.parquet (written by evaluate_models.py and run_battery.py) and
the seed forecasts in data/forecasts/ddnn/.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from powercast import dataset, evaluate, stats
from powercast.config import DATA_DIR, RESULTS_DIR

DAYS = ("2021-01-01", "2026-10-31")
RELEASE = ("2025-11-01", "2026-10-31")  # after the Chronos-2 weights were published
R3 = ("2025-10-01", "2026-10-31")       # quarter-hour prices
LEAD_PERIODS = {"2021": ("2021-01-01", "2021-12-31"), "2022": ("2022-01-01", "2022-12-31"),
                "2023": ("2023-01-01", "2023-12-31"), "2024": ("2024-01-01", "2024-12-31"),
                "2025-01..09 (before release)": ("2025-01-01", "2025-09-30"),
                "2025-10 (first quarter-hour month)": ("2025-10-01", "2025-10-31"),
                "after release": RELEASE}
LAGS = (7, 14, 28)
YEAR = 365.25


def ci(x, scale=1.0) -> dict:
    m, lo, hi = stats.bootstrap_mean_ci(np.asarray(x), block=14)
    return {"mean": m * scale, "ci95": [lo * scale, hi * scale]}


def seed_scores(t, days, path) -> dict:
    fdays, q = evaluate.load_forecast(path)
    q = q[fdays.get_indexer(days)]
    m, qm = evaluate.mtu_quantiles(t["prices"], t["fund"], days, q)
    daily = evaluate.daily_scores(m, qm).groupby("day").mean(numeric_only=True)
    return {"crps": float(daily["crps"].mean()), "cov80": float(daily["in80"].mean())}


def review_checks(sc, b) -> dict:
    """Section 4 of the module docstring."""
    d = pd.DataFrame({n: pd.read_parquet(sc / f"{n}.parquet").groupby("day")["crps"].mean()
                      for n in ["M1", "M3-JSU", "M3-normal", "M4"]})
    out = {"lead_M4_over_M1": {}}
    for name, (lo, hi) in LEAD_PERIODS.items():
        x = d.loc[lo:hi]
        diff = ci((x["M1"] - x["M4"]).to_numpy())
        out["lead_M4_over_M1"][name] = {
            "days": len(x), "crps_M1": float(x["M1"].mean()), "crps_M4": float(x["M4"].mean()),
            "lead": float(1 - x["M4"].mean() / x["M1"].mean()),
            "lead_ci95": [c / float(x["M1"].mean()) for c in diff["ci95"]]}
    for seg, (lo, hi) in {"after_release": RELEASE, "R3": R3}.items():
        x = d.loc[lo:hi]
        out[f"dm_lags_{seg}"] = {
            f"M4<{n}": {str(L): stats.diebold_mariano(x["M4"].to_numpy(), x[n].to_numpy(),
                                                      lags=L)[1] for L in LAGS}
            for n in ["M1", "M3-JSU", "M3-normal"]}
    lo, hi = RELEASE
    br = b.loc[lo:hi]
    for x, y in [("M4", "M1"), ("M3-JSU", "M1"), ("M4", "M3-JSU")]:
        r = ci((br[x] - br[y]).to_numpy(), YEAR)
        r["dm_p"] = stats.diebold_mariano((-br[x]).to_numpy(), (-br[y]).to_numpy())[1]
        out[f"profit_{x}_minus_{y}_after_release"] = r
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", required=True)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--keep-seeds", action="store_true",
                   help="reuse the seed spread from the existing output instead of rescoring")
    a = p.parse_args()
    sc = DATA_DIR / "scores" / "test"
    dest = RESULTS_DIR / "evaluation" / "robustness_test.json"
    out = {}

    b = pd.read_parquet(sc / "battery.parquet")
    for x, y in [("M4", "M1"), ("M3-JSU", "M1"), ("M4", "M3-JSU")]:
        d = ci((b[x] - b[y]).to_numpy(), YEAR)
        d["dm_p"] = stats.diebold_mariano((-b[x]).to_numpy(), (-b[y]).to_numpy())[1]
        out[f"profit_{x}_minus_{y}"] = d

    lo, hi = RELEASE
    s = {n: pd.read_parquet(sc / f"{n}.parquet").groupby("day")["crps"].mean().loc[lo:hi]
         for n in ["M1", "M3-JSU", "M3-normal", "M4"]}
    out["crps_from_release"] = {"days": [lo, hi], **{n: ci(v) for n, v in s.items()}}
    for n in ["M1", "M3-JSU", "M3-normal"]:
        out[f"dm_M4_lt_{n}_from_{lo}"] = stats.diebold_mariano(s["M4"].to_numpy(),
                                                               s[n].to_numpy())[1]

    out.update(review_checks(sc, b))

    if a.keep_seeds:
        old = json.loads(dest.read_text())
        out.update({k: old[k] for k in ("M3-normal_seeds", "M3-jsu_seeds")})
        dist_list = ()
    else:
        t = dataset.load(a.snapshot)
        days = pd.date_range(*DAYS)
        ddnn = DATA_DIR / "forecasts" / "ddnn"
        jobs = [(dist, k) for dist in ("normal", "jsu") for k in range(5)]
        res = Parallel(n_jobs=a.jobs)(
            delayed(seed_scores)(t, days, ddnn / f"{dist}_seed{k}_{DAYS[0]}_{DAYS[1]}.npz")
            for dist, k in jobs)
        dist_list = ("normal", "jsu")
    for dist in dist_list:
        r = [x for (d_, _), x in zip(jobs, res, strict=True) if d_ == dist]
        crps = np.array([x["crps"] for x in r])
        cov = np.array([x["cov80"] for x in r])
        out[f"M3-{dist}_seeds"] = {"crps": crps.tolist(), "cov80": cov.tolist(),
                                   "crps_mean": float(crps.mean()),
                                   "crps_sd": float(crps.std(ddof=1)),
                                   "cov80_mean": float(cov.mean()),
                                   "cov80_sd": float(cov.std(ddof=1))}

    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
