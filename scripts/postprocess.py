"""Combined and recalibrated forecasts, as fixed in docs/EVALUATION_PLAN.md, section 9.

    python scripts/postprocess.py make  --snapshot 2026-11-23
        chooses C* on the validation period, decides on recalibration there, and writes
        the forecasts to data/forecasts/post/ (validation and test files);
        results/postprocess/validation.json holds every validation number used.
    python scripts/postprocess.py tests --snapshot 2026-11-23
        after `evaluate_models.py --period test --tag _post`: the three planned
        Diebold-Mariano tests with Holm correction -> results/postprocess/test_tests.json
    python scripts/postprocess.py seed  --snapshot 2026-11-23
        the starting history of R-M4 in the daily job -> config/seed/m4_pit.parquet
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from powercast import dataset, evaluate, scores, stats
from powercast import postprocess as pp
from powercast.config import DATA_DIR, RESULTS_DIR, ROOT

F = DATA_DIR / "forecasts"
FILES = {  # the forecast files scored in steps 10 (validation and test)
    "M1": ("m1_lear_qra/w364_{}.npz", "m1_lear_qra/w364_{}.npz"),
    "M2": ("gbt/gbt_{}.npz", "gbt/gbt_{}.npz"),
    "M3-normal": ("ddnn/normal_ens_{}.npz", "ddnn/normal_ens_{}.npz"),
    "M3-JSU": ("ddnn/jsu_ens_{}.npz", "ddnn/jsu_ens_{}.npz"),
    "M4": ("chronos/covariates_{}.npz", "chronos/covariates_{}.npz"),
}
VAL, TEST = ("2019-01-01", "2020-12-31"), ("2021-01-01", "2026-10-31")
OUT = F / "post"
RES = RESULTS_DIR / "postprocess"
SEED = ROOT / "config" / "seed"


def load_all() -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Validation and test forecasts of every model, joined into one daily series."""
    days = pd.date_range(VAL[0], TEST[1])
    out = {}
    for name, (fv, ft) in FILES.items():
        parts = []
        for pat, (lo, hi) in ((fv, VAL), (ft, TEST)):
            d, q = evaluate.load_forecast(F / pat.format(f"{lo}_{hi}"))
            want = pd.date_range(lo, hi)
            parts.append(q[d.get_indexer(want)])
        out[name] = pp.prepare(days, np.concatenate(parts))
    return days, out


def slot_crps(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Daily mean CRPS of slot quantiles against slot prices (hourly prices here)."""
    c = np.full(y.shape, np.nan)
    ok = np.isfinite(y)
    c[ok] = scores.crps(y[ok], q[ok])
    return np.nanmean(c, axis=1)


def save(name: str, days, q, tag: str) -> None:
    for lo, hi in (VAL, TEST):
        sel = (days >= lo) & (days <= hi)
        fname = name.replace("*", "star")                       # C* -> Cstar
        evaluate.save_forecast(OUT / f"{fname}_{lo}_{hi}.npz", days[sel], q[sel],
                               model=name, source=tag)


def make(snapshot: str) -> None:
    t = dataset.load(snapshot)
    days, fc = load_all()
    y = dataset.to_slots(t["prices"]["price"]).reindex(days).to_numpy()
    val = days <= VAL[1]
    rep = {"snapshot": snapshot, "single_validation_crps": {}, "subsets": {}}
    for n, q in fc.items():
        rep["single_validation_crps"][n] = float(slot_crps(q[val], y[val]).mean())
        print(f"{n:10s} validation CRPS {rep['single_validation_crps'][n]:.4f}", flush=True)

    names = list(fc)
    for k in range(2, len(names) + 1):
        for sub in itertools.combinations(names, k):
            q = pp.quantile_average([fc[n][val] for n in sub])
            rep["subsets"]["+".join(sub)] = float(slot_crps(q, y[val]).mean())
    ranked = sorted(rep["subsets"].items(), key=lambda kv: kv[1])
    best = ranked[0][1]
    near = [s for s, v in ranked if v <= best + 0.001]
    cstar = min(near, key=lambda s: (s.count("+"), rep["subsets"][s]))
    rep["C*"] = cstar
    print("C* =", cstar, f"{rep['subsets'][cstar]:.4f}", "| best five:",
          [(s, round(v, 4)) for s, v in ranked[:5]], flush=True)

    combos = {"C*": pp.quantile_average([fc[n] for n in cstar.split("+")]),
              "C-all": pp.quantile_average([fc[n] for n in names])}
    rep["recalibration_validation"] = {}
    first = None
    for n, q in {**fc, **combos}.items():
        # validation-only history for the validation decision
        rv, changed = pp.recalibrate(days[val], q[val], y[val])
        first = days[val][changed][0]
        raw = slot_crps(q[val][changed], y[val][changed]).mean()
        new = slot_crps(pp.prepare(days[val][changed], rv[changed]), y[val][changed]).mean()
        cov = {lab: float(scores.inside(y[val][changed][np.isfinite(y[val][changed])],
                                        qq[np.isfinite(y[val][changed])], 80).mean())
               for lab, qq in (("raw", q[val][changed]), ("R", rv[changed]))}
        rep["recalibration_validation"][n] = {"crps_raw": float(raw), "crps_R": float(new),
                                              "cov80_raw": cov["raw"], "cov80_R": cov["R"]}
        print(f"R-{n:10s} validation from {first.date()}: CRPS {raw:.4f} -> {new:.4f}, "
              f"cov80 {cov['raw']:.3f} -> {cov['R']:.3f}", flush=True)
    rep["recalibration_first_day"] = str(first.date())
    rc = rep["recalibration_validation"]["C*"]
    rep["candidate"] = "R-C*" if rc["crps_R"] < rc["crps_raw"] else "C*"
    print("candidate:", rep["candidate"], flush=True)

    # files: history = validation followed by test, as fixed in the plan
    for n, q in {**fc, **combos}.items():
        r, _ = pp.recalibrate(days, q, y)
        save(f"R-{n}", days, pp.prepare(days, r), "recalibrated, plan section 9")
    for n, q in combos.items():
        save(n, days, q, "+".join(names) if n == "C-all" else cstar)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "validation.json").write_text(json.dumps(rep, indent=1))


def tests(snapshot: str) -> None:
    d = DATA_DIR / "scores" / "test_post"
    daily = {n: pd.read_parquet(d / f"{n}.parquet").groupby("day")["crps"].mean()
             for n in ("M4", "Cstar", "R-M4", "R-Cstar")}
    pairs = [("Cstar", "M4"), ("R-M4", "M4"), ("R-Cstar", "Cstar")]
    p = np.array([stats.diebold_mariano(daily[a].to_numpy(), daily[b].to_numpy())[1]
                  for a, b in pairs])
    ph = stats.holm(p)
    out = {"snapshot": snapshot, "one_sided_H1": "first has lower CRPS", "tests": {}}
    for (a, b), raw, h in zip(pairs, p, ph, strict=True):
        diff = (daily[a] - daily[b]).to_numpy()
        m, lo, hi = stats.bootstrap_mean_ci(diff, block=14)
        out["tests"][f"{a} vs {b}"] = {"crps_diff": {"mean": m, "ci95": [lo, hi]},
                                       "p": float(raw), "p_holm": float(h)}
        print(f"{a:7s} vs {b:5s}: dCRPS {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  p {raw:.2g}  "
              f"Holm {h:.2g}")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "test_tests.json").write_text(json.dumps(out, indent=1))


def seed(snapshot: str) -> None:
    """u = F(y) of M4 on the last 365 test days, the starting history of R-M4 in the
    daily job (config/seed/m4_pit.parquet); checks that recalibrating with it reproduces
    the saved R-M4 test forecast of the last test day."""
    t = dataset.load(snapshot)
    days, fc = load_all()
    y = dataset.to_slots(t["prices"]["price"]).reindex(days).to_numpy()
    k = pp.WINDOW_DAYS + 1                     # one more day, for the check below
    u = pp.pit_table(fc["M4"][-k:], y[-k:])
    df = pd.DataFrame(u[1:], index=days[-pp.WINDOW_DAYS:], columns=[str(h) for h in range(24)])
    df.index.name = "day"
    dest = SEED / "m4_pit.parquet"
    df.to_parquet(dest)
    # check: the same history gives the saved R-M4 forecast of the last test day
    q_new, used = pp.recalibrate_day(fc["M4"][-1], u[:-1])
    d, saved = evaluate.load_forecast(OUT / f"R-M4_{TEST[0]}_{TEST[1]}.npz")
    q_new = pp.prepare(days[-1:], q_new[None])[0]
    print(f"{dest}: {len(df)} days, {np.isfinite(df.to_numpy()).sum()} values; check on "
          f"{days[-1].date()} ({used} days): max |diff| "
          f"{np.abs(q_new - saved[-1]).max():.2e} EUR/MWh")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["make", "tests", "seed"])
    ap.add_argument("--snapshot", required=True)
    a = ap.parse_args()
    {"make": make, "tests": tests, "seed": seed}[a.stage](a.snapshot)


if __name__ == "__main__":
    main()
