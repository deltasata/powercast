"""Daily run: an unreachable Energy-Charts API must not stop the forecast."""

import importlib.util
from pathlib import Path

import pandas as pd
import requests

spec = importlib.util.spec_from_file_location(
    "daily_forecast", Path(__file__).resolve().parents[1] / "scripts" / "daily_forecast.py")
daily = importlib.util.module_from_spec(spec)
spec.loader.exec_module(daily)


def test_unreachable_api_gives_empty_result(tmp_path, monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(args[0])
        raise requests.ConnectTimeout("no route")

    monkeypatch.setattr(requests, "get", fail)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert daily.fetch_ec(tmp_path, "2026-12-30") == {}
    assert len(calls) == 2                      # gives up after two failed connections


def test_oldest_price_gap_finds_a_missing_day():
    idx = pd.date_range(pd.Timestamp("2026-11-01", tz="Europe/Berlin").tz_convert("UTC"),
                        pd.Timestamp("2026-12-30", tz="Europe/Berlin").tz_convert("UTC"),
                        freq="15min", inclusive="left")
    p = pd.DataFrame({"price": 1.0}, index=idx)
    p.loc[(idx >= "2026-11-20 23:00Z") & (idx < "2026-11-21 23:00Z"), "price"] = float("nan")
    assert daily.oldest_price_gap(p, "2026-12-30", days=50) == "2026-11-21"
    p["price"] = 1.0
    assert daily.oldest_price_gap(p, "2026-12-30", days=50) is None
    # the 30 Dec prices are not yet required on 30 Dec: no gap
    assert daily.oldest_price_gap(p.loc[:"2026-12-29 22:45Z"], "2026-12-30", days=50) is None
