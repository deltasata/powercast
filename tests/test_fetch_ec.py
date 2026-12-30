"""Daily run: an unreachable Energy-Charts API must not stop the forecast."""

import importlib.util
from pathlib import Path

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
