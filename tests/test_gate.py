"""The daily job's gate, replayed on the runs GitHub actually started (24-30 Nov 2026)
and on the cron list of the workflow under a range of start delays."""

import datetime as dt
import importlib.util
import re
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gate", Path(__file__).resolve().parents[1] / "scripts" / "gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

UTC = dt.UTC


def have(*days):
    s = {dt.date.fromisoformat(d) for d in days}
    return lambda day: day in s


def follow(start, exists, hop=0, max_runs=10):
    """Run the chain as GitHub would; return the decisions in order."""
    now, out = start, []
    for _ in range(max_runs):
        d = gate.decide(now, exists, hop)
        out.append((now, d))
        if d["mode"] != "relay":
            return out
        now = now + dt.timedelta(seconds=d["sleep_s"])  # fresh run starts at once
        hop = d["next_hop"]
    raise AssertionError("chain did not end")


def test_26_nov_run_at_0610_berlin_hands_over_and_forecasts_on_time():
    chain = follow(dt.datetime(2026, 11, 26, 5, 10, tzinfo=UTC), have("2026-11-26"))
    now, d = chain[-1]
    assert d["mode"] == "forecast" and d["day"] == "2026-11-27"
    start = now + dt.timedelta(seconds=d["wait_s"])
    assert start.astimezone(gate.BERLIN).time() == dt.time(10, 15)
    assert len(chain) == 2


def test_evening_run_stops():
    # 24 Nov 19:41 UTC: forecast for 25 Nov existed; 10:15 on 25 Nov is 13.6 h away
    d = gate.decide(dt.datetime(2026, 11, 24, 19, 41, tzinfo=UTC), have("2026-11-25"), 0)
    assert d["mode"] == "stop" and d["day"] == "2026-11-26"


def test_run_after_the_forecast_stops_at_once():
    # 27 Nov 09:39 UTC (started 09:24 UTC after the 28 Nov forecast was published)
    d = gate.decide(dt.datetime(2026, 11, 27, 9, 24, tzinfo=UTC), have("2026-11-28"), 0)
    assert d["mode"] == "stop"


def test_missing_forecast_after_issue_time_runs_now():
    d = gate.decide(dt.datetime(2026, 11, 26, 13, 0, tzinfo=UTC), have(), 0)
    assert d["mode"] == "forecast" and d["wait_s"] == 0 and d["day"] == "2026-11-27"


def test_both_forecasts_exist_stops():
    d = gate.decide(dt.datetime(2026, 11, 26, 13, 0, tzinfo=UTC),
                    have("2026-11-27", "2026-11-28"), 0)
    assert d["mode"] == "stop"


def test_hop_limit_and_worst_case():
    d = gate.decide(dt.datetime(2026, 11, 26, 1, 20, tzinfo=UTC), have("2026-11-26"),
                    gate.MAX_HOPS)
    assert d["mode"] == "stop"
    # worst case: a trigger at the opening of the window, 8 h before 10:15
    start = dt.datetime(2026, 11, 26, 1, 15, tzinfo=UTC)
    chain = follow(start, have("2026-11-26"))
    now, d = chain[-1]
    assert d["mode"] == "forecast" and len(chain) - 1 <= gate.MAX_HOPS
    end = now + dt.timedelta(seconds=d["wait_s"])
    assert end - start <= gate.WINDOW
    assert d["wait_s"] <= gate.MAX_WAIT.total_seconds()


# start times (UTC) of the scheduled runs GitHub created, 26 Nov 05:10 - 28 Nov 07:53
FIRED = """26 05:10, 26 11:31, 26 17:52, 26 18:23, 26 18:59, 26 19:49, 26 22:16, 26 23:59,
27 01:47, 27 03:37, 27 08:39, 27 11:27, 27 14:04, 27 15:39, 27 17:38, 27 18:08,
27 18:57, 27 19:39, 27 21:55, 27 23:39, 28 01:29, 28 03:15, 28 07:53"""


def test_replay_observed_triggers():
    """Each morning is served on time, and no runner is busy outside the 8 h window."""
    fired = [dt.datetime(2026, 11, int(x[:2]), int(x[3:5]), int(x[6:8]), tzinfo=UTC)
             for x in FIRED.replace("\n", " ").split(", ")]
    made = {dt.date(2026, 11, 26)}                 # forecasts on main before the replay
    exists = lambda day: day in made               # noqa: E731
    busy_until = None
    for t in fired:
        if busy_until and t < busy_until:          # queued behind the running chain
            t = busy_until
        chain = follow(t, exists)
        now, d = chain[-1]
        if d["mode"] == "stop":
            assert d["reason"] in ("outside the window", "the next two forecasts exist")
            continue
        end = now + dt.timedelta(seconds=d["wait_s"])
        issue = dt.datetime.fromisoformat(d["issue"])
        assert end <= max(issue, t) + dt.timedelta(minutes=1)
        assert issue - t <= gate.WINDOW
        made.add(dt.date.fromisoformat(d["day"]))
        busy_until = end + dt.timedelta(minutes=10)
    assert {dt.date(2026, 11, 27), dt.date(2026, 11, 28), dt.date(2026, 11, 29)} <= made


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "daily.yml"


def cron_times():
    """Trigger times of day (UTC) of the workflow; only "M */H" and "M H" entries."""
    out = []
    for m, h in re.findall(r'cron: "(\d+) (\S+) \* \* \*"', WORKFLOW.read_text()):
        hours = range(0, 24, int(h[2:])) if h.startswith("*/") else [int(h)]
        out += [dt.timedelta(hours=x, minutes=int(m)) for x in hours]
    return sorted(out)


def serve(starts, first_day):
    """Replay trigger start times through the gate; return the forecast ends and the
    longest time one chain kept a runner busy.

    A trigger that GitHub starts while a chain runs waits in the concurrency group (one
    pending run; newer ones replace it) and starts when the chain ends."""
    made = {first_day}
    exists = lambda day: day in made               # noqa: E731
    busy_until, ends, busy = None, {}, dt.timedelta(0)
    for t in sorted(starts):
        if busy_until and t < busy_until:
            t = busy_until
        chain = follow(t, exists)
        now, d = chain[-1]
        if d["mode"] == "stop":
            continue
        end = now + dt.timedelta(seconds=d["wait_s"]) + dt.timedelta(minutes=10)
        made.add(dt.date.fromisoformat(d["day"]))
        ends[d["day"]] = (end, dt.datetime.fromisoformat(d["issue"]))
        busy = max(busy, end - t)
        busy_until = end
    return ends, busy


def test_cron_list_serves_every_morning_for_any_delay():
    """D12.5: with triggers every 2 h, every delay from 0 to 12 h gives an on-time forecast
    every morning, and no chain keeps a runner busy longer than 8 h 10 min."""
    crons = cron_times()
    assert len(crons) == 12
    day0 = dt.datetime(2026, 12, 1, tzinfo=UTC)
    for delay_min in range(0, 12 * 60 + 1, 10):
        delay = dt.timedelta(minutes=delay_min)
        starts = [day0 + dt.timedelta(days=k) + c + delay for k in range(4) for c in crons]
        ends, busy = serve(starts, dt.date(2026, 12, 1))
        for day in ("2026-12-03", "2026-12-04"):   # full days after the start-up
            end, issue = ends[day]
            assert end <= issue + dt.timedelta(minutes=11), (delay, day)
        assert busy <= gate.WINDOW + dt.timedelta(minutes=10), delay


def test_cron_list_with_observed_delays():
    """The delays GitHub showed on 29-30 Nov (7.5-11.4 h, trigger order kept), applied to
    the cron list: every morning is served on time."""
    delays = [450, 458, 501, 521, 530, 545, 537, 538, 559, 548, 536, 520,   # 29 Nov
              515, 527, 575, 618, 641, 669, 683]                          # 30 Nov
    crons = cron_times()
    day0 = dt.datetime(2026, 12, 1, tzinfo=UTC)
    starts = [day0 + dt.timedelta(days=k) + c + dt.timedelta(minutes=delays[(12 * k + i)
              % len(delays)]) for k in range(4) for i, c in enumerate(crons)]
    ends, _ = serve(starts, dt.date(2026, 12, 1))
    for day in ("2026-12-03", "2026-12-04", "2026-12-05"):
        end, issue = ends[day]
        assert end <= issue + dt.timedelta(minutes=11), day


def test_summer_time():
    chain = follow(dt.datetime(2026, 7, 1, 3, 0, tzinfo=UTC), have("2026-07-01"))
    now, d = chain[-1]
    start = now + dt.timedelta(seconds=d["wait_s"])
    assert start == dt.datetime(2026, 7, 1, 8, 15, tzinfo=UTC)
