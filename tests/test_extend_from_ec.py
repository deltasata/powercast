"""Daily run: SMARD prices completed with Energy-Charts (build.extend_from_ec)."""

import numpy as np
import pandas as pd

from powercast.data import build


def mtus(start, end):
    """Quarter-hour MTU starts (UTC) of the Berlin days start … end."""
    a = pd.Timestamp(start, tz="Europe/Berlin").tz_convert("UTC")
    b = (pd.Timestamp(end, tz="Europe/Berlin") + pd.Timedelta(days=1)).tz_convert("UTC")
    return pd.date_range(a, b, freq="15min", inclusive="left")


def smard_prices(idx):
    return pd.DataFrame({"price": np.arange(len(idx), dtype=float), "mtu_min": 15,
                         "zone": "DE-LU", "source": "smard"}, index=idx)


def test_day_missing_inside_smard_is_filled():
    """As on 19 Dec 2026: SMARD has 18 and 20 Dec but no row at all for 19 Dec."""
    full = mtus("2026-12-16", "2026-12-21")
    day19 = build.delivery_day(full) == pd.Timestamp("2026-12-19")
    smard = smard_prices(full[~day19])
    smard.loc[smard.index[5], "price"] = np.nan                  # one missing value too
    ec = pd.Series(1000.0 + np.arange(len(full)), index=full)
    prices, _, n = build.extend_from_ec(smard, pd.DataFrame(index=full[:0]), {"price": ec})
    assert prices.index.equals(full)                             # complete and in order
    assert prices["price"].notna().all()
    assert (prices.loc[full[day19], "price"] == ec[full[day19]]).all()
    assert (prices.loc[full[day19], "source"] == "energy-charts").all()
    assert (prices.loc[full[day19], "mtu_min"] == 15).all()
    assert prices.loc[smard.index[5], "price"] == ec[smard.index[5]]
    keep = smard.index.delete(5)
    assert (prices.loc[keep, "price"] == smard.loc[keep, "price"]).all()  # SMARD wins
    assert n["price"] == 96 + 1


def test_values_after_smard_are_still_appended():
    full = mtus("2026-12-18", "2026-12-21")
    smard = smard_prices(full[:-96])
    ec = pd.Series(7.0, index=full)
    prices, _, n = build.extend_from_ec(smard, pd.DataFrame(index=full[:0]), {"price": ec})
    assert prices.index.equals(full) and n["price"] == 96
