"""Check desk labels against small examples with known future paths."""

import numpy as np
import pandas as pd
import pytest

import desk_data
from analysis import aggregate_day, minute_features, second_returns
from download import day_windows, make_window, manifest_path, partition_path


def minute_sample(size=150):
    """Create full minutes with nonconstant prices and activity."""
    index = pd.date_range("2023-01-01", periods=size, freq="min", tz="UTC", name="minute")
    values = np.arange(size, dtype=float)
    price = 100 + values / 100
    frame = pd.DataFrame({
        "open": price, "high": price + 1, "low": price - 1, "close": price,
        "volume": 1 + values, "quote_volume": 10 + values,
        "trade_count": 60 + values, "taker_buy_quote_volume": (10 + values) * (0.5 + 0.1 * np.sin(values)),
        "n": 60, "rv2": (1 + values) * 1e-8, "valid_returns": 60,
    }, index=index)
    return minute_features(frame)


def second_sample(start="2023-01-01T00:00:00Z", seconds=780):
    """Give open and close different prices so execution-price tests can tell them apart."""
    times = pd.date_range(start, periods=seconds, freq="s")
    price = 100 + np.arange(seconds) / 100
    return pd.DataFrame({
        "open_time": times, "open": price, "high": price + 0.5,
        "low": price - 0.5, "close": price + 0.1,
        "volume": 1.0, "quote_volume": 100.0, "trade_count": 1,
        "taker_buy_quote_volume": 60.0,
    })


def test_future_labels_exclude_current_minute_and_use_whole_future_path():
    """Check the exact two-minute target and both sides of the waiting risk."""
    minute = minute_sample(5)
    minute["quote_volume"] = [999999, 10, 20, 30, 40]
    minute["close"] = [100, 101, 99, 102, 98]
    minute["high"] = [900, 103, 105, 103, 99]
    minute["low"] = [1, 100, 90, 101, 96]
    target = desk_data.make_targets(minute, 2).iloc[0]
    assert target["turnover_usdt"] == 30
    assert target["variance_bps2"] == pytest.approx(5)
    assert target["abs_return_bps"] == pytest.approx(abs(np.log(99 / 100)) * 10000)
    assert target["buy_mae_bps"] == pytest.approx(500)
    assert target["sell_mae_bps"] == pytest.approx(1000)
    assert target["target_end"] == pd.Timestamp("2023-01-01T00:03:00Z")


def test_waiting_risk_signs_and_zero_floor():
    """A rise hurts a waiting buyer and a fall hurts a waiting seller."""
    minute = minute_sample(3)
    minute["close"] = 100.0
    minute["high"] = [100, 103, 99]
    minute["low"] = [100, 101, 96]
    target = desk_data.make_targets(minute, 1)
    assert target.iloc[0]["buy_mae_bps"] == pytest.approx(300)
    assert target.iloc[0]["sell_mae_bps"] == 0
    assert target.iloc[1]["buy_mae_bps"] == 0
    assert target.iloc[1]["sell_mae_bps"] == pytest.approx(400)


@pytest.mark.parametrize("missing_kind", ["partial", "absent"])
def test_labels_stop_at_partial_or_missing_minutes(missing_kind):
    """Observed rows on either side of a gap must not become adjacent labels."""
    minute = minute_sample(7)
    if missing_kind == "partial":
        minute.loc[minute.index[2], "n"] = 59
    else:
        minute = minute.drop(minute.index[2])
    minute = minute_features(minute)
    short = desk_data.make_targets(minute, 1)
    longer = desk_data.make_targets(minute, 3)
    assert short.iloc[0]["valid_window"]
    assert not longer.iloc[0]["valid_window"]
    assert longer.iloc[0][["turnover_usdt", "variance_bps2", "abs_return_bps", "buy_mae_bps", "sell_mae_bps"]].isna().all()


def test_zero_activity_is_observed_and_variance_needs_every_return():
    """Retain genuine zero labels and reject a partially measured variance label."""
    minute = minute_sample(6)
    for name in ["quote_volume", "taker_buy_quote_volume", "volume", "trade_count", "rv2"]:
        minute[name] = 0.0
    for name in ["open", "high", "low", "close"]:
        minute[name] = 100.0
    minute = minute_features(minute)
    target = desk_data.make_targets(minute, 2)
    assert target.iloc[0]["turnover_usdt"] == 0
    assert target.iloc[0]["variance_bps2"] == 0
    assert minute["imbalance"].isna().all()
    assert target.iloc[-1][["turnover_usdt", "variance_bps2"]].isna().all()
    minute.loc[minute.index[1], "valid_returns"] = 59
    target = desk_data.make_targets(minute, 2)
    assert pd.isna(target.iloc[0]["variance_bps2"])
    assert target.iloc[0]["turnover_usdt"] == 0


def test_completion_counts_unfinished_orders_as_censored():
    """Keep unfinished orders rather than reporting completed-only waiting times."""
    minute = minute_sample(6)
    minute["quote_volume"] = [999, 10, 20, 0, 40, 50]
    ready = pd.DatetimeIndex([minute.index[0] + pd.Timedelta(minutes=1)] * 4)
    times = desk_data.completion_times(minute, ready, [10, 30, 31, 0], 2)
    assert times.iloc[0] == 1
    assert times.iloc[1] == 2
    assert np.isposinf(times.iloc[2])
    assert times.iloc[3] == 0
    assert desk_data.completion_times(minute, ready[:1], 31, 4).iloc[0] == 4
    assert pd.isna(desk_data.completion_times(minute, ready + pd.Timedelta(days=2), 10, 2).iloc[0])


def test_completion_cannot_skip_a_data_gap():
    """An invalid future window is unknown, not an unsuccessful execution."""
    minute = minute_sample(5)
    minute.loc[minute.index[2], "n"] = 59
    minute = minute_features(minute)
    ready = minute.index[:1] + pd.Timedelta(minutes=1)
    assert pd.isna(desk_data.completion_times(minute, ready, 1, 3).iloc[0])


def test_second_targets_and_delays_use_the_declared_price_timestamps():
    """Use the completed close for IC and delayed future opens for economic tests."""
    frame = second_sample()
    ready = pd.DatetimeIndex([pd.Timestamp("2023-01-01T00:05:00Z")])
    target = desk_data.second_target_table(frame, ready, {}).iloc[0]
    assert target["flow_return_5s"] == pytest.approx(np.log(frame.loc[304, "close"] / frame.loc[299, "close"]) * 10000)
    assert target["execution_return_60s_delay_1s"] == pytest.approx((frame.loc[361, "open"] / frame.loc[301, "open"] - 1) * 10000)
    assert target["execution_return_60s_delay_60s"] == pytest.approx((frame.loc[420, "open"] / frame.loc[360, "open"] - 1) * 10000)
    assert target["execution_return_60s_delay_1s"] != pytest.approx((frame.loc[361, "close"] / frame.loc[301, "close"] - 1) * 10000)


def test_second_targets_reject_a_gap_during_the_execution_delay():
    """An entry after a gap does not repair the signal-to-outcome path."""
    frame = second_sample().drop(index=300).reset_index(drop=True)
    ready = pd.DatetimeIndex([pd.Timestamp("2023-01-01T00:05:00Z")])
    target = desk_data.second_target_table(frame, ready, {})
    assert target.iloc[0].isna().all()


def test_decision_grid_requires_a_full_preceding_minute():
    """Do not create a decision from a partial minute or move it to another time."""
    frame = second_sample().drop(index=299).reset_index(drop=True)
    ready = desk_data.decision_times(frame, 5)
    assert ready.tolist() == [pd.Timestamp("2023-01-01T00:10:00Z")]
    with pytest.raises(ValueError, match="divisor"):
        desk_data.decision_times(frame, 7)


def test_second_targets_handle_microsecond_storage_and_sample_end():
    """Stored timestamp precision must not change one-second target alignment."""
    frame = second_sample(seconds=307)
    frame["open_time"] = frame["open_time"].astype("datetime64[us, UTC]")
    ready = pd.DatetimeIndex([pd.Timestamp("2023-01-01T00:05:00Z")])
    row = desk_data.second_target_table(frame, ready, {}).iloc[0]
    assert np.isfinite(row["flow_return_5s"])
    assert pd.isna(row["flow_return_15s"])
    assert pd.isna(row["execution_return_60s_delay_1s"])


def test_features_do_not_change_when_future_data_changes():
    """Changing later prices and volume cannot change already available features."""
    minute = minute_sample(180)
    before = desk_data.add_desk_features(minute)
    changed = minute.copy()
    later = changed.index > changed.index[140]
    changed.loc[later, ["close", "quote_volume", "rv2", "trade_count"]] *= 20
    after = desk_data.add_desk_features(changed)
    pd.testing.assert_frame_equal(before.iloc[:141], after.iloc[:141])
    assert before.iloc[4]["turnover_5"] == pytest.approx(12)
    assert before.iloc[5]["momentum_5"] == pytest.approx(np.log(minute.iloc[5]["close"] / minute.iloc[0]["close"]) * 10000)
    for horizon in [5, 15, 30, 60]:
        expected = minute["quote_volume"].iloc[141 - horizon:141].sum()
        assert before.iloc[140]["turnover_" + str(horizon)] * horizon == pytest.approx(expected)
    expected_ewma = minute["quote_volume"].iloc[:141].ewm(halflife=30, adjust=False, min_periods=5).mean().iloc[-1]
    assert before.iloc[140]["turnover_ewma"] == pytest.approx(expected_ewma)


def test_rolling_features_restart_after_a_missing_minute():
    """Neither a rolling mean nor an EWMA carries values through a missing interval."""
    minute = minute_sample(180).drop(pd.Timestamp("2023-01-01T01:00:00Z"))
    minute.loc[pd.Timestamp("2023-01-01T01:01:00Z"), "valid_returns"] = 59
    feature = desk_data.add_desk_features(minute)
    assert feature.loc["2023-01-01T01:01:00Z":"2023-01-01T01:04:00Z", "turnover_5"].isna().all()
    assert feature.loc["2023-01-01T01:01:00Z":"2023-01-01T01:05:00Z", "variance_ewma"].isna().all()
    assert np.isfinite(feature.loc[pd.Timestamp("2023-01-01T01:06:00Z"), "variance_ewma"])
    assert np.isfinite(feature.loc[pd.Timestamp("2023-01-01T01:05:00Z"), "turnover_5"])
    assert feature.loc["2023-01-01T01:01:00Z":"2023-01-01T01:04:00Z", "turnover_ewma"].isna().all()
    expected = minute.loc["2023-01-01T01:01:00Z":"2023-01-01T01:05:00Z", "quote_volume"].ewm(halflife=30, adjust=False).mean().iloc[-1]
    assert feature.loc[pd.Timestamp("2023-01-01T01:05:00Z"), "turnover_ewma"] == pytest.approx(expected)


def test_daily_loader_matches_direct_labels_across_midnight(tmp_path, monkeypatch):
    """A day boundary must not remove valid forward returns or duplicate decisions."""
    frame = second_sample("2023-01-01T23:54:00Z", 780)
    config = {"start": frame["open_time"].iloc[0].to_pydatetime(),
              "end": (frame["open_time"].iloc[-1] + pd.Timedelta(seconds=1)).to_pydatetime(),
              "symbol": "BTCUSDT", "data_dir": tmp_path}
    parts = {}
    for window in day_windows(config):
        parts[partition_path(config, window)] = frame[(frame["open_time"] >= window["start"]) & (frame["open_time"] < window["end"])].reset_index(drop=True)
        receipt = manifest_path(config, window)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text('{"status":"test"}', encoding="utf-8")
    monkeypatch.setattr(desk_data, "read_partition", lambda path: parts[path].copy())
    minute, targets, provenance = desk_data.load_desk_data(config, {})
    expected = desk_data.second_target_table(frame, desk_data.decision_times(frame, 5), {})
    pd.testing.assert_frame_equal(targets, expected)
    window = make_window(config["start"], config["end"])
    direct_minute, _, _ = aggregate_day(frame, window, second_returns(frame))
    pd.testing.assert_frame_equal(minute, minute_features(direct_minute))
    assert provenance["observed_seconds"] == 780
    assert provenance["source_partitions"] == 2
    assert not provenance["raw_data_changed"]
    assert len(provenance["receipt_sha256"]) == 64
    assert np.isfinite(targets.loc[pd.Timestamp("2023-01-02T00:00:00Z"), "flow_return_300s"])


def test_holdout_boundary_context_matches_an_unbroken_source(tmp_path, monkeypatch):
    """Use historical seconds at midnight without counting them as new observations."""
    frame = second_sample("2023-01-01T23:54:00Z", 1200)
    boundary = pd.Timestamp("2023-01-02T00:00:00Z")
    context = frame[frame.open_time < boundary].copy()
    new = frame[frame.open_time >= boundary].copy().reset_index(drop=True)
    config = {"start": boundary.to_pydatetime(),
              "end": (frame.open_time.iloc[-1] + pd.Timedelta(seconds=1)).to_pydatetime(),
              "symbol": "BTCUSDT", "data_dir": tmp_path}
    window = day_windows(config)[0]
    receipt = manifest_path(config, window)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text('{"status":"test"}', encoding="utf-8")
    monkeypatch.setattr(desk_data, "read_partition", lambda path: new.copy())
    minute, targets, provenance = desk_data.load_desk_data(config, {}, initial_tail=context)
    direct = desk_data.second_target_table(frame, desk_data.decision_times(frame, 5), {})
    pd.testing.assert_frame_equal(targets, direct.loc[direct.index >= boundary])
    first = minute.loc[boundary]
    expected = second_returns(frame).loc[frame.open_time >= boundary].iloc[:60]
    assert first.valid_returns == 60
    assert first.rv2 == pytest.approx((expected ** 2).sum())
    assert provenance["observed_seconds"] == len(new)
    assert provenance["boundary_context_rows"] == len(context)
    assert minute.index.min() == boundary
    with pytest.raises(ValueError, match="historical seconds"):
        desk_data.load_desk_data(config, {}, initial_tail=frame.iloc[:361])
