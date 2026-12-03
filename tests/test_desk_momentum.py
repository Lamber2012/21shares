"""Check delayed daily signals, frozen controls and compounded transaction costs."""

import numpy as np
import pandas as pd
import pytest

import desk_momentum


@pytest.fixture
def momentum_inputs():
    """Provide complete minute candles and two adjacent evaluation windows."""
    index = pd.date_range("2024-01-01", periods=100 * 1440, freq="min", tz="UTC")
    x = np.arange(len(index))
    price = 100 * np.exp(.0000003 * x + .03 * np.sin(x / 4000))
    minute = pd.DataFrame({"open": price, "close": price * 1.000001, "n": 60}, index=index)
    left = pd.Timestamp("2024-03-01", tz="UTC")
    middle = pd.Timestamp("2024-04-01", tz="UTC")
    end = pd.Timestamp("2024-04-10", tz="UTC")
    folds = []
    for name, start, finish in [("first", left, middle), ("second", middle, end)]:
        folds.append({"fold": name, "cal_start": start - pd.Timedelta(days=28), "cal_end": start,
                      "test_start": start, "test_end": finish})
    settings = {"momentum_lookbacks_days": [1, 7, 28], "momentum_execution_minute": 1,
                "momentum_primary_cost_bps": 2, "round_trip_costs_bps": [0, 2],
                "bootstrap_draws": 19, "block_days": [7, 28], "seed": 42}
    return minute, folds, settings


def small_samples(returns, signals=None):
    """Create known daily price changes without needing a full candle fixture."""
    index = pd.date_range("2024-01-01", periods=len(returns), freq="D", tz="UTC")
    signals = np.ones(len(index)) if signals is None else np.asarray(signals)
    frame = pd.DataFrame({"fold": "same", "entry_time": index + pd.Timedelta(minutes=1),
                          "exit_time": index + pd.Timedelta(days=1, minutes=1),
                          "market_return": returns, "signal_1": signals, "exposure_1": .5}, index=index)
    return frame


def test_signal_uses_completed_day_close_and_one_minute_open(momentum_inputs):
    """The daily signal must be available before its delayed entry price."""
    minute, folds, settings = momentum_inputs
    inputs = desk_momentum.daily_momentum_inputs(minute, settings)
    time = folds[0]["test_start"]
    row = inputs.loc[time]
    for window in [1, 7, 28]:
        last = minute.loc[time - pd.Timedelta(minutes=1), "close"]
        previous = minute.loc[time - pd.Timedelta(days=window, minutes=1), "close"]
        assert row["signal_" + str(window)] == pytest.approx(np.log(last / previous))
    assert row["entry_price"] == minute.loc[time + pd.Timedelta(minutes=1), "open"]
    assert row["exit_price"] == minute.loc[time + pd.Timedelta(days=1, minutes=1), "open"]
    changed = minute.copy()
    changed.loc[changed.index >= time, "close"] *= 10
    altered = desk_momentum.daily_momentum_inputs(changed, settings)
    np.testing.assert_allclose(inputs.loc[time, ["signal_1", "signal_7", "signal_28"]].astype(float),
                               altered.loc[time, ["signal_1", "signal_7", "signal_28"]].astype(float))


def test_common_cohort_keeps_month_end_and_purges_final_unobserved_exit(momentum_inputs):
    """Adjacent evaluation months share continuous positions and the same daily cohort."""
    minute, folds, settings = momentum_inputs
    samples, audit = desk_momentum.build_momentum_samples(minute, folds, settings)
    boundary = folds[1]["test_start"]
    assert boundary - pd.Timedelta(days=1) in samples.index
    assert boundary in samples.index
    assert samples.loc[boundary - pd.Timedelta(days=1), "fold"] == "first"
    assert samples["exit_time"].max() < folds[-1]["test_end"]
    assert len(samples) == 39
    assert audit["calibration_decisions"].eq(28).all()
    assert np.isfinite(samples[["signal_1", "signal_7", "signal_28"]]).all().all()


def test_missing_minute_invalidates_holding_and_past_day_features(momentum_inputs):
    """A missing record stays missing and cannot become a zero daily return."""
    minute, folds, settings = momentum_inputs
    missing = folds[0]["test_start"] + pd.Timedelta(days=2, hours=12)
    minute = minute.drop(missing)
    inputs = desk_momentum.daily_momentum_inputs(minute, settings)
    assert not inputs.loc[missing.normalize(), "valid_holding_interval"]
    assert np.isnan(inputs.loc[missing.normalize(), "market_return"])
    assert np.isnan(inputs.loc[missing.normalize() + pd.Timedelta(days=1), "signal_1"])
    assert np.isnan(inputs.loc[missing.normalize() + pd.Timedelta(days=28), "signal_28"])


def test_buy_hold_pays_entry_and_terminal_fees_only():
    """An unchanged long position does not incur another daily round trip."""
    samples = small_samples([.1, .2, -.1])
    ledger = desk_momentum.portfolio_ledger(samples, 1, "buy_hold", 2)
    fee = .0001
    expected = (1.1 * 1.2 * .9) * (1 - fee) / (1 + fee)
    assert ledger["wealth_end"].iloc[-1] == pytest.approx(expected)
    assert ledger["one_way_trades"].sum() == 2
    assert ledger["one_way_trades"].tolist() == [1, 0, 1]
    assert ledger["position_entries"].sum() == 1
    assert ledger["position_exits"].sum() == 1
    assert ledger["net_return"].iloc[1] == pytest.approx(.2)


def test_fractional_control_rebalances_drift_with_exact_fee_accounting():
    """A constant half-BTC allocation sells some BTC after a price increase."""
    samples = small_samples([.1, .1])
    ledger = desk_momentum.portfolio_ledger(samples, 1, "calibrated_exposure", 10)
    expected_before = .5 * 1.1 / 1.05
    assert ledger["weight_before_trade"].iloc[1] == pytest.approx(expected_before)
    fee = .0005
    expected_turnover = (expected_before - .5) / (1 - fee * .5)
    assert ledger["trade_notional_fraction"].iloc[1] == pytest.approx(expected_turnover)
    assert ledger["position_weight"].eq(.5).all()
    assert ledger["wealth_end"].iloc[-1] == pytest.approx(np.prod(1 + ledger["net_return"]))


def test_zero_signal_stays_cash_and_reversal_uses_the_same_lookback():
    """Zero is not treated as either a momentum or reversal long signal."""
    samples = small_samples([.1, .2, .3], [1, 0, -1])
    momentum = desk_momentum.portfolio_ledger(samples, 1, "momentum", 0)
    reversal = desk_momentum.portfolio_ledger(samples, 1, "reversal", 0)
    assert momentum["position_weight"].tolist() == [1, 0, 0]
    assert reversal["position_weight"].tolist() == [0, 0, 1]
    assert momentum["wealth_end"].iloc[-1] == pytest.approx(1.1)
    assert reversal["wealth_end"].iloc[-1] == pytest.approx(1.3)


def test_frozen_exposure_ignores_later_calibration_changes(momentum_inputs, monkeypatch):
    """A fixed holdout control never refits its fraction from new data."""
    minute, folds, settings = momentum_inputs
    folds = [folds[0]]
    bundle = desk_momentum.fit_momentum_bundle(minute, folds[0], settings)
    original, _ = desk_momentum.build_momentum_samples(minute, folds, settings, {"first": bundle})
    def stop_fit(*args, **kwargs):
        """Fail if a frozen replay unexpectedly uses a fitting helper."""
        raise AssertionError("Unexpected momentum fit")
    monkeypatch.setattr(desk_momentum, "fit_momentum_bundle", stop_fit)
    monkeypatch.setattr(desk_momentum, "momentum_history_rows", stop_fit)
    replay, audit = desk_momentum.build_momentum_samples(minute, folds, settings, {"first": bundle})
    pd.testing.assert_frame_equal(original, replay)
    assert audit["parameter_source"].eq("frozen_bundle").all()
    before = bundle["exposure_by_lookback"]
    changed = minute.copy()
    changed.loc[changed.index >= folds[0]["test_start"], "close"] *= 100
    revised, _ = desk_momentum.build_momentum_samples(changed, folds, settings, {"first": bundle})
    for window in [1, 7, 28]:
        assert revised["exposure_" + str(window)].eq(before[str(window)]["long_fraction"]).all()


def test_yearly_returns_attribute_the_continuous_portfolio_without_new_fees():
    """The year boundary changes reporting only, not the held BTC position."""
    samples = small_samples([.1, -.05, .2])
    samples.index = pd.date_range("2023-12-31", periods=3, freq="D", tz="UTC")
    samples["entry_time"] = samples.index + pd.Timedelta(minutes=1)
    samples["exit_time"] = samples.index + pd.Timedelta(days=1, minutes=1)
    ledger = desk_momentum.portfolio_ledger(samples, 1, "buy_hold", 2)
    folds = [{"test_start": samples.index[0], "test_end": samples.index[-1] + pd.Timedelta(days=2)}]
    metrics = desk_momentum.momentum_metrics(ledger, folds)
    pooled = metrics.loc[metrics["stage"] == "All"].iloc[0]
    years = metrics.loc[metrics["stage"] != "All"]
    assert np.prod(1 + years["total_return_pct"] / 100) == pytest.approx(1 + pooled["total_return_pct"] / 100)
    assert years["one_way_trades"].sum() == pooled["one_way_trades"] == 2


def test_pipeline_retains_all_nine_planned_tests_and_common_daily_samples(momentum_inputs):
    """No best lookback is selected and costs do not alter the valid cohort."""
    minute, folds, settings = momentum_inputs
    tables = desk_momentum.momentum_research(minute, folds, settings)
    ledger = tables["momentum_daily_ledger"]
    counts = ledger.groupby(["lookback_days", "strategy", "roundtrip_cost_bps"]).size()
    assert counts.nunique() == 1
    assert set(ledger["strategy"]) == set(desk_momentum.STRATEGIES)
    inference = tables["momentum_inference"]
    assert inference["family_tests"].eq(9).all()
    assert inference["test_id"].nunique() == 9
    assert not inference.loc[inference["block_size"] == 28, "supported_at_both_block_lengths"].any()
