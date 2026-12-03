"""Check historical factor fitting, split boundaries and trade-cost accounting."""

import numpy as np
import pandas as pd
import pytest

import desk_flow


@pytest.fixture
def flow_inputs():
    """Use a small chronological sample with known features and target prices."""
    index = pd.date_range("2024-01-01", periods=8 * 288, freq="5min", tz="UTC", name="ready_at")
    x = np.arange(len(index), dtype=float)
    imbalance = 0.7 * np.sin(0.37 * x)
    features = pd.DataFrame({"imbalance": imbalance,
                             "return": (0.2 + 2 * imbalance + 0.1 * np.cos(x / 9)) / 10000,
                             "flow_persistent": pd.Series(imbalance).ewm(halflife=5).mean().to_numpy(),
                             "momentum_5": np.sin(x / 5), "n": 60, "block": 1}, index=index)
    targets = pd.DataFrame(index=index)
    for horizon in [5, 15, 30, 60, 300]:
        targets["flow_return_" + str(horizon) + "s"] = 0.1 * imbalance + np.sin(x / 13) * horizon / 300
    for delay in [1, 5, 15, 30, 60]:
        targets["execution_return_60s_delay_" + str(delay) + "s"] = 3 - delay / 100 + np.sin(x / 7)
    states = pd.DataFrame({"state": np.array(desk_flow.STATES)[np.arange(len(index)) % 4]}, index=index)
    fold = {"fold": "toy", "fit_start": index[0], "fit_end": pd.Timestamp("2024-01-04", tz="UTC"),
            "cal_start": pd.Timestamp("2024-01-04", tz="UTC"), "cal_end": pd.Timestamp("2024-01-06", tz="UTC"),
            "test_start": pd.Timestamp("2024-01-06", tz="UTC"), "test_end": pd.Timestamp("2024-01-09", tz="UTC")}
    settings = {"bootstrap_draws": 19, "block_days": [1, 2], "seed": 42,
                "min_fit_rows": 30, "min_calibration_rows": 30}
    return features, targets, states, [fold], settings


def test_price_flow_fit_and_divergence_sign():
    """A weaker-than-fitted price response has a positive divergence score."""
    train = pd.DataFrame({"imbalance": [-1, 0, 1, 0.5], "return": np.array([-1, 1, 3, 2]) / 10000})
    intercept, slope = desk_flow.fit_price_flow(train)
    assert intercept == pytest.approx(1)
    assert slope == pytest.approx(2)
    current = pd.DataFrame({"imbalance": [1], "return": [0.0001],
                            "flow_persistent": [0.8], "momentum_5": [2]})
    scores = desk_flow.factor_values(current, intercept, slope)
    assert scores.loc[0, "price_flow_divergence"] == pytest.approx(2)


def test_historical_buckets_keep_fixed_cutoffs():
    """New extreme values cannot change an earlier observation's bucket."""
    cutoffs = [-2, -1, 1, 2]
    first = desk_flow.historical_buckets([0, 1.5, np.nan], cutoffs)
    second = desk_flow.historical_buckets([0, 1.5, np.nan, 100000], cutoffs)
    np.testing.assert_allclose(first, second[:3], equal_nan=True)
    assert first[0] == 3
    assert first[1] == 4


def test_future_observations_do_not_change_fit_or_calibration(flow_inputs):
    """Changing the evaluation future leaves historical estimates and prior signals fixed."""
    features, targets, states, folds, settings = flow_inputs
    samples, audit = desk_flow.build_flow_samples(features, targets, states, folds, settings)
    changed = features.copy()
    later = changed.index > folds[0]["test_start"]
    changed.loc[later, "return"] = 0.1
    changed.loc[later, "imbalance"] = 0.99
    changed.loc[later, "flow_persistent"] = 0.99
    altered, second_audit = desk_flow.build_flow_samples(changed, targets, states, folds, settings)
    fields = ["intercept_bps", "slope_bps", "q20", "q40", "q60", "q80"]
    pd.testing.assert_frame_equal(audit[fields], second_audit[fields])
    pd.testing.assert_series_equal(samples.iloc[0], altered.iloc[0])
    assert (audit["fit_last_ready_at"] < audit["cal_start"]).all()
    assert (audit["cal_last_ready_at"] < audit["test_start"]).all()


def test_unknown_imbalance_and_incomplete_minutes_are_not_filled(flow_inputs):
    """Current zero-turnover imbalance stays unavailable in the factor comparison."""
    features, targets, states, folds, settings = flow_inputs
    first = folds[0]["test_start"]
    second = first + pd.Timedelta(minutes=5)
    features.loc[first, "imbalance"] = np.nan
    features.loc[second, "n"] = 59
    samples, _ = desk_flow.build_flow_samples(features, targets, states, folds, settings)
    assert first not in samples.index
    assert second not in samples.index


def test_fold_order_is_checked(flow_inputs):
    """Calibration cannot extend into the evaluation period."""
    features, targets, states, folds, settings = flow_inputs
    folds[0]["cal_end"] = folds[0]["test_start"] + pd.Timedelta(minutes=5)
    with pytest.raises(ValueError, match="chronological"):
        desk_flow.build_flow_samples(features, targets, states, folds, settings)


def test_forward_targets_are_purged_at_fold_boundary(flow_inputs):
    """A five-second target can fit while a sixty-second target crosses the split."""
    _, _, _, folds, _ = flow_inputs
    ready = folds[0]["test_end"] - pd.Timedelta(seconds=5)
    samples = pd.DataFrame(index=pd.DatetimeIndex([ready]))
    for factor in desk_flow.FACTORS:
        samples[factor] = 1.0
        samples[factor + "_bucket"] = 5
    samples["state"] = desk_flow.STATES[0]
    samples["fold_end"] = folds[0]["test_end"]
    samples["flow_return_5s"] = 1.0
    samples["flow_return_60s"] = 1.0
    metrics, _, daily = desk_flow.flow_tables(samples, folds, [5, 60])
    pooled = metrics[(metrics["stage"] == "All") & (metrics["state"] == "All")]
    assert pooled.loc[pooled["horizon_seconds"] == 5, "pairs"].eq(1).all()
    assert pooled.loc[pooled["horizon_seconds"] == 60, "pairs"].eq(0).all()
    assert daily["horizon_seconds"].eq(5).all()


def test_flat_returns_remain_in_hit_rate_denominator():
    """A flat outcome is retained and is not counted as a correct directional call."""
    values = pd.DataFrame({"x": [1, 1, -1, 0], "y": [2, 0, -1, 9], "bucket": [5, 5, 1, 3]})
    result = desk_flow.paired_metrics(values)
    assert result["directional_calls"] == 3
    assert result["hit_rate"] == pytest.approx(2 / 3)
    assert result["zero_return_share"] == pytest.approx(0.25)


def test_calendar_bootstrap_counts_preserve_draw_size_and_seed():
    """Each circular sample contains the original number of calendar positions."""
    first = desk_flow.bootstrap_counts(17, 5, 50, 42)
    second = desk_flow.bootstrap_counts(17, 5, 50, 42)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first.sum(axis=1), np.full(50, 17))
    assert (first == 0).any()
    assert (first > 1).any()


def test_inference_retains_undefined_tests_in_holm_family():
    """One available factor still belongs to the full planned 75-test family."""
    dates = pd.date_range("2024-01-01", periods=10, tz="UTC")
    daily = pd.DataFrame({"date": dates, "factor": "persistent_flow", "horizon_seconds": 5,
                          "state": "All", "pairs": 3, "sum_x": 0, "sum_y": 0,
                          "sum_xx": 2, "sum_yy": 2, "sum_xy": 2})
    folds = [{"test_start": dates[0], "test_end": dates[-1] + pd.Timedelta(days=1)}]
    result = desk_flow.flow_inference(daily, folds, [5, 15, 30, 60, 300],
                                      {"block_days": [1, 2], "bootstrap_draws": 199, "seed": 42})
    assert len(result) == 75 * 2 * 2
    assert result["family_tests"].eq(75).all()
    available = result[result["status"] == "ok"]
    assert len(available) == 4
    assert available["estimate"].eq(1).all()
    assert available["p_holm"].eq(75 / 200).all()
    assert not result["supported_at_both_block_lengths"].any()


def test_roundtrip_cost_is_charged_once_and_delays_share_trades():
    """Two bps round-trip cost reduces five bps gross profit to three bps."""
    index = pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC")
    end = pd.Timestamp("2024-01-02", tz="UTC")
    samples = pd.DataFrame({"persistent_flow": [0.9, 0.8, -0.1], "long_threshold": 0.5,
                            "fold": "test", "fold_end": end, "state": desk_flow.STATES[0]}, index=index)
    for delay in [1, 60]:
        samples["execution_return_60s_delay_" + str(delay) + "s"] = 5.0
    settings = {"delays_seconds": [1, 60], "round_trip_costs_bps": [0, 2]}
    results, ledger = desk_flow.flow_economics(samples, [{"test_start": index[0], "test_end": end}], settings)
    pooled = results[results["stage"] == "All"]
    assert pooled["trades"].eq(2).all()
    assert pooled.loc[pooled["roundtrip_cost_bps"] == 2, "mean_net_bps"].eq(3).all()
    assert pooled["one_way_notional_turnover_approx"].eq(4).all()
    assert ((ledger["entry_time"] - ledger["ready_at"]).dt.total_seconds() == 1).all()
    assert ((ledger["exit_time"] - ledger["entry_time"]).dt.total_seconds() == 60).all()


def test_exit_open_at_fold_end_is_not_used():
    """The first opening price in the next fold is outside this evaluation window."""
    index = pd.DatetimeIndex([pd.Timestamp("2024-01-01", tz="UTC")])
    end = index[0] + pd.Timedelta(seconds=61)
    samples = pd.DataFrame({"persistent_flow": 0.9, "long_threshold": 0.5, "fold": "test",
                            "fold_end": end, "state": desk_flow.STATES[0],
                            "execution_return_60s_delay_1s": 999.0}, index=index)
    results, ledger = desk_flow.flow_economics(samples, [{"test_start": index[0], "test_end": end}],
                                              {"delays_seconds": [1], "round_trip_costs_bps": [0]})
    assert results["trades"].eq(0).all()
    assert ledger.empty


def test_overlapping_delayed_positions_are_skipped():
    """The longest delay scenario determines the common position cooldown."""
    start = pd.Timestamp("2024-01-01", tz="UTC")
    times = pd.DatetimeIndex([start + pd.Timedelta(seconds=i) for i in [0, 30, 59, 60, 120]])
    selected = desk_flow.non_overlapping_entries(times, 1, 60, 60)
    assert selected.tolist() == [True, False, False, False, True]


def test_small_history_produces_explicit_empty_results(flow_inputs):
    """Insufficient history remains visible instead of producing invented estimates."""
    features, targets, states, folds, settings = flow_inputs
    settings["min_fit_rows"] = 100000
    result = desk_flow.flow_research(features, targets, states, folds, settings)
    assert result["flow_fit_audit"]["status"].eq("insufficient_history").all()
    assert result["flow_metrics"]["pairs"].eq(0).all()
    assert result["flow_economic_sensitivity"]["trades"].eq(0).all()


def test_flow_pipeline_uses_three_fixed_hypotheses(flow_inputs):
    """End-to-end outputs retain all factors and all declared cost scenarios."""
    result = desk_flow.flow_research(*flow_inputs)
    assert set(result["flow_metrics"]["factor"]) == set(desk_flow.FACTORS)
    assert result["flow_inference"]["family_tests"].eq(75).all()
    assert set(result["flow_economic_sensitivity"]["roundtrip_cost_bps"]) == {0, 1, 2, 5, 10}
    assert result["flow_trade_ledger"]["signal"].gt(result["flow_trade_ledger"]["historical_threshold"]).all()


def test_frozen_flow_bundle_replays_without_refitting(flow_inputs, monkeypatch):
    """Frozen evaluation never touches a fitter, even if old feature rows change."""
    features, targets, states, folds, settings = flow_inputs
    fold = folds[0]
    fit = features.loc[(features.index >= fold["fit_start"]) & (features.index < fold["fit_end"])]
    cal = features.loc[(features.index >= fold["cal_start"]) & (features.index < fold["cal_end"])]
    bundle = desk_flow.fit_flow_bundle(fit, cal, targets, fold["fit_end"], settings)
    expected, _ = desk_flow.build_flow_samples(features, targets, states, folds, settings)
    def stop_fit(*args, **kwargs):
        raise AssertionError("A frozen replay called the fitter")
    monkeypatch.setattr(desk_flow, "fit_flow_bundle", stop_fit)
    changed = features.copy()
    changed.loc[changed.index < fold["test_start"], "return"] = 0.5
    observed, audit = desk_flow.build_flow_samples(changed, targets, states, folds, settings, {"toy": bundle})
    pd.testing.assert_frame_equal(expected, observed)
    assert audit["parameter_source"].eq("frozen_bundle").all()


def test_control_fits_purge_labels_at_the_fit_boundary():
    """Changing labels that cross fitting end cannot change a fitted control."""
    rng = np.random.default_rng(8)
    index = pd.date_range("2024-01-01", periods=100, freq="min", tz="UTC")
    frame = pd.DataFrame({"return": rng.normal(size=100) / 10000, "imbalance": rng.uniform(-1, 1, 100),
                          "flow_persistent": rng.uniform(-1, 1, 100), "momentum_5": rng.normal(size=100), "n": 60}, index=index)
    targets = pd.DataFrame({"flow_return_300s": 2 * frame["imbalance"] - frame["return"] * 10000}, index=index)
    end = index[-1] + pd.Timedelta(minutes=1)
    cal = frame.copy()
    cal.index += pd.Timedelta(days=1)
    settings = {"min_fit_rows": 20, "min_calibration_rows": 20, "flow_horizons_seconds": [300]}
    first = desk_flow.fit_flow_bundle(frame, cal, targets, end, settings)
    targets.loc[index[-4:], "flow_return_300s"] = 1e9
    second = desk_flow.fit_flow_bundle(frame, cal, targets, end, settings)
    assert first["controls"] == second["controls"]
    model = first["controls"]["300"]
    assert model["fit_samples"] == 96
    assert pd.Timestamp(model["fit_last_target_end"]) == end
    predictions = desk_flow.control_predictions(frame, model)
    true_values = 2 * frame["imbalance"] - frame["return"] * 10000
    np.testing.assert_allclose(predictions["reversal_flow"], true_values, atol=1e-10)
    assert np.mean((predictions["reversal"] - true_values) ** 2) > 0.1


def test_matched_controls_are_earlier_unique_context_matched_and_price_blind():
    """Matching ignores returns and never borrows a future or already-used control."""
    index = pd.date_range("2024-01-01", periods=8, freq="5min", tz="UTC")
    end = index[0] + pd.Timedelta(days=1)
    samples = pd.DataFrame({"persistent_flow": [0, 1, 1, 0, 1, 0, 0, 1], "long_threshold": .5,
                            "fold": "one", "fold_end": end, "state": desk_flow.STATES[0]}, index=index)
    samples.loc[index[5], "state"] = desk_flow.STATES[1]
    samples["execution_return_60s_delay_1s"] = np.arange(8)
    work, pairs = desk_flow.matched_flow_pairs(samples, {"delays_seconds": [1]})
    assert pairs.to_dict("list") == {"signal_position": [1, 4, 7], "control_position": [0, 3, 6]}
    assert pairs["control_position"].is_unique
    assert (pairs["control_position"] < pairs["signal_position"]).all()
    samples["execution_return_60s_delay_1s"] = np.arange(8)[::-1] * 1e6
    _, changed = desk_flow.matched_flow_pairs(samples, {"delays_seconds": [1]})
    pd.testing.assert_frame_equal(pairs, changed)


def test_matched_costs_and_exposure_are_equal_in_both_arms():
    """Round-trip costs cancel in the paired incremental-return comparison."""
    index = pd.date_range("2024-01-01", periods=4, freq="5min", tz="UTC")
    end = index[0] + pd.Timedelta(days=1)
    samples = pd.DataFrame({"persistent_flow": [0, 1, 0, 1], "long_threshold": .5,
                            "fold": "one", "fold_end": end, "state": desk_flow.STATES[0],
                            "execution_return_60s_delay_1s": [1, 4, 2, 5]}, index=index)
    settings = {"delays_seconds": [1], "round_trip_costs_bps": [0, 2], "bootstrap_draws": 19, "block_days": [1, 2]}
    results = desk_flow.matched_flow_tables(samples, [{"test_start": index[0], "test_end": end}], settings)
    pooled = results["flow_matched_scores"].query("stage == 'All'")
    assert pooled["incremental_bps"].eq(3).all()
    assert pooled["matched_pairs"].eq(2).all()
    assert pooled["unmatched_signals"].eq(0).all()
    assert pooled["signal_holding_seconds"].equals(pooled["control_holding_seconds"])
    assert pooled["signal_one_way_notional_units"].equals(pooled["control_one_way_notional_units"])
    costly = pooled.loc[pooled["roundtrip_cost_bps"] == 2].iloc[0]
    assert costly["mean_signal_net_bps"] == pytest.approx(2.5)
    assert costly["mean_control_net_bps"] == pytest.approx(-0.5)
    assert results["flow_matched_inference"]["family_tests"].eq(1).all()


def test_state_slope_sufficient_statistics_match_direct_regression():
    """State-specific slopes include intercepts and use the shared factor scale."""
    x = np.array([-2, -1, 0, 1, 2], dtype=float)
    y = 10 + 3 * x
    sums = np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])
    assert desk_flow.slopes_from_sums(sums) == pytest.approx(3)


def test_interaction_omnibus_distinguishes_equal_and_different_state_slopes():
    """The interaction test asks about slope differences, not separate significance."""
    index = pd.date_range("2024-01-01", periods=12 * 24, freq="h", tz="UTC")
    state_index = np.arange(len(index)) % 4
    x = np.sin(np.arange(len(index)) / 3)
    samples = pd.DataFrame({"state": np.asarray(desk_flow.STATES)[state_index],
                            "fold_end": index[-1] + pd.Timedelta(days=1)}, index=index)
    for factor in desk_flow.FACTORS:
        samples[factor + "_z"] = x
    samples["flow_return_60s"] = 4 + x
    folds = [{"test_start": index[0], "test_end": index[-1] + pd.Timedelta(hours=1)}]
    settings = {"flow_horizons_seconds": [60], "bootstrap_draws": 199, "block_days": [1, 2], "seed": 42}
    equal = desk_flow.interaction_tables(samples, folds, settings)
    assert equal["flow_interaction_inference"]["family_tests"].eq(3).all()
    assert not equal["flow_interaction_inference"]["supported_at_both_block_lengths"].any()
    samples["flow_return_60s"] = 4 + x * (state_index + 1)
    different = desk_flow.interaction_tables(samples, folds, settings)
    assert different["flow_interaction_inference"]["supported_at_both_block_lengths"].all()
    contrast = different["flow_interaction_contrasts"]
    high_low = contrast[contrast["state"] == desk_flow.STATES[0]]
    np.testing.assert_allclose(high_low["slope_difference"], -2, atol=1e-10)


def test_short_holdout_keeps_point_estimates_without_claiming_block_support(flow_inputs):
    """A short sample is not made significant by relaxing the fixed block rule."""
    features, targets, states, folds, settings = flow_inputs
    settings.update({"block_days": [7, 28], "bootstrap_draws": 19})
    result = desk_flow.flow_research(features, targets, states, folds, settings)
    for name in ["flow_control_inference", "flow_matched_inference", "flow_interaction_inference"]:
        assert result[name]["status"].eq("insufficient_blocks").all()
        assert result[name]["p_holm"].isna().all()
        assert not result[name]["supported_at_both_block_lengths"].any()
