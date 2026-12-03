"""Check forecast timing and probability calculations with small examples."""

import numpy as np
import pandas as pd
import pytest

import desk
import desk_data


def model_rows():
    """Build two weeks of completed observations with varied activity."""
    index = pd.date_range("2024-01-01", periods=14 * 24, freq="h", tz="UTC")
    x = np.arange(len(index), dtype=float)
    frame = pd.DataFrame(index=index)
    for window in [5, 15, 30, 60, 120]:
        frame["turnover_" + str(window)] = 1000 + x * (1 + window / 120)
        frame["trades_" + str(window)] = 10 + x / (window + 1)
        frame["variance_" + str(window)] = 1e-8 * (1 + x / (window + 1))
    frame["variance_ewma"] = 1e-8 * (1 + x / 60)
    frame["turnover_ewma"] = 1000 + x
    frame["turnover_usdt"] = 20000 + x * 100
    frame["variance_bps2"] = 2 + x / 20
    frame["abs_return_bps"] = 1 + x / 100
    frame["buy_mae_bps"] = 2 + x / 100
    frame["sell_mae_bps"] = 3 + x / 100
    frame["target_end"] = frame.index + pd.Timedelta(minutes=15)
    return frame


def test_monthly_folds_use_only_earlier_fit_and_calibration_windows():
    """Leave a full calibration window between fitting and each test month."""
    index = pd.date_range("2023-01-01", "2023-05-01", freq="5min", tz="UTC", inclusive="left")
    settings = {"fit_days": 10, "calibration_days": 3,
                "min_fit_rows": 20, "min_calibration_rows": 10,
                "decision_step_minutes": 5}
    folds = desk.make_folds(index, settings)
    assert len(folds) >= 3
    for fold in folds:
        assert fold["fit_end"] == fold["cal_start"]
        assert fold["cal_end"] == fold["test_start"]
        assert fold["fit_end"] - fold["fit_start"] == pd.Timedelta(days=10)
        assert fold["cal_end"] - fold["cal_start"] == pd.Timedelta(days=3)
        assert fold["fit_start"] >= index.min()
        assert fold["fit_start"] < fold["fit_end"] < fold["test_start"] < fold["test_end"]
        assert fold["test_start"].day == 1
    for first, second in zip(folds, folds[1:]):
        assert first["test_end"] <= second["test_start"]


def test_split_keeps_boundary_completion_but_purges_crossing_labels():
    """A target can finish at the boundary, but cannot use the next period."""
    start = pd.Timestamp("2025-02-01", tz="UTC")
    end = start + pd.Timedelta(minutes=20)
    index = pd.DatetimeIndex([start + pd.Timedelta(minutes=m) for m in [-1, 0, 5, 15, 16, 20]])
    frame = pd.DataFrame({"target_end": index + pd.Timedelta(minutes=5)}, index=index)
    selected = desk.purged_rows(frame, start, end)
    assert selected.index.tolist() == [start, start + pd.Timedelta(minutes=5), start + pd.Timedelta(minutes=15)]
    assert (selected["target_end"] <= end).all()


@pytest.mark.parametrize("target,models", [
    ("turnover_usdt", ["unconditional", "seasonal", "seasonal_recent", "seasonal_activity", "persistence", "turnover_ewma"]),
    ("variance_bps2", ["unconditional", "seasonal", "recent", "ewma", "har", "har_activity"]),
    ("buy_mae_bps", ["unconditional", "seasonal", "recent", "ewma", "har", "har_activity"]),
])
def test_prediction_never_reads_future_target_values(target, models):
    """Changing an evaluation outcome must leave its forecast unchanged."""
    fit = model_rows()
    future = fit.iloc[-24:].copy()
    future.index = future.index + pd.Timedelta(days=90)
    changed = future.copy()
    changed[target] = np.linspace(1e6, 1e12, len(changed))
    for name in models:
        fitted = desk.fit_log_model(fit, target, name, 15)
        expected = desk.predict_log(future, fitted)
        actual = desk.predict_log(changed, fitted)
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_unconditional_model_uses_log_training_level():
    """A constant forecast should use the supplied training sample only."""
    frame = model_rows().iloc[:3].copy()
    frame["turnover_usdt"] = [0.0, 3.0, 8.0]
    fitted = desk.fit_log_model(frame, "turnover_usdt", "unconditional", 15)
    predictions = desk.predict_log(frame, fitted)
    expected = np.mean(np.log1p([0.0, 3.0, 8.0]))
    np.testing.assert_allclose(predictions, expected)


def test_capacity_baselines_use_completed_activity_in_original_units():
    """Persistence uses the matching past horizon; EWMA uses its past minute rate."""
    frame = model_rows()
    for horizon in [5, 15, 30, 60]:
        for model, field in [("persistence", "turnover_" + str(horizon)), ("turnover_ewma", "turnover_ewma")]:
            fitted = desk.fit_log_model(frame, "turnover_usdt", model, horizon)
            predicted = np.expm1(desk.predict_log(frame, fitted))
            np.testing.assert_allclose(predicted, frame[field].to_numpy() * horizon)


def test_extended_forecast_family_retains_all_72_planned_checks():
    """Calibrated and raw persistence controls remain in the family when undefined."""
    dates = pd.date_range("2024-01-01", periods=20, tz="UTC")
    daily = pd.DataFrame({"date": dates, "samples": 10, "baseline_loss_sum": 30.0,
                          "candidate_loss_sum": 20.0, "loss_difference_sum": 10.0,
                          "test_id": "risk_activity_h15"})
    settings = {"horizons_minutes": [5, 15, 30, 60], "block_days": [1, 2], "bootstrap_draws": 199,
                "capacity_models": ["unconditional", "seasonal", "seasonal_recent", "seasonal_activity", "persistence", "turnover_ewma"]}
    result = desk.forecast_inference(daily, settings)
    assert len(result) == 72 * 2 * 2
    assert result["family_tests"].eq(72).all()
    risk = result[result["test_id"] == "risk_activity_h15"]
    np.testing.assert_allclose(risk["baseline_loss"], 3)
    np.testing.assert_allclose(risk["candidate_loss"], 2)
    np.testing.assert_allclose(risk["estimate"], 1)
    np.testing.assert_allclose(risk["ci95_low"], 1)
    np.testing.assert_allclose(risk["ci95_high"], 1)
    assert risk["relative_loss_improvement_pct"].isna().all()


def test_quantile_calibration_preserves_zero_mass_and_short_sample_status():
    """Strict and inclusive coverage bracket ties; short periods have no block CI."""
    index = pd.date_range("2024-01-01", periods=27, freq="D", tz="UTC")
    frame = pd.DataFrame(index=index)
    actual = np.zeros(len(frame))
    predicted = {key: np.zeros(len(frame)) for key in ["mean", "q50", "q90", "q95"]}
    parts = []
    settings = {"primary_horizon_minutes": 15, "block_days": [7, 28], "bootstrap_draws": 199}
    desk.add_risk_calibration_days(parts, frame, actual, predicted, np.zeros(len(frame)), 1.0,
                                   {"tercile_edges": [1.0, 2.0]},
                                   {"horizon_minutes": 15, "target": "buy_mae_bps", "model": "har_activity"}, settings)
    coverage, reliability = desk.risk_calibration_tables(pd.concat(parts), settings)
    all_rows = coverage[(coverage.stage == "All") & (coverage.grouping == "All")]
    assert all_rows.strict_coverage.eq(0).all()
    assert all_rows.inclusive_coverage.eq(1).all()
    assert all_rows.mass_at_quantile.eq(1).all()
    assert all_rows.status.eq("insufficient_blocks").all()
    assert all_rows.inclusive_coverage_ci95_low.isna().all()
    assert reliability.tail_probability_error.eq(0).all()


def test_risk_reliability_keeps_paired_tail_errors():
    """A constant calibration miss has the same point and bootstrap error."""
    index = pd.date_range("2024-01-01", periods=16, freq="D", tz="UTC")
    frame = pd.DataFrame(index=index)
    actual = np.ones(len(frame))
    predicted = {key: np.ones(len(frame)) for key in ["mean", "q50", "q90", "q95"]}
    parts = []
    settings = {"primary_horizon_minutes": 15, "block_days": [1, 2], "bootstrap_draws": 199}
    desk.add_risk_calibration_days(parts, frame, actual, predicted, np.full(len(frame), .8), 1.0,
                                   {"tercile_edges": [.5, 2.0]},
                                   {"horizon_minutes": 5, "target": "variance_bps2", "model": "har_activity"}, settings)
    _, reliability = desk.risk_calibration_tables(pd.concat(parts), settings)
    np.testing.assert_allclose(reliability.tail_probability_error, .2)
    np.testing.assert_allclose(reliability.tail_probability_error_ci95_low, .2)
    np.testing.assert_allclose(reliability.tail_probability_error_ci95_high, .2)
    assert reliability.status.eq("ok").all()


def test_seasonal_model_falls_back_for_unseen_calendar_bucket():
    """A new weekday and hour must still receive a finite historical forecast."""
    frame = model_rows().iloc[::24].copy()
    fitted = desk.fit_log_model(frame, "turnover_usdt", "seasonal", 15)
    future = frame.iloc[:2].copy()
    future.index = future.index + pd.Timedelta(hours=12)
    prediction = desk.predict_log(future, fitted)
    assert np.isfinite(prediction).all()


def test_empirical_completion_probability_includes_exact_threshold():
    """An order is complete when capacity equals the required turnover."""
    residuals = np.log1p([0.0, 3.0, 8.0])
    prediction = np.zeros(5)
    thresholds = np.array([0.0, 3.0, 3.01, 8.0, 9.0])
    probability = desk.survival_probability(prediction, residuals, thresholds)
    np.testing.assert_allclose(probability, [1.0, 2 / 3, 1 / 3, 1 / 3, 0.0])


def test_zero_volume_mass_is_retained_in_completion_probability():
    """Observed zero activity is a valid outcome, not a missing row."""
    residuals = np.log1p([0.0, 0.0, 0.0, 10.0])
    probability = desk.survival_probability(np.zeros(3), residuals, np.array([0.0, 0.01, 10.0]))
    np.testing.assert_allclose(probability, [1.0, 0.25, 0.25])


def test_completion_probability_decreases_as_order_size_increases():
    """Larger required turnover cannot raise the completion probability."""
    residuals = np.log1p([0.0, 10.0, 50.0, 100.0, 1000.0])
    thresholds = np.array([0.0, 1.0, 10.0, 40.0, 500.0, 2000.0])
    probability = desk.survival_probability(np.zeros(len(thresholds)), residuals, thresholds)
    assert ((probability >= 0) & (probability <= 1)).all()
    assert (np.diff(probability) <= 0).all()


def test_state_thresholds_come_from_supplied_past_predictions():
    """Use the historical medians even when future predictions are extreme."""
    capacity = np.array([10.0, 20.0, 30.0, np.nan])
    risk = np.array([1.0, 2.0, 3.0, np.nan])
    thresholds = desk.state_thresholds(capacity, risk)
    np.testing.assert_allclose(thresholds, [20.0, 2.0])
    states = desk.assign_states(np.array([1e12, 5.0]), np.array([0.5, 1e12]), *thresholds)
    assert list(states) == ["High capacity / Low risk", "Low capacity / High risk"]
    np.testing.assert_allclose(desk.state_thresholds(capacity, risk), thresholds)


def test_state_assignment_covers_four_states_and_boundary_equality():
    """The same thresholds must give consistent state names and tie handling."""
    capacity = np.array([10.0, 10.0, 1.0, 1.0, 5.0])
    risk = np.array([1.0, 10.0, 1.0, 10.0, 5.0])
    states = desk.assign_states(capacity, risk, 5.0, 5.0)
    assert list(states) == ["High capacity / Low risk", "High capacity / High risk",
                            "Low capacity / Low risk", "Low capacity / High risk",
                            "High capacity / High risk"]


def test_calibration_distribution_has_ordered_nonnegative_quantiles():
    """Positive targets retain their units after log-scale calibration."""
    frame = model_rows()
    fit = frame.iloc[:200]
    cal = frame.iloc[200:]
    fitted = desk.fit_log_model(fit, "buy_mae_bps", "har", 15)
    distribution = desk.calibrate_distribution(cal, "buy_mae_bps", fitted)
    prediction = desk.distribution_forecast(desk.predict_log(cal, fitted), distribution)
    assert np.isfinite(prediction["mean"]).all()
    assert (prediction["q50"] >= 0).all()
    assert (prediction["q50"] <= prediction["q90"]).all()
    assert (prediction["q90"] <= prediction["q95"]).all()


def test_calibration_does_not_drop_zero_targets():
    """A quiet calibration period must keep its zero observations."""
    frame = model_rows().iloc[:20].copy()
    frame["turnover_usdt"] = 0.0
    fitted = desk.fit_log_model(frame.iloc[:10], "turnover_usdt", "unconditional", 15)
    distribution = desk.calibrate_distribution(frame.iloc[10:], "turnover_usdt", fitted)
    assert len(distribution["residuals"]) == 10
    np.testing.assert_allclose(distribution["residuals"], 0.0)
    prediction = desk.distribution_forecast(np.zeros(2), distribution)
    np.testing.assert_allclose(prediction["mean"], 0.0)
    np.testing.assert_allclose(prediction["q95"], 0.0)


def test_distribution_mean_matches_its_nonnegative_empirical_outcomes():
    """Clip each outcome before averaging, so quiet outcomes do not offset gains."""
    frame = model_rows().iloc[:4].copy()
    frame["turnover_usdt"] = [0.0, 3.0, 0.0, 3.0]
    fitted = desk.fit_log_model(frame, "turnover_usdt", "unconditional", 15)
    distribution = desk.calibrate_distribution(frame, "turnover_usdt", fitted)
    predictions = np.array([0.0, np.log(2), -0.1])
    result = desk.distribution_forecast(predictions, distribution)
    expected = []
    for value in predictions:
        outcomes = np.maximum(np.expm1(value + distribution["residuals"]), 0)
        expected.append(outcomes.mean())
    np.testing.assert_allclose(result["mean"], expected)


def test_variance_loss_accepts_zero_observed_variance():
    """Keep quiet windows in QLIKE and guard zero forecast denominators."""
    actual = np.array([0.0, 1.0, 4.0])
    forecast = np.array([0.0, 1.0, 4.0])
    loss = desk.qlike_loss(actual, forecast)
    assert np.isfinite(loss).all()
    np.testing.assert_allclose(loss, [np.log(1e-8), 1.0, np.log(4) + 1])
    assert desk.qlike_loss([4.0], [4.0])[0] < desk.qlike_loss([4.0], [2.0])[0]
    assert desk.qlike_loss([4.0], [4.0])[0] < desk.qlike_loss([4.0], [8.0])[0]


def test_pinball_loss_penalises_upper_tail_underprediction_more():
    """A 95th-percentile forecast should penalise misses above it heavily."""
    loss = desk.pinball_loss(np.array([0.0, 1.0, 2.0]), np.ones(3), .95)
    np.testing.assert_allclose(loss, [0.05, 0.0, 0.95])


def test_invalid_forecasts_do_not_receive_a_market_state():
    """Missing risk or capacity cannot silently become a low-risk state."""
    states = desk.assign_states(np.array([np.nan, 1.0]), np.array([1.0, np.nan]), 5.0, 5.0)
    assert list(states) == [None, None]


def test_forecast_inference_keeps_all_planned_comparisons():
    """One available comparison must still use the full 24-test adjustment."""
    dates = pd.date_range("2024-01-01", periods=10, tz="UTC")
    daily = pd.DataFrame({"date": dates, "samples": 10,
                          "loss_difference_sum": 20.0, "test_id": "capacity_recent_h5"})
    settings = {"horizons_minutes": [5, 15, 30, 60],
                "block_days": [1, 2], "bootstrap_draws": 199}
    result = desk.forecast_inference(daily, settings)
    assert len(result) == 24 * 2 * 2
    assert result["family_tests"].eq(24).all()
    available = result[result["status"] == "ok"]
    assert len(available) == 4
    np.testing.assert_allclose(available["estimate"], 2.0)
    np.testing.assert_allclose(available["p_holm"], 24 / 200)
    assert not result["improves_at_both_block_lengths"].any()


def test_completion_quantiles_keep_unfinished_orders_in_denominator():
    """A short deadline cannot produce a success-only completion quantile."""
    times = np.array([1.0, 2.0, np.inf, np.inf, np.nan])
    assert desk.censored_quantile(times, .5) == 2.0
    assert np.isnan(desk.censored_quantile(times, .95))
    assert np.isnan(desk.censored_quantile([np.inf, np.inf], .5))
    assert np.isnan(desk.censored_quantile([np.nan], .5))


def test_conditional_capacity_scores_use_paired_rows_and_sample_weights():
    """Check weekend errors, supplied past states and unequal fold sizes directly."""
    index = pd.to_datetime(["2024-01-05 23:55", "2024-01-06 00:00",
                            "2024-01-06 00:05", "2024-01-08 12:00"], utc=True)
    frame = pd.DataFrame({"turnover_usdt": [100.0, 200.0, 0.0, 400.0]}, index=index)
    predictions = {"seasonal": np.full(4, 120.0), "seasonal_recent": np.array([110.0, 180.0, 0.0, 350.0])}
    probabilities = {"seasonal": np.full(4, .5), "seasonal_recent": np.array([.4, .8, 0.0, .9])}
    high = np.array([True, False, True, False])
    metadata = {"fold": "first", "year": "2024", "horizon_minutes": 5, "capacity_group_model": "seasonal_recent"}
    rows = desk.capacity_group_scores(frame, predictions, probabilities, high, metadata, 10, .05)
    result = pd.DataFrame(rows)
    weekend = result[(result["model"] == "seasonal_recent") & (result["group"] == "Weekend")].iloc[0]
    assert weekend["samples"] == 2
    assert weekend["mae_usdt"] == pytest.approx(10.0)
    assert weekend["mae_gain_vs_seasonal_usdt"] == pytest.approx(90.0)
    assert weekend["brier"] == pytest.approx(.02)
    assert weekend["brier_gain_vs_seasonal"] == pytest.approx(.23)
    assert weekend["completion_rate"] == .5
    high_result = result[(result["model"] == "seasonal_recent") & (result["group"] == "High")].iloc[0]
    assert high_result["samples"] == 2
    assert high_result["mae_usdt"] == pytest.approx(5.0)
    assert high_result["completion_rate"] == 0.0
    for _, group in result.groupby(["model", "grouping"]):
        assert group["samples"].sum() == len(frame)

    split_rows = []
    for selection in [slice(0, 1), slice(1, 4)]:
        means = {name: values[selection] for name, values in predictions.items()}
        probs = {name: values[selection] for name, values in probabilities.items()}
        split_rows.extend(desk.capacity_group_scores(frame.iloc[selection], means, probs, high[selection], metadata, 10, .05))
    keys = ["model", "grouping", "group"]
    metrics = ["mae_usdt", "log_mae", "brier", "mae_gain_vs_seasonal_usdt", "brier_gain_vs_seasonal"]
    pooled = desk.period_summary(pd.DataFrame(split_rows), keys, metrics)
    expected = result.set_index(keys)[["samples"] + metrics].sort_index()
    actual = pooled[pooled["stage"] == "All"].set_index(keys)[["samples"] + metrics].sort_index()
    pd.testing.assert_frame_equal(actual, expected)


def minute_example():
    """Include a missing minute, a partial minute and observed zero turnover."""
    index = pd.date_range("2024-01-01 23:45", periods=40, freq="min", tz="UTC")
    frame = pd.DataFrame(index=index)
    frame["open"] = 100 + np.arange(40) / 10
    frame["close"] = frame["open"] + 0.05
    frame["high"] = frame["close"] + 0.2
    frame["low"] = frame["open"] - 0.3
    frame["quote_volume"] = np.array([0, 10, 20, 0, 30] * 8, dtype=float)
    frame["volume"] = frame["quote_volume"] / frame["close"]
    frame["trade_count"] = (frame["quote_volume"] > 0).astype(int)
    frame["taker_buy_quote_volume"] = frame["quote_volume"] / 2
    frame["n"] = 60
    frame["valid_returns"] = 60
    frame["rv2"] = (np.arange(40) + 1) * 1e-8
    frame.loc[index[15], "n"] = 30
    frame = frame.drop(index[10])
    return desk_data.minute_features(frame)


def test_future_labels_match_direct_clock_based_calculation():
    """Check forward labels by looking up each future clock minute explicitly."""
    minute = minute_example()
    result = desk_data.make_targets(minute, 5)
    for ready, row in result.iterrows():
        current = ready - pd.Timedelta(minutes=1)
        future = pd.date_range(ready, periods=5, freq="min")
        valid = minute.loc[current, "n"] == 60
        valid = valid and future.isin(minute.index).all()
        if valid:
            valid = (minute.loc[future, "n"] == 60).all()
        if not valid:
            assert pd.isna(row["turnover_usdt"])
            assert pd.isna(row["variance_bps2"])
            assert pd.isna(row["buy_mae_bps"])
            continue
        values = minute.loc[future]
        price = minute.loc[current, "close"]
        assert row["turnover_usdt"] == pytest.approx(values["quote_volume"].sum())
        assert row["variance_bps2"] == pytest.approx(values["rv2"].sum() * 1e8)
        assert row["abs_return_bps"] == pytest.approx(abs(np.log(values["close"].iloc[-1] / price)) * 10000)
        assert row["buy_mae_bps"] == pytest.approx(max(values["high"].max() / price - 1, 0) * 10000)
        assert row["sell_mae_bps"] == pytest.approx(max(1 - values["low"].min() / price, 0) * 10000)


def test_completion_times_match_direct_turnover_accumulation():
    """Count all eligible orders, including those unfinished at the deadline."""
    minute = minute_example()
    anchors = (minute.index + pd.Timedelta(minutes=1))[::3]
    for required in [0.0, 10.0, 30.0, 1000.0]:
        result = desk_data.completion_times(minute, anchors, required, 5)
        for ready, observed in result.items():
            future = pd.date_range(ready, periods=5, freq="min")
            current = ready - pd.Timedelta(minutes=1)
            valid = minute.loc[current, "n"] == 60 and future.isin(minute.index).all()
            if valid:
                valid = (minute.loc[future, "n"] == 60).all()
            if not valid:
                assert pd.isna(observed)
                continue
            expected = np.inf
            running = 0.0
            if required == 0:
                expected = 0.0
            else:
                for elapsed, time in enumerate(future, 1):
                    running += minute.loc[time, "quote_volume"]
                    if running >= required:
                        expected = elapsed
                        break
            assert observed == expected


def test_later_outcomes_cannot_change_earlier_walk_forward_predictions(tmp_path, monkeypatch):
    """Perturb a later test segment and compare forecasts made before it."""
    index = pd.date_range("2024-01-01", "2024-01-05", freq="min", tz="UTC", inclusive="left")
    x = np.arange(len(index), dtype=float)
    minute = pd.DataFrame(index=index)
    minute["close"] = 100 * np.exp(0.002 * np.sin(x / 41) + x * 1e-6)
    minute["open"] = minute["close"]
    minute["high"] = minute["close"] * 1.0002
    minute["low"] = minute["close"] * 0.9999
    minute["quote_volume"] = 1e6 * (1.2 + np.sin(x / 53))
    minute["volume"] = minute["quote_volume"] / minute["close"]
    minute["trade_count"] = 100 + (x % 100)
    minute["taker_buy_quote_volume"] = minute["quote_volume"] * (0.5 + 0.1 * np.sin(x / 17))
    minute["n"] = 60
    minute["valid_returns"] = 60
    minute["rv2"] = 1e-8 * (1.2 + np.sin(x / 67))
    minute = desk_data.minute_features(minute)
    features = desk_data.add_desk_features(minute)
    features.index = (features.index + pd.Timedelta(minutes=1)).rename("ready_at")
    features = features.loc[features.index.minute % 5 == 0]
    fold = {"fold": "2024-01", "fit_start": pd.Timestamp("2024-01-01", tz="UTC"),
            "fit_end": pd.Timestamp("2024-01-03", tz="UTC"),
            "cal_start": pd.Timestamp("2024-01-03", tz="UTC"),
            "cal_end": pd.Timestamp("2024-01-04", tz="UTC"),
            "test_start": pd.Timestamp("2024-01-04", tz="UTC"),
            "test_end": pd.Timestamp("2024-01-05", tz="UTC")}
    settings = {"horizons_minutes": [5], "min_fit_rows": 20, "min_calibration_rows": 20,
                "seasonal_shrinkage": 30,
                "capacity_models": ["unconditional", "seasonal", "seasonal_recent", "seasonal_activity", "persistence", "turnover_ewma"],
                "risk_models": ["unconditional", "seasonal", "recent", "ewma", "har", "har_activity"],
                "order_notionals_usdt": [100000], "participation_rates": [.05],
                "primary_order_notional_usdt": 100000, "primary_participation_rate": .05,
                "state_threshold_quantiles": [.4, .5, .6],
                "capacity_state_model": "seasonal_recent", "risk_state_model": "har_activity"}
    tables, before = desk.run_forecasts(minute, features, [fold], settings, tmp_path / "before")
    conditional = tables["capacity_conditional_scores"]
    conditional = conditional[conditional["stage"] == "All"]
    overall = tables["forecast_scores"]
    overall = overall[(overall["stage"] == "All") & (overall["target"] == "turnover_usdt")].set_index("model")
    for (model, grouping), group in conditional.groupby(["model", "grouping"]):
        assert group["samples"].sum() == overall.loc[model, "samples"]
        assert np.average(group["mae_usdt"], weights=group["samples"]) == pytest.approx(overall.loc[model, "mae"])
        assert np.average(group["log_mae"], weights=group["samples"]) == pytest.approx(overall.loc[model, "log_mae"])
    cutoff = pd.Timestamp("2024-01-04 12:00", tz="UTC")
    changed = minute.copy()
    later = changed.index >= cutoff
    changed.loc[later, "quote_volume"] *= 100
    changed.loc[later, "taker_buy_quote_volume"] *= 100
    changed.loc[later, "rv2"] *= 1000
    changed_features = desk_data.add_desk_features(changed)
    changed_features.index = (changed_features.index + pd.Timedelta(minutes=1)).rename("ready_at")
    changed_features = changed_features.loc[changed_features.index.minute % 5 == 0]
    _, after = desk.run_forecasts(changed, changed_features, [fold], settings, tmp_path / "after")
    columns = ["capacity_forecast_usdt", "variance_forecast_bps2", "buy_mae_q95_bps",
               "sell_mae_q95_bps", "capacity_threshold_usdt", "variance_threshold_bps2", "state"]
    pd.testing.assert_frame_equal(before.loc[before.index <= cutoff, columns],
                                  after.loc[after.index <= cutoff, columns])
    raw = tables["capacity_raw_scores"]
    raw = raw[(raw.stage == "All") & (raw.model == "persistence")].iloc[0]
    expected_prediction = features.loc[before.index, "turnover_5"].to_numpy() * 5
    expected_error = np.abs(np.log1p(before.turnover_usdt) - np.log1p(expected_prediction)).mean()
    assert raw.log_mae == pytest.approx(expected_error)

    work = features.join(desk_data.make_targets(minute, 5), how="inner")
    bundle = desk.fit_forecast_bundle(work, fold, settings, 5)
    evaluation_features = features.copy()
    evaluation_features.loc[evaluation_features.index < fold["test_start"]] = np.nan

    def forbid_refitting(*args, **kwargs):
        """A frozen evaluation must not fit models or recalculate cutoffs."""
        raise AssertionError("Frozen evaluation called a fitting function")

    monkeypatch.setattr(desk, "fit_log_model", forbid_refitting)
    monkeypatch.setattr(desk, "calibrate_distribution", forbid_refitting)
    monkeypatch.setattr(desk, "state_thresholds", forbid_refitting)
    _, replayed = desk.run_forecasts(minute, evaluation_features, [fold], settings,
                                     tmp_path / "replay", frozen_models={"5": bundle})
    pd.testing.assert_frame_equal(before, replayed)
    bundle["audit"]["calibration_last_target_end"] = (fold["test_start"] + pd.Timedelta(minutes=1)).isoformat()
    with pytest.raises(ValueError, match="extend into the holdout"):
        desk.run_forecasts(minute, evaluation_features, [fold], settings,
                           tmp_path / "invalid", frozen_models={"5": bundle})
