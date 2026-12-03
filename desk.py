"""Study historical trading capacity, waiting risk and conditional trade flow."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from analysis import block_indices, holm_adjust
from download import (
    config_identity, create_lock, day_windows, manifest_path, now_utc,
    read_json, remove_lock, sha256_file, write_json,
)
from quality import audit
from run import load_config


RISK_TARGETS = ["variance_bps2", "abs_return_bps", "buy_mae_bps", "sell_mae_bps"]
STATE_NAMES = ["High capacity / Low risk", "High capacity / High risk",
               "Low capacity / Low risk", "Low capacity / High risk"]


def load_research_config(path):
    """Read the fixed research choices before looking at any results."""
    settings = read_json(path)
    if settings["horizons_minutes"] != [5, 15, 30, 60]:
        raise ValueError("Use the four planned capacity and risk horizons.")
    if settings["flow_horizons_seconds"] != [5, 15, 30, 60, 300]:
        raise ValueError("Use the five planned flow horizons.")
    if settings["decision_step_minutes"] != 5:
        raise ValueError("This design uses one decision every five minutes.")
    if settings["fit_days"] < 90 or settings["calibration_days"] < 14:
        raise ValueError("Use at least 90 fitting days and 14 calibration days.")
    if settings["bootstrap_draws"] < 199 or settings["block_days"] != [7, 28]:
        raise ValueError("Use the planned daily block lengths and enough draws.")
    if settings["seed"] != 42:
        raise ValueError("This frozen design uses seed 42.")
    if set(settings["capacity_models"]) != {"unconditional", "seasonal", "persistence", "turnover_ewma", "seasonal_recent", "seasonal_activity"}:
        raise ValueError("Use the six planned capacity models.")
    if set(settings["risk_models"]) != {"unconditional", "seasonal", "recent", "ewma", "har", "har_activity"}:
        raise ValueError("Use the six planned risk models.")
    if any(p <= 0 or p > 1 for p in settings["participation_rates"]):
        raise ValueError("Participation rates must be fractions in (0, 1].")
    if any(n <= 0 for n in settings["order_notionals_usdt"]):
        raise ValueError("Order notionals must be positive.")
    return settings


def make_folds(index, settings):
    """Refit monthly using a past fitting window and a separate calibration window."""
    if len(index) == 0:
        return []
    first = index.min().normalize()
    end = index.max()
    warmup = first + pd.Timedelta(days=settings["fit_days"] + settings["calibration_days"])
    start = pd.Timestamp(year=warmup.year, month=warmup.month, day=1, tz="UTC")
    if start < warmup:
        start += pd.offsets.MonthBegin(1)
    folds = []
    while start < end:
        right = min(start + pd.offsets.MonthBegin(1), end)
        cal_start = start - pd.Timedelta(days=settings["calibration_days"])
        folds.append({"fold": start.strftime("%Y-%m"),
                      "fit_start": cal_start - pd.Timedelta(days=settings["fit_days"]),
                      "fit_end": cal_start, "cal_start": cal_start, "cal_end": start,
                      "test_start": start, "test_end": right})
        start += pd.offsets.MonthBegin(1)
    return folds


def purged_rows(frame, start, end):
    """Keep only labels that finish within the requested chronological stage."""
    mask = (frame.index >= start) & (frame.index < end)
    mask &= frame["target_end"] <= end
    return frame.loc[mask]


def seasonal_keys(index):
    """Use weekday and UTC hour as a small, transparent calendar profile."""
    return np.asarray(index.dayofweek * 24 + index.hour, dtype=int)


def seasonal_profile(index, values, shrinkage):
    """Pull sparse hour groups towards the fitting sample's overall mean."""
    keys = seasonal_keys(index)
    counts = np.bincount(keys, minlength=168)
    sums = np.bincount(keys, weights=values, minlength=168)
    mean = float(np.mean(values))
    return (sums + shrinkage * mean) / (counts + shrinkage)


def model_inputs(frame, fitted):
    """Build a few completed-window predictors in comparable log units."""
    horizon = fitted["horizon"]
    profile = fitted["profile"][seasonal_keys(frame.index)]
    columns = [profile]
    if fitted["target"] == "turnover_usdt":
        for span in [5, 30, 120]:
            columns.append(np.log1p(frame["turnover_" + str(span)].to_numpy() * horizon))
        if fitted["model"] == "seasonal_activity":
            columns.append(np.log1p(frame["trades_5"].to_numpy() * horizon))
            columns.append(np.log1p(frame["variance_5"].to_numpy() * horizon * 1e8))
    else:
        for span in [5, 30, 120]:
            columns.append(np.log1p(frame["variance_" + str(span)].to_numpy() * horizon * 1e8))
        if fitted["model"] == "har_activity":
            columns.append(np.log1p(frame["turnover_5"].to_numpy() * horizon))
            columns.append(np.log1p(frame["turnover_30"].to_numpy() * horizon))
            columns.append(np.log1p(frame["trades_5"].to_numpy() * horizon))
    return np.column_stack(columns)


def fit_log_model(frame, target, model, horizon, shrinkage=30):
    """Fit simple baselines or a small least-squares model on historical rows."""
    values = np.log1p(frame[target].to_numpy(dtype=float))
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Fitting targets must be finite and non-empty.")
    if (frame[target] < 0).any():
        raise ValueError("Capacity and risk targets must be non-negative.")
    fitted = {"target": target, "model": model, "horizon": horizon,
              "mean": float(values.mean()), "fit_rows": len(frame),
              "profile": seasonal_profile(frame.index, values, shrinkage)}
    if model in ["seasonal_recent", "seasonal_activity", "har", "har_activity"]:
        x = model_inputs(frame, fitted)
        if not np.isfinite(x).all():
            raise ValueError("Fitting features must be finite.")
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        z = (x - center) / scale
        design = np.column_stack([np.ones(len(z)), z])
        fitted["coefficients"] = np.linalg.lstsq(design, values, rcond=None)[0]
        fitted["center"] = center
        fitted["scale"] = scale
    return fitted


def predict_log(frame, fitted):
    """Apply fitting-period parameters without reading future outcomes."""
    model = fitted["model"]
    if model == "unconditional":
        result = np.full(len(frame), fitted["mean"])
    elif model == "seasonal":
        result = fitted["profile"][seasonal_keys(frame.index)]
    elif model in ["persistence", "turnover_ewma"]:
        field = "turnover_" + str(fitted["horizon"]) if model == "persistence" else "turnover_ewma"
        result = np.log1p(frame[field].to_numpy(dtype=float) * fitted["horizon"])
    elif model in ["recent", "ewma"]:
        field = "variance_30" if model == "recent" else "variance_ewma"
        value = frame[field].to_numpy(dtype=float) * fitted["horizon"] * 1e8
        if fitted["target"] != "variance_bps2":
            value = np.sqrt(np.maximum(value, 0))
        result = np.log1p(value)
    else:
        x = model_inputs(frame, fitted)
        z = (x - fitted["center"]) / fitted["scale"]
        result = fitted["coefficients"][0] + z @ fitted["coefficients"][1:]
    # Keep numerical overflow separate from the forecast's empirical calibration.
    return np.clip(result, -30, 60)


def calibrate_distribution(cal, target, fitted):
    """Use the separate past calibration window for forecast uncertainty."""
    residuals = np.log1p(cal[target].to_numpy(dtype=float)) - predict_log(cal, fitted)
    residuals = np.sort(residuals[np.isfinite(residuals)])
    if len(residuals) == 0:
        raise ValueError("No valid calibration residuals.")
    tail_sums = np.r_[np.cumsum(np.exp(residuals[::-1]))[::-1], 0.0]
    return {"residuals": residuals, "tail_exp_sums": tail_sums,
            "q50": float(np.quantile(residuals, .5)),
            "q90": float(np.quantile(residuals, .9)), "q95": float(np.quantile(residuals, .95)),
            "smearing": float(np.exp(np.clip(residuals, -60, 60)).mean())}


def distribution_forecast(pred_log, distribution):
    """Return non-negative point forecasts and calibrated historical quantiles."""
    pred_log = np.asarray(pred_log, dtype=float)
    residuals = distribution["residuals"]
    tail_sums = distribution.get("tail_exp_sums")
    if tail_sums is None:
        tail_sums = np.r_[np.cumsum(np.exp(residuals[::-1]))[::-1], 0.0]
    first_positive = np.searchsorted(residuals, -pred_log, side="right")
    count = len(residuals) - first_positive
    mean = (np.exp(pred_log) * tail_sums[first_positive] - count) / len(residuals)
    result = {"mean": np.maximum(mean, 0)}
    for key in ["q50", "q90", "q95"]:
        result[key] = np.maximum(np.expm1(np.clip(pred_log + distribution[key], -60, 60)), 0)
    return result


def survival_probability(pred_log, residuals, threshold):
    """Estimate P(target >= threshold), including ties and the mass at zero."""
    pred_log = np.asarray(pred_log, dtype=float)
    threshold = np.broadcast_to(np.asarray(threshold, dtype=float), pred_log.shape)
    cut = np.log1p(np.maximum(threshold, 0)) - pred_log
    sorted_residuals = np.sort(np.asarray(residuals, dtype=float))
    result = 1 - np.searchsorted(sorted_residuals, cut, side="left") / len(sorted_residuals)
    result = np.where(threshold <= 0, 1.0, result)
    return np.where(np.isfinite(pred_log) & np.isfinite(threshold), result, np.nan)


def state_thresholds(cal_capacity, cal_risk):
    """Estimate state cutoffs from past calibration forecasts only."""
    capacity = np.asarray(cal_capacity, dtype=float)
    risk = np.asarray(cal_risk, dtype=float)
    valid = np.isfinite(capacity) & np.isfinite(risk)
    if not valid.any():
        raise ValueError("State cutoffs need finite historical forecasts.")
    return float(np.median(capacity[valid])), float(np.median(risk[valid]))


def assign_states(capacity, risk, capacity_threshold, risk_threshold):
    """Use two historical cutoffs without optimising an execution score."""
    capacity = np.asarray(capacity, dtype=float)
    risk = np.asarray(risk, dtype=float)
    high_capacity = capacity >= capacity_threshold
    high_risk = risk >= risk_threshold
    result = np.full(len(capacity), STATE_NAMES[2], dtype=object)
    result[high_capacity & ~high_risk] = STATE_NAMES[0]
    result[high_capacity & high_risk] = STATE_NAMES[1]
    result[~high_capacity & high_risk] = STATE_NAMES[3]
    result[~np.isfinite(capacity) | ~np.isfinite(risk)] = None
    return result


def pinball_loss(actual, predicted, quantile):
    """Score a quantile forecast in the same units as its target."""
    error = np.asarray(actual) - np.asarray(predicted)
    return np.maximum(quantile * error, (quantile - 1) * error)


def qlike_loss(actual, predicted):
    """Score variance with log(forecast) + actual / forecast; zero actuals are valid."""
    predicted = np.maximum(np.asarray(predicted, dtype=float), 1e-8)
    return np.log(predicted) + np.asarray(actual, dtype=float) / predicted


def forecast_score(actual, predicted, tail_probability, tail_threshold):
    """Keep prediction accuracy, quantile coverage and tail calibration together."""
    actual = np.asarray(actual, dtype=float)
    mean = predicted["mean"]
    error = actual - mean
    log_error = np.log1p(actual) - np.log1p(mean)
    event = actual >= tail_threshold
    return {"samples": len(actual), "mae": float(np.abs(error).mean()),
            "mse": float((error ** 2).mean()),
            "log_mae": float(np.abs(log_error).mean()),
            "log_mse": float((log_error ** 2).mean()),
            "pinball50": float(pinball_loss(actual, predicted["q50"], .5).mean()),
            "pinball95": float(pinball_loss(actual, predicted["q95"], .95).mean()),
            "log_pinball95": float(pinball_loss(np.log1p(actual), np.log1p(predicted["q95"]), .95).mean()),
            "q50_coverage": float((actual <= predicted["q50"]).mean()),
            "q90_coverage": float((actual <= predicted["q90"]).mean()),
            "q95_coverage": float((actual <= predicted["q95"]).mean()),
            "tail_brier": float(((tail_probability - event) ** 2).mean()),
            "tail_predicted": float(tail_probability.mean()),
            "tail_observed": float(event.mean())}


def add_calibration(rows, frame, actual, predicted, bins, metadata):
    """Sum observations inside bins whose edges were set before evaluation."""
    work = pd.DataFrame({"bin": bins, "actual": actual, "predicted": predicted}, index=frame.index)
    for label, group in work.groupby("bin"):
        row = dict(metadata)
        row.update({"bin": int(label), "samples": len(group),
                    "actual": float(group["actual"].mean()),
                    "predicted": float(group["predicted"].mean())})
        rows.append(row)


def add_loss_days(parts, frame, test_id, baseline, candidate):
    """Keep paired daily loss differences for dependence-aware comparisons."""
    work = pd.DataFrame({"date": frame.index.normalize(), "samples": 1,
                         "baseline_loss_sum": np.asarray(baseline), "candidate_loss_sum": np.asarray(candidate),
                         "loss_difference_sum": np.asarray(baseline) - np.asarray(candidate)})
    daily = work.groupby("date", as_index=False).sum()
    daily["test_id"] = test_id
    parts.append(daily)


def capacity_group_scores(frame, predictions, probabilities, high_capacity, metadata, notional, participation):
    """Compare the same forecast rows by clock time, day type and predicted activity."""
    actual = frame["turnover_usdt"].to_numpy()
    completed = participation * actual >= notional
    base_mae = np.abs(actual - predictions["seasonal"])
    base_log_mae = np.abs(np.log1p(actual) - np.log1p(predictions["seasonal"]))
    base_brier = (probabilities["seasonal"] - completed) ** 2
    groups = pd.DataFrame(index=frame.index)
    groups["utc_hour"] = frame.index.hour
    groups["day_type"] = np.where(frame.index.dayofweek < 5, "Weekday", "Weekend")
    groups["predicted_capacity"] = np.where(high_capacity, "High", "Low")
    metrics = ["mae_usdt", "log_mae", "brier", "mae_gain_vs_seasonal_usdt",
               "log_mae_gain_vs_seasonal", "brier_gain_vs_seasonal",
               "predicted_probability", "completion_rate"]
    rows = []
    for model, prediction in predictions.items():
        work = groups.copy()
        work["mae_usdt"] = np.abs(actual - prediction)
        work["log_mae"] = np.abs(np.log1p(actual) - np.log1p(prediction))
        work["brier"] = (probabilities[model] - completed) ** 2
        work["mae_gain_vs_seasonal_usdt"] = base_mae - work["mae_usdt"]
        work["log_mae_gain_vs_seasonal"] = base_log_mae - work["log_mae"]
        work["brier_gain_vs_seasonal"] = base_brier - work["brier"]
        work["predicted_probability"] = probabilities[model]
        work["completion_rate"] = completed
        for grouping in groups.columns:
            for label, group in work.groupby(grouping):
                row = dict(metadata)
                row.update({"model": model, "grouping": grouping, "group": str(label),
                            "samples": len(group), "order_notional_usdt": notional,
                            "participation_rate": participation})
                for metric in metrics:
                    row[metric] = float(group[metric].mean())
                rows.append(row)
    return rows


def add_risk_calibration_days(parts, frame, actual, predicted, probability, threshold, node, metadata, settings):
    """Keep daily calibration counts, including ties at zero-valued risk quantiles."""
    work = pd.DataFrame(index=frame.index)
    work["date"] = frame.index.normalize()
    work["samples"] = 1
    work["actual_sum"] = actual
    work["prediction_sum"] = predicted["mean"]
    work["tail_actual_sum"] = np.asarray(actual) >= threshold
    work["tail_probability_sum"] = probability
    work["tail_error_sum"] = work["tail_actual_sum"] - probability
    work["tail_brier_sum"] = (probability - work["tail_actual_sum"]) ** 2
    for name in ["q50", "q90", "q95"]:
        work[name + "_strict_sum"] = np.asarray(actual) < predicted[name]
        work[name + "_covered_sum"] = np.asarray(actual) <= predicted[name]
        work[name + "_prediction_sum"] = predicted[name]
    groups = {"All": np.full(len(frame), "All", dtype=object)}
    if metadata["horizon_minutes"] == settings.get("primary_horizon_minutes", 15):
        groups["day_type"] = np.where(frame.index.dayofweek < 5, "Weekday", "Weekend")
        bins = np.searchsorted(node["tercile_edges"], predicted["mean"], side="right")
        groups["predicted_risk"] = np.asarray(["Low", "Middle", "High"])[bins]
        groups["tail_probability"] = np.minimum((np.asarray(probability) * 10).astype(int), 9).astype(str)
    for grouping, labels in groups.items():
        work["group"] = labels
        daily = work.groupby(["date", "group"], as_index=False).sum(numeric_only=True)
        daily["grouping"] = grouping
        for key in ["horizon_minutes", "target", "model"]:
            daily[key] = metadata[key]
        parts.append(daily)


def calibration_block_intervals(daily, calendar, block, settings, cache):
    """Resample the same daily rows for all coverage and reliability quantities."""
    fields = [name for name in daily.columns if name.endswith("_sum")]
    values = daily.reindex(calendar, fill_value=0)[["samples"] + fields].to_numpy(dtype=float)
    samples = float(values[:, 0].sum())
    usable = int((values[:, 0] > 0).sum())
    estimates = values[:, 1:].sum(axis=0) / samples
    low = np.full(len(fields), np.nan)
    high = low.copy()
    status = "insufficient_blocks"
    if usable >= 4 * block:
        totals = bootstrap_weights(len(calendar), block, settings, cache) @ values
        valid = totals[:, 0] > 0
        if valid.sum() >= .95 * settings["bootstrap_draws"]:
            draws = totals[valid, 1:] / totals[valid, 0, None]
            low, high = 2 * estimates - np.quantile(draws, [.975, .025], axis=0)
            status = "ok"
    intervals = {}
    for i, name in enumerate(fields):
        intervals[name] = [float(estimates[i]), float(low[i]), float(high[i])]
    return intervals, {"samples": int(samples), "usable_days": usable, "calendar_days": len(calendar),
                       "block_days": block, "status": status, "interval_scope": "pointwise descriptive 95%"}


def risk_calibration_tables(daily, settings):
    """Report coverage and tail calibration without treating a wide interval as proof."""
    quantile_rows = []
    reliability_rows = []
    cache = {}
    years = daily["date"].dt.year.astype(str)
    for stage in ["All"] + sorted(years.unique().tolist()):
        selected = daily if stage == "All" else daily[years == stage]
        calendar = pd.date_range(selected["date"].min(), selected["date"].max(), freq="D")
        keys = ["horizon_minutes", "target", "model", "grouping", "group"]
        for labels, group in selected.groupby(keys):
            metadata = dict(zip(keys, labels))
            values = group.groupby("date").sum(numeric_only=True)
            for block in settings.get("block_days", [7, 28]):
                intervals, support = calibration_block_intervals(values, calendar, block, settings, cache)
                common = dict(metadata)
                common.update(support)
                common["stage"] = stage
                common["target_unit"] = "bp^2" if metadata["target"] == "variance_bps2" else "bp"
                reliability = dict(common)
                for field, label in [("actual_sum", "mean_actual"), ("prediction_sum", "mean_prediction"),
                                     ("tail_actual_sum", "tail_observed"), ("tail_probability_sum", "tail_predicted"),
                                     ("tail_brier_sum", "tail_brier")]:
                    estimate, low, high = intervals[field]
                    reliability[label] = estimate
                    reliability[label + "_ci95_low"] = np.maximum(0, low)
                    reliability[label + "_ci95_high"] = np.minimum(1, high) if label.startswith("tail_") else high
                reliability["actual_prediction_ratio"] = reliability["mean_actual"] / reliability["mean_prediction"] if reliability["mean_prediction"] > 0 else np.nan
                reliability["tail_probability_error"] = reliability["tail_observed"] - reliability["tail_predicted"]
                reliability["tail_probability_error_ci95_low"] = np.maximum(-1, intervals["tail_error_sum"][1])
                reliability["tail_probability_error_ci95_high"] = np.minimum(1, intervals["tail_error_sum"][2])
                reliability_rows.append(reliability)
                for name, nominal in [("q50", .5), ("q90", .9), ("q95", .95)]:
                    row = dict(common)
                    row["nominal_coverage"] = nominal
                    row["quantile"] = name
                    row["mean_quantile_forecast"] = intervals[name + "_prediction_sum"][0]
                    for field, label in [(name + "_strict_sum", "strict_coverage"), (name + "_covered_sum", "inclusive_coverage")]:
                        estimate, low, high = intervals[field]
                        row[label] = estimate
                        row[label + "_ci95_low"] = np.clip(low, 0, 1)
                        row[label + "_ci95_high"] = np.clip(high, 0, 1)
                    row["mass_at_quantile"] = row["inclusive_coverage"] - row["strict_coverage"]
                    row["inclusive_coverage_error"] = row["inclusive_coverage"] - nominal
                    quantile_rows.append(row)
    return pd.DataFrame(quantile_rows), pd.DataFrame(reliability_rows)


def period_summary(table, keys, metrics):
    """Pool monthly score rows using their sample counts as weights."""
    rows = []
    for stage in ["All"] + sorted(table["year"].unique().tolist()):
        part = table if stage == "All" else table[table["year"] == stage]
        for key, group in part.groupby(keys, dropna=False):
            if not isinstance(key, tuple):
                key = (key,)
            row = dict(zip(keys, key))
            row["stage"] = stage
            row["samples"] = int(group["samples"].sum())
            for name in metrics:
                valid = group[name].notna()
                row[name] = np.nan
                if valid.any():
                    row[name] = float(np.average(group.loc[valid, name], weights=group.loc[valid, "samples"]))
            rows.append(row)
    return pd.DataFrame(rows)


def forecast_feature_names(settings, horizon):
    """Keep each model comparison on the same complete feature rows."""
    names = ["turnover_5", "turnover_30", "turnover_120", "trades_5",
             "variance_5", "variance_30", "variance_120", "variance_ewma"]
    if "persistence" in settings["capacity_models"]:
        names.append("turnover_" + str(horizon))
    if "turnover_ewma" in settings["capacity_models"]:
        names.append("turnover_ewma")
    return list(dict.fromkeys(names))


def fit_forecast_bundle(work, fold, settings, horizon):
    """Freeze models and calibration using a feature/target frame from historical data."""
    names = forecast_feature_names(settings, horizon) + ["turnover_usdt"] + RISK_TARGETS
    complete = work.dropna(subset=names)
    fit = purged_rows(complete, fold["fit_start"], fold["fit_end"])
    cal = purged_rows(complete, fold["cal_start"], fold["cal_end"])
    if len(fit) < settings["min_fit_rows"] or len(cal) < settings["min_calibration_rows"]:
        raise ValueError("Not enough historical fitting or calibration rows to freeze models.")
    nodes = {}
    calibration_means = {}
    for target in ["turnover_usdt"] + RISK_TARGETS:
        models = settings["capacity_models"] if target == "turnover_usdt" else settings["risk_models"]
        for model in models:
            fitted = fit_log_model(fit, target, model, horizon, settings["seasonal_shrinkage"])
            distribution = calibrate_distribution(cal, target, fitted)
            means = distribution_forecast(predict_log(cal, fitted), distribution)["mean"]
            key = target + "|" + model
            calibration_means[key] = means
            nodes[key] = {"fitted": fitted, "distribution": distribution,
                          "decile_edges": np.quantile(means, np.linspace(0, 1, 11)[1:-1]),
                          "tercile_edges": np.quantile(means, [1 / 3, 2 / 3]),
                          "tail_threshold": float(fit[target].quantile(.95))}
    capacity = calibration_means["turnover_usdt|" + settings["capacity_state_model"]]
    risk = calibration_means["variance_bps2|" + settings["risk_state_model"]]
    sensitivity = {}
    for quantile in settings["state_threshold_quantiles"]:
        sensitivity[str(int(100 * quantile))] = [float(np.quantile(capacity, quantile)), float(np.quantile(risk, quantile))]
    audit = {"fit_samples": len(fit), "calibration_samples": len(cal),
             "fit_start": fold["fit_start"].isoformat(), "fit_end": fold["fit_end"].isoformat(),
             "calibration_start": fold["cal_start"].isoformat(), "calibration_end": fold["cal_end"].isoformat(),
             "fit_last_target_end": fit["target_end"].max().isoformat(),
             "calibration_last_target_end": cal["target_end"].max().isoformat()}
    return {"horizon_minutes": horizon, "models": nodes, "audit": audit,
            "state_cuts": list(state_thresholds(capacity, risk)), "sensitivity_cuts": sensitivity}


def forecast_comparisons(settings):
    """List planned paired comparisons before seeing any evaluation outcomes."""
    rows = []
    base = [("capacity_recent", "turnover_usdt", "seasonal_recent", "seasonal", "log_mae"),
            ("capacity_activity", "turnover_usdt", "seasonal_activity", "seasonal", "log_mae"),
            ("risk_har", "variance_bps2", "har", "seasonal", "qlike"),
            ("risk_activity", "variance_bps2", "har_activity", "har", "qlike"),
            ("risk_ewma", "variance_bps2", "ewma", "seasonal", "qlike"),
            ("completion", "turnover_usdt", "seasonal_recent", "seasonal", "brier")]
    models = settings.get("capacity_models", [])
    for candidate in ["seasonal_recent", "seasonal_activity"]:
        for baseline in ["persistence", "turnover_ewma"]:
            if baseline in models:
                for metric in ["log_mae", "brier"]:
                    prefix = "capacity_" + candidate + "_vs_" + baseline + "_" + metric
                    base.append((prefix, "turnover_usdt", candidate, baseline, metric))
                prefix = "capacity_" + candidate + "_vs_" + baseline + "_raw_log_mae"
                base.append((prefix, "turnover_usdt", candidate, baseline + "_raw", "log_mae"))
    for horizon in settings["horizons_minutes"]:
        for prefix, target, candidate, baseline, metric in base:
            rows.append({"test_id": prefix + "_h" + str(horizon), "horizon_minutes": horizon,
                         "target": target, "candidate": candidate, "baseline": baseline, "loss": metric})
    return rows


def run_forecasts(minute, features, folds, settings, output, frozen_models=None):
    """Run the planned models on monthly historical evaluation windows."""
    from desk_data import make_targets

    score_rows = []
    raw_rows = []
    completion_scores = []
    calibration_rows = []
    probability_rows = []
    conditional_rows = []
    fit_rows = []
    loss_parts = []
    state_parts = []
    risk_parts = []
    if frozen_models is not None and len(folds) != 1:
        raise ValueError("A frozen model bundle is evaluated on one fixed holdout window.")
    for horizon in settings["horizons_minutes"]:
        logging.info("Forecasting capacity and waiting risk: %s minutes", horizon)
        targets = make_targets(minute, horizon)
        work = features.join(targets, how="inner")
        feature_names = forecast_feature_names(settings, horizon)
        work = work.dropna(subset=feature_names + ["turnover_usdt"] + RISK_TARGETS)
        for fold in folds:
            test = purged_rows(work, fold["test_start"], fold["test_end"])
            if test.empty:
                continue
            if frozen_models is None:
                fit = purged_rows(work, fold["fit_start"], fold["fit_end"])
                cal = purged_rows(work, fold["cal_start"], fold["cal_end"])
                if len(fit) < settings["min_fit_rows"] or len(cal) < settings["min_calibration_rows"]:
                    continue
                bundle = fit_forecast_bundle(work, fold, settings, horizon)
            else:
                bundle = frozen_models[str(horizon)]
                if bundle["horizon_minutes"] != horizon:
                    raise ValueError("Frozen model horizon does not match the requested evaluation.")
                if pd.Timestamp(bundle["audit"]["calibration_last_target_end"]) > fold["test_start"]:
                    raise ValueError("Frozen calibration labels extend into the holdout.")
            forecasts = {}
            distributions = {}
            log_predictions = {}
            thresholds = {}
            for target in ["turnover_usdt"] + RISK_TARGETS:
                models = settings["capacity_models"] if target == "turnover_usdt" else settings["risk_models"]
                actual = test[target].to_numpy()
                for model in models:
                    node = bundle["models"][target + "|" + model]
                    fitted = node["fitted"]
                    distribution = node["distribution"]
                    tail_threshold = node["tail_threshold"]
                    thresholds[target] = tail_threshold
                    pred_log = predict_log(test, fitted)
                    predicted = distribution_forecast(pred_log, distribution)
                    key = (target, model)
                    forecasts[key] = predicted
                    distributions[key] = distribution
                    log_predictions[key] = pred_log
                    probability = survival_probability(pred_log, distribution["residuals"], tail_threshold)
                    meta = {"fold": fold["fold"], "year": str(fold["test_start"].year),
                            "horizon_minutes": horizon, "target": target, "model": model}
                    row = dict(meta)
                    row.update(forecast_score(actual, predicted, probability, tail_threshold))
                    row["qlike"] = float(qlike_loss(actual, predicted["mean"]).mean()) if target == "variance_bps2" else np.nan
                    score_rows.append(row)
                    if target in RISK_TARGETS and model in ["ewma", "har", "har_activity"]:
                        add_risk_calibration_days(risk_parts, test, actual, predicted, probability,
                                                  tail_threshold, node, meta, settings)
                    if target == "turnover_usdt":
                        raw = np.maximum(np.expm1(pred_log), 0)
                        raw_rows.append({**meta, "samples": len(test),
                                         "mae": float(np.abs(actual - raw).mean()),
                                         "mse": float(((actual - raw) ** 2).mean()),
                                         "log_mae": float(np.abs(np.log1p(actual) - np.log1p(raw)).mean()),
                                         "mean_forecast_usdt": float(raw.mean()), "mean_actual_usdt": float(actual.mean())})
                    bins = np.searchsorted(node["decile_edges"], predicted["mean"], side="right")
                    add_calibration(calibration_rows, test, actual, predicted["mean"], bins, meta)
                    tail_meta = dict(meta)
                    tail_meta["kind"] = "tail_event"
                    probability_bins = np.minimum((probability * 10).astype(int), 9)
                    add_calibration(probability_rows, test, actual >= tail_threshold, probability, probability_bins, tail_meta)
                    fit_row = dict(meta)
                    fit_row.update(bundle["audit"])
                    fit_row.update({"test_samples": len(test),
                                    "test_start": fold["test_start"], "test_end": fold["test_end"],
                                    "test_last_target_end": test["target_end"].max(),
                                    "frozen_replay": frozen_models is not None,
                                    "tail_threshold": tail_threshold,
                                    "residual_q50": distribution["q50"], "residual_q95": distribution["q95"],
                                    "coefficients": json.dumps(fitted.get("coefficients", np.array([])).tolist()),
                                    "feature_center": json.dumps(fitted.get("center", np.array([])).tolist()),
                                    "feature_scale": json.dumps(fitted.get("scale", np.array([])).tolist())})
                    fit_rows.append(fit_row)

            actual_capacity = test["turnover_usdt"].to_numpy()
            for model in settings["capacity_models"]:
                key = ("turnover_usdt", model)
                for notional in settings["order_notionals_usdt"]:
                    for participation in settings["participation_rates"]:
                        probability = survival_probability(log_predictions[key], distributions[key]["residuals"], notional / participation)
                        completed = participation * actual_capacity >= notional
                        loss = (probability - completed) ** 2
                        completion_scores.append({"fold": fold["fold"], "year": str(fold["test_start"].year),
                                                  "horizon_minutes": horizon, "model": model,
                                                  "order_notional_usdt": notional, "participation_rate": participation,
                                                  "samples": len(test), "brier": float(loss.mean()),
                                                  "predicted_probability": float(probability.mean()),
                                                  "completion_rate": float(completed.mean())})
                        if notional == settings["primary_order_notional_usdt"] and participation == settings["primary_participation_rate"]:
                            meta = {"year": str(fold["test_start"].year), "horizon_minutes": horizon,
                                    "target": "completion", "model": model, "kind": "completion"}
                            bins = np.minimum((probability * 10).astype(int), 9)
                            add_calibration(probability_rows, test, completed, probability, bins, meta)
            cap_key = ("turnover_usdt", settings["capacity_state_model"])
            risk_key = ("variance_bps2", settings["risk_state_model"])
            cap_cut, risk_cut = bundle["state_cuts"]
            capacity_predictions = {}
            capacity_probabilities = {}
            notional = settings["primary_order_notional_usdt"]
            participation = settings["primary_participation_rate"]
            for model in settings["capacity_models"]:
                key = ("turnover_usdt", model)
                capacity_predictions[model] = forecasts[key]["mean"]
                capacity_probabilities[model] = survival_probability(
                    log_predictions[key], distributions[key]["residuals"], notional / participation)
            completed = participation * actual_capacity >= notional
            for comparison in forecast_comparisons(settings):
                if comparison["horizon_minutes"] != horizon:
                    continue
                target = comparison["target"]
                candidate = comparison["candidate"]
                baseline = comparison["baseline"]
                if comparison["loss"] == "log_mae":
                    actual_log = np.log1p(actual_capacity)
                    if baseline.endswith("_raw"):
                        baseline_prediction = np.maximum(np.expm1(log_predictions[(target, baseline[:-4])]), 0)
                    else:
                        baseline_prediction = capacity_predictions[baseline]
                    base = np.abs(actual_log - np.log1p(baseline_prediction))
                    loss = np.abs(actual_log - np.log1p(capacity_predictions[candidate]))
                elif comparison["loss"] == "brier":
                    base = (capacity_probabilities[baseline] - completed) ** 2
                    loss = (capacity_probabilities[candidate] - completed) ** 2
                else:
                    actual_risk = test[target].to_numpy()
                    base = qlike_loss(actual_risk, forecasts[(target, baseline)]["mean"])
                    loss = qlike_loss(actual_risk, forecasts[(target, candidate)]["mean"])
                add_loss_days(loss_parts, test, comparison["test_id"], base, loss)
            metadata = {"fold": fold["fold"], "year": str(fold["test_start"].year),
                        "horizon_minutes": horizon, "capacity_group_model": settings["capacity_state_model"]}
            conditional_rows.extend(capacity_group_scores(
                test, capacity_predictions, capacity_probabilities, forecasts[cap_key]["mean"] >= cap_cut,
                metadata, notional, participation))
            state = test[["turnover_usdt"] + RISK_TARGETS].copy()
            state["fold"] = fold["fold"]
            state["horizon_minutes"] = horizon
            state["last_close"] = test["close"]
            state["target_end"] = test["target_end"]
            state["capacity_forecast_usdt"] = forecasts[cap_key]["mean"]
            state["variance_forecast_bps2"] = forecasts[risk_key]["mean"]
            state["buy_mae_q95_bps"] = forecasts[("buy_mae_bps", settings["risk_state_model"])]["q95"]
            state["sell_mae_q95_bps"] = forecasts[("sell_mae_bps", settings["risk_state_model"])]["q95"]
            state["primary_completion_probability"] = capacity_probabilities[settings["capacity_state_model"]]
            for target in RISK_TARGETS:
                for statistic in ["mean", "q50", "q90", "q95"]:
                    state[target + "_forecast_" + statistic] = forecasts[(target, settings["risk_state_model"])][statistic]
            for statistic in ["q50", "q90", "q95"]:
                state["capacity_" + statistic + "_usdt"] = forecasts[cap_key][statistic]
            for model in settings["capacity_models"]:
                state["capacity_" + model + "_usdt"] = capacity_predictions[model]
                state["completion_" + model + "_probability"] = capacity_probabilities[model]
            state["capacity_threshold_usdt"] = cap_cut
            state["variance_threshold_bps2"] = risk_cut
            state["state"] = assign_states(state["capacity_forecast_usdt"], state["variance_forecast_bps2"], cap_cut, risk_cut)
            for quantile in settings["state_threshold_quantiles"]:
                cap_q, risk_q = bundle["sensitivity_cuts"][str(int(100 * quantile))]
                state["state_q" + str(int(100 * quantile))] = assign_states(
                    state["capacity_forecast_usdt"], state["variance_forecast_bps2"], cap_q, risk_q)
            state["tail_event"] = state["variance_bps2"] >= thresholds["variance_bps2"]
            state["tail_probability"] = survival_probability(log_predictions[risk_key], distributions[risk_key]["residuals"], thresholds["variance_bps2"])
            state["rv_bps"] = np.sqrt(state["variance_bps2"])
            state["predicted_rv_bps"] = np.sqrt(state["variance_forecast_bps2"])
            state["primary_completed"] = settings["primary_participation_rate"] * state["turnover_usdt"] >= settings["primary_order_notional_usdt"]
            state_parts.append(state)
            logging.info("Finished %s, horizon %sm: %s evaluation decisions", fold["fold"], horizon, len(test))

    if not score_rows:
        raise ValueError("Not enough history for the fitting and calibration windows.")
    fold_scores = pd.DataFrame(score_rows)
    metrics = ["mae", "mse", "log_mae", "log_mse", "pinball50", "pinball95", "log_pinball95",
               "q50_coverage", "q90_coverage", "q95_coverage", "tail_brier", "tail_predicted", "tail_observed", "qlike"]
    scores = period_summary(fold_scores, ["horizon_minutes", "target", "model"], metrics)
    scores["rmse"] = np.sqrt(scores["mse"])
    scores["log_rmse"] = np.sqrt(scores["log_mse"])
    raw_scores = period_summary(pd.DataFrame(raw_rows), ["horizon_minutes", "target", "model"],
                                ["mae", "mse", "log_mae", "mean_forecast_usdt", "mean_actual_usdt"])
    raw_scores["rmse"] = np.sqrt(raw_scores["mse"])
    raw_scores["forecast_type"] = "uncalibrated_point"
    probabilities = period_summary(pd.DataFrame(completion_scores),
                                   ["horizon_minutes", "model", "order_notional_usdt", "participation_rate"],
                                   ["brier", "predicted_probability", "completion_rate"])
    calibration_table = period_summary(pd.DataFrame(calibration_rows),
                                       ["horizon_minutes", "target", "model", "bin"], ["actual", "predicted"])
    probability_table = period_summary(pd.DataFrame(probability_rows),
                                       ["horizon_minutes", "target", "model", "kind", "bin"], ["actual", "predicted"])
    conditional_table = period_summary(pd.DataFrame(conditional_rows),
                                       ["horizon_minutes", "model", "grouping", "group", "capacity_group_model",
                                        "order_notional_usdt", "participation_rate"],
                                       ["mae_usdt", "log_mae", "brier", "mae_gain_vs_seasonal_usdt",
                                        "log_mae_gain_vs_seasonal", "brier_gain_vs_seasonal",
                                        "predicted_probability", "completion_rate"])
    states = pd.concat(state_parts).sort_index()
    output.mkdir(parents=True, exist_ok=True)
    states.to_parquet(output / "decision_predictions.parquet")
    tables = {"forecast_scores": scores, "forecast_folds": fold_scores,
              "capacity_raw_scores": raw_scores,
              "completion_forecast_scores": probabilities, "forecast_calibration": calibration_table,
              "probability_calibration": probability_table, "forecast_fit_audit": pd.DataFrame(fit_rows),
              "capacity_conditional_scores": conditional_table,
              "forecast_daily": pd.concat(loss_parts, ignore_index=True)}
    risk_daily = pd.concat(risk_parts, ignore_index=True)
    quantiles, reliability = risk_calibration_tables(risk_daily, settings)
    tables.update({"risk_calibration_daily": risk_daily, "risk_quantile_calibration": quantiles,
                   "risk_reliability": reliability})
    return tables, states


def bootstrap_weights(length, block_days, settings, cache):
    """Reuse calendar-block counts instead of copying each minute into every draw."""
    key = (length, block_days, settings["bootstrap_draws"])
    if key not in cache:
        indices = block_indices(length, block_days, settings["bootstrap_draws"])
        counts = np.zeros((len(indices), length), dtype=np.int16)
        for row in range(len(indices)):
            counts[row] = np.bincount(indices[row], minlength=length)
        cache[key] = counts
    return cache[key]


def ratio_inference(daily, block_days, settings, cache):
    """Resample daily numerator/denominator pairs, retaining empty calendar days."""
    row = {"estimate": np.nan, "ci95_low": np.nan, "ci95_high": np.nan,
           "p_value": np.nan, "usable_days": 0, "calendar_days": 0,
           "block_size": block_days, "bootstrap_draws": 0, "status": "insufficient_blocks"}
    if daily.empty:
        return row
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    values = daily.reindex(calendar, fill_value=0)[["samples", "total"]].to_numpy(dtype=float)
    row["usable_days"] = int((values[:, 0] > 0).sum())
    row["calendar_days"] = len(values)
    if values[:, 0].sum() <= 0:
        return row
    estimate = float(values[:, 1].sum() / values[:, 0].sum())
    row["estimate"] = estimate
    if row["usable_days"] < 4 * block_days:
        return row
    totals = bootstrap_weights(len(values), block_days, settings, cache) @ values
    samples = totals[:, 1] / np.where(totals[:, 0] > 0, totals[:, 0], np.nan)
    samples = samples[np.isfinite(samples)]
    if len(samples) < .95 * settings["bootstrap_draws"]:
        row["status"] = "too_few_valid_resamples"
        return row
    low, high = 2 * estimate - np.quantile(samples, [.975, .025])
    row.update({"ci95_low": float(low), "ci95_high": float(high),
                "p_value": float((1 + (np.abs(samples - estimate) >= abs(estimate)).sum()) / (len(samples) + 1)),
                "bootstrap_draws": len(samples), "status": "ok"})
    return row


def forecast_inference(daily, settings):
    """Keep every planned comparison and show paired loss levels with uncertainty."""
    rows = []
    cache = {}
    expected = forecast_comparisons(settings)
    years = daily["date"].dt.year.astype(str)
    for stage in ["All"] + sorted(years.unique().tolist()):
        part = daily if stage == "All" else daily[years == stage]
        calendar = pd.date_range(part["date"].min(), part["date"].max(), freq="D")
        for comparison in expected:
            test_id = comparison["test_id"]
            selected = part[part["test_id"] == test_id]
            values = selected.groupby("date")[["samples", "loss_difference_sum"]].sum()
            values = values.rename(columns={"loss_difference_sum": "total"}).reindex(calendar, fill_value=0)
            for block in settings["block_days"]:
                row = ratio_inference(values, block, settings, cache)
                row.update(comparison)
                row.update({"stage": stage, "null": 0,
                            "block_setting": "primary" if block == settings["block_days"][0] else "sensitivity",
                            "family_size": len(expected), "positive_means": "lower forecast loss"})
                for side in ["baseline", "candidate"]:
                    field = side + "_loss_sum"
                    row[side + "_loss"] = np.nan
                    row[side + "_ci95_low"] = np.nan
                    row[side + "_ci95_high"] = np.nan
                    if field in selected.columns and len(selected):
                        levels = selected.groupby("date")[["samples", field]].sum()
                        levels = levels.rename(columns={field: "total"}).reindex(calendar, fill_value=0)
                        interval = ratio_inference(levels, block, settings, cache)
                        row[side + "_loss"] = interval["estimate"]
                        row[side + "_ci95_low"] = interval["ci95_low"]
                        row[side + "_ci95_high"] = interval["ci95_high"]
                units = {"log_mae": "absolute log1p USDT error", "brier": "squared probability error",
                         "qlike": "log variance forecast + actual variance / forecast; variance in bp^2"}
                row["loss_unit"] = units[comparison["loss"]]
                row["relative_loss_improvement_pct"] = np.nan
                if comparison["loss"] != "qlike" and row["baseline_loss"] > 0:
                    row["relative_loss_improvement_pct"] = 100 * row["estimate"] / row["baseline_loss"]
                rows.append(row)
    table = holm_adjust(pd.DataFrame(rows))
    table["improves_at_both_block_lengths"] = table["supported_at_both_block_lengths"] & (table["estimate"] > 0)
    return table


def censored_quantile(times, quantile):
    """Leave a completion quantile undefined if the deadline is reached first."""
    values = np.sort(np.asarray(times, dtype=float))
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan
    position = max(0, int(np.ceil(quantile * len(values))) - 1)
    return float(values[position]) if np.isfinite(values[position]) else np.nan


def daily_metric(index, values):
    """Keep sample weights when aggregating conditional outcomes by day."""
    frame = pd.DataFrame({"date": index.normalize(), "samples": 1, "total": np.asarray(values, dtype=float)})
    return frame.groupby("date")[["samples", "total"]].sum()


def outcome_tables(minute, states, settings):
    """Summarise capacity, right-censoring and the four predicted market states."""
    from desk_data import completion_times

    completion_rows = []
    state_rows = []
    hourly_rows = []
    sensitivity_rows = []
    cache = {}
    for horizon in settings["horizons_minutes"]:
        part = states[states["horizon_minutes"] == horizon]
        years = part.index.year.astype(str)
        for notional in settings["order_notionals_usdt"]:
            for participation in settings["participation_rates"]:
                times = completion_times(minute, part.index, notional / participation, horizon)
                if times.isna().any():
                    raise ValueError("A forecast decision has an invalid completion window.")
                remaining = np.maximum(notional - participation * part["turnover_usdt"].to_numpy(), 0)
                for stage in ["All"] + sorted(np.unique(years).tolist()):
                    mask = np.ones(len(part), dtype=bool) if stage == "All" else years == stage
                    selected = times.to_numpy()[mask]
                    completed = np.isfinite(selected)
                    row = {"stage": stage, "horizon_minutes": horizon,
                           "order_notional_usdt": notional, "participation_rate": participation,
                           "samples": len(selected), "completed_count": int(completed.sum()),
                           "censored_count": int((~completed).sum()),
                           "completion_rate": float(completed.mean()),
                           "median_completion_minutes": censored_quantile(selected, .5),
                           "p95_completion_minutes": censored_quantile(selected, .95),
                           "remaining_usdt_mean": float(remaining[mask].mean()),
                           "completion_ci95_low": np.nan, "completion_ci95_high": np.nan}
                    if stage == "All":
                        interval = ratio_inference(daily_metric(part.index[mask], completed), 28, settings, cache)
                        row["completion_ci95_low"] = np.clip(interval["ci95_low"], 0, 1)
                        row["completion_ci95_high"] = np.clip(interval["ci95_high"], 0, 1)
                    completion_rows.append(row)
        for stage in ["All"] + sorted(np.unique(years).tolist()):
            selected = part if stage == "All" else part[years == stage]
            for state, group in selected.groupby("state"):
                row = {"stage": stage, "horizon_minutes": horizon, "state": state, "samples": len(group),
                       "turnover_usdt_mean": group["turnover_usdt"].mean(),
                       "rv_bps_mean": group["rv_bps"].mean(),
                       "buy_mae_bps_mean": group["buy_mae_bps"].mean(),
                       "buy_mae_bps_p95": group["buy_mae_bps"].quantile(.95),
                       "sell_mae_bps_p95": group["sell_mae_bps"].quantile(.95),
                       "completion_rate": group["primary_completed"].mean(),
                       "tail_event_rate": group["tail_event"].mean(),
                       "capacity_forecast_usdt_mean": group["capacity_forecast_usdt"].mean(),
                       "predicted_rv_bps_mean": group["predicted_rv_bps"].mean(),
                       "completion_ci95_low": np.nan, "completion_ci95_high": np.nan,
                       "buy_mae_ci95_low": np.nan, "buy_mae_ci95_high": np.nan}
                if stage == "All":
                    interval = ratio_inference(daily_metric(group.index, group["primary_completed"]), 28, settings, cache)
                    row["completion_ci95_low"] = np.clip(interval["ci95_low"], 0, 1)
                    row["completion_ci95_high"] = np.clip(interval["ci95_high"], 0, 1)
                    interval = ratio_inference(daily_metric(group.index, group["buy_mae_bps"]), 28, settings, cache)
                    row["buy_mae_ci95_low"] = np.maximum(0, interval["ci95_low"])
                    row["buy_mae_ci95_high"] = interval["ci95_high"]
                state_rows.append(row)
            for hour, group in selected.groupby(selected.index.hour):
                hourly_rows.append({"stage": stage, "horizon_minutes": horizon, "hour_utc": hour,
                                    "samples": len(group), "turnover_usdt_mean": group["turnover_usdt"].mean(),
                                    "buy_mae_bps_p95": group["buy_mae_bps"].quantile(.95),
                                    "rv_bps_mean": group["rv_bps"].mean()})
            for quantile in settings["state_threshold_quantiles"]:
                for state, group in selected.groupby("state_q" + str(int(100 * quantile))):
                    sensitivity_rows.append({"stage": stage, "horizon_minutes": horizon,
                                             "threshold_quantile": quantile, "state": state, "samples": len(group),
                                             "completion_rate": group["primary_completed"].mean(),
                                             "turnover_usdt_mean": group["turnover_usdt"].mean(),
                                             "rv_bps_mean": group["rv_bps"].mean(),
                                             "buy_mae_bps_p95": group["buy_mae_bps"].quantile(.95)})
    return {"completion_outcomes": pd.DataFrame(completion_rows), "state_summary": pd.DataFrame(state_rows),
            "hourly_frontier": pd.DataFrame(hourly_rows), "state_sensitivity": pd.DataFrame(sensitivity_rows)}


def decision_case_table(states, settings, holdout=False):
    """Apply fixed review limits at preselected times, then show later outcomes."""
    field = "holdout_case_times" if holdout else "decision_case_times"
    times = pd.to_datetime(settings.get(field, []), utc=True)
    probability_limit = settings.get("decision_min_completion_probability", .8)
    adverse_limit = settings.get("decision_max_adverse_bps", 30)
    rows = []
    for ready in times:
        available = states.loc[states.index == ready].sort_values("horizon_minutes")
        for side in ["buy", "sell"]:
            first_acceptable = None
            for item in available.itertuples(index=False):
                probability = item.primary_completion_probability
                adverse = getattr(item, side + "_mae_q95_bps")
                capacity_ok = np.isfinite(probability) and probability >= probability_limit
                risk_ok = np.isfinite(adverse) and adverse <= adverse_limit
                if capacity_ok and risk_ok:
                    action = "Both review limits passed"
                    if first_acceptable is None:
                        first_acceptable = item.horizon_minutes
                elif capacity_ok:
                    action = "Review waiting risk"
                elif risk_ok:
                    action = "Review order size or deadline"
                else:
                    action = "Review capacity and waiting risk"
                actual_adverse = getattr(item, side + "_mae_bps")
                rows.append({"ready_at": ready, "side": side, "horizon_minutes": item.horizon_minutes,
                             "state": item.state, "last_close_usdt": item.last_close,
                             "order_notional_usdt": settings["primary_order_notional_usdt"],
                             "participation_rate": settings["primary_participation_rate"],
                             "required_market_turnover_usdt": settings["primary_order_notional_usdt"] / settings["primary_participation_rate"],
                             "predicted_turnover_usdt": item.capacity_forecast_usdt,
                             "predicted_completion_probability": probability,
                             "predicted_adverse_q95_bps": adverse,
                             "completion_probability_limit": probability_limit,
                             "adverse_limit_bps": adverse_limit,
                             "capacity_limit_passed": capacity_ok, "risk_limit_passed": risk_ok,
                             "review_action": action,
                             "first_acceptable_horizon_minutes": first_acceptable,
                             "observed_turnover_usdt": item.turnover_usdt,
                             "observed_capacity_condition_met": item.primary_completed,
                             "observed_adverse_bps": actual_adverse,
                             "observed_adverse_limit_exceeded": actual_adverse > adverse_limit,
                             "interpretation": "Illustrative fixed limits; no execution recommendation or fill claim"})
            # The choice depends only on the forecasts available at this decision time.
            for row in rows:
                if row["ready_at"] == ready and row["side"] == side:
                    row["first_acceptable_horizon_minutes"] = first_acceptable
    return pd.DataFrame(rows)


def source_cache_key(config, settings):
    """Tie derived caches to audited receipts and the code that builds their labels."""
    digest = hashlib.sha256()
    digest.update(json.dumps(config_identity(config), sort_keys=True).encode("utf-8"))
    for key in ["decision_step_minutes", "flow_horizons_seconds", "delays_seconds", "economic_horizon_seconds"]:
        digest.update(json.dumps(settings[key]).encode("ascii"))
    for name in ["desk_data.py", "analysis.py", "download.py"]:
        digest.update(Path(__file__).with_name(name).read_bytes())
    for window in day_windows(config):
        digest.update(window["key"].encode("ascii"))
        digest.update(manifest_path(config, window).read_bytes())
    return digest.hexdigest()


def prepared_data(config, settings, cache_dir, refresh=False):
    """Reuse hash-checked aggregates only after the source audit has passed."""
    from desk_data import load_desk_data

    cache_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = cache_dir / "aggregate_receipt.json"
    minute_path = cache_dir / "minutes.parquet"
    seconds_path = cache_dir / "second_targets.parquet"
    key = source_cache_key(config, settings)
    if not refresh and receipt_path.exists() and minute_path.exists() and seconds_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("source_cache_key") == key:
            if sha256_file(minute_path) != receipt["minute_sha256"] or sha256_file(seconds_path) != receipt["seconds_sha256"]:
                raise ValueError("Derived-cache hash mismatch; use --refresh-cache to rebuild.")
            logging.info("Reusing checked minute and second-target aggregates")
            provenance = receipt["provenance"]
            provenance["cache_reused"] = True
            return pd.read_parquet(minute_path), pd.read_parquet(seconds_path), provenance
    minute, second_targets, provenance = load_desk_data(config, settings)
    minute.to_parquet(minute_path)
    second_targets.to_parquet(seconds_path)
    write_json(receipt_path, {"source_cache_key": key, "minute_sha256": sha256_file(minute_path),
                              "seconds_sha256": sha256_file(seconds_path), "provenance": provenance})
    return minute, second_targets, provenance


def run_identity(settings):
    """Record source hashes and versions without local usernames or machine paths."""
    root = Path(__file__).resolve().parent
    code_files = ["desk.py", "desk_data.py", "desk_flow.py", "desk_charts.py", "desk_holdout.py", "desk_momentum.py", "analysis.py", "quality.py", "download.py", "run.py"]
    hashes = {name: sha256_file(root / name) for name in code_files}
    versions = {}
    for name in ["numpy", "pandas", "pyarrow", "matplotlib", "requests"]:
        versions[name] = importlib.metadata.version(name)
    commit = "unavailable"
    dirty = True
    try:
        command = ["git", "-c", "safe.directory=" + root.as_posix()]
        commit = subprocess.check_output(command + ["rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(command + ["status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"recorded_at": now_utc(), "design_version": settings["design_version"], "git_commit": commit,
            "working_tree_dirty": dirty, "code_sha256": hashes, "packages": versions, "settings": settings}


def markdown_table(headers, rows):
    """Write a small result table without adding a document-generation dependency."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_research_note(tables, summary, output, settings):
    """Describe computed evidence and its trading-desk limits in a short English note."""
    horizon = settings["primary_horizon_minutes"]
    scores = tables["forecast_scores"]
    selected = scores[(scores["stage"] == "All") & (scores["horizon_minutes"] == horizon)]
    capacity = selected[selected["target"] == "turnover_usdt"].set_index("model")
    risk = selected[selected["target"] == "variance_bps2"].set_index("model")
    cap_gain = 100 * (1 - capacity.loc["seasonal_recent", "log_mae"] / capacity.loc["seasonal", "log_mae"])
    risk_gain = risk.loc["har", "qlike"] - risk.loc["har_activity", "qlike"]
    inference = tables["forecast_inference"]
    primary = inference[(inference["stage"] == "All") & (inference["block_setting"] == "primary")].set_index("test_id")
    cap_supported = bool(primary.loc["capacity_recent_h" + str(horizon), "improves_at_both_block_lengths"])
    risk_supported = bool(primary.loc["risk_activity_h" + str(horizon), "improves_at_both_block_lengths"])
    states = tables["state_summary"]
    states = states[(states["stage"] == "All") & (states["horizon_minutes"] == horizon)]
    state_rows = []
    for row in states.itertuples(index=False):
        state_rows.append([row.state, f"{row.samples:,}", f"{row.turnover_usdt_mean / 1e6:.2f}",
                           f"{100 * row.completion_rate:.1f}%", f"{row.buy_mae_bps_p95:.2f}", f"{row.sell_mae_bps_p95:.2f}"])
    flow = tables["flow_metrics"]
    flow = flow[(flow["stage"] == "All") & (flow["horizon_seconds"] == 60)]
    pooled_flow = flow[flow["state"] == "All"]
    flow_rows = [[r.factor, f"{r.pairs:,}", f"{r.pearson_ic:.5f}", f"{r.spearman_ic:.5f}",
                  f"{r.top_minus_bottom_bps:.4f}"] for r in pooled_flow.itertuples(index=False)]
    flow_inference_table = tables["flow_inference"]
    flow_primary = flow_inference_table[(flow_inference_table["stage"] == "All") &
                                       (flow_inference_table["block_setting"] == str(settings["block_days"][0]) + "_days")]
    supported = flow_primary[flow_primary["supported_at_both_block_lengths"]]
    positive_support = int((supported["estimate"] > 0).sum())
    negative_support = int((supported["estimate"] < 0).sum())
    conditional = flow[flow["state"] != "All"].merge(
        flow_primary[["factor", "horizon_seconds", "state", "estimate", "status", "supported_at_both_block_lengths"]],
        on=["factor", "horizon_seconds", "state"], how="left")
    conditional_rows = []
    for row in conditional.itertuples(index=False):
        flag = "Not supported"
        if pd.isna(row.status) or row.status != "ok":
            flag = "Unavailable"
        elif pd.notna(row.supported_at_both_block_lengths) and row.supported_at_both_block_lengths:
            flag = "Positive" if row.estimate > 0 else "Negative"
        conditional_rows.append([row.factor, row.state, f"{row.pairs:,}", f"{row.pearson_ic:.5f}",
                                 f"{row.top_minus_bottom_bps:.4f}", flag])
    economics = tables["flow_economic_sensitivity"]
    economics = economics[(economics["stage"] == "All") & economics["delay_seconds"].isin([1, 15, 60]) &
                          economics["roundtrip_cost_bps"].isin([0, 2, 5])]
    economics = economics.sort_values(["delay_seconds", "roundtrip_cost_bps"])
    base_trade = economics[(economics["delay_seconds"] == 1) & (economics["roundtrip_cost_bps"] == 0)].iloc[0]
    economic_rows = []
    for row in economics.itertuples(index=False):
        economic_rows.append([row.delay_seconds, f"{row.roundtrip_cost_bps:g}", f"{row.trades:,}",
                              f"{row.mean_gross_bps:.4f}", f"{row.mean_net_bps:.4f}"])
    lines = ["# When Is BTC Most Tradeable?", "",
             "Historical trading capacity, short-horizon waiting risk and conditional trade-flow signals.", "",
             "## 1. Executive findings", "",
             f"The source sample contains {summary['quality']['observed_rows']:,} observed one-second candles. "
             f"Historical walk-forward evaluation covers {summary['evaluation_start']} to {summary['evaluation_end_exclusive']} (end exclusive). "
             "Decisions are sampled every five minutes; the default reporting horizon is 15 minutes.", "",
             f"- Capacity: adding recent activity to the seasonal baseline changes log-volume MAE by {cap_gain:.2f}% "
             f"(positive means improvement). Positive improvement supported under both adjusted block tests: {cap_supported}.",
             f"- Waiting risk: adding activity to HAR-style variance features reduces mean QLIKE loss by {risk_gain:.5f} "
             f"(positive means improvement). Positive improvement supported under both adjusted block tests: {risk_supported}.",
             f"- Flow: {len(supported)} of the 75 pooled, pre-specified factor/horizon/state correlation checks "
             f"pass Holm adjustment under both block lengths: {positive_support} positive and {negative_support} negative. "
             "Negative support opposes the pre-specified positive factor direction. Correlation support alone does not establish an executable trading edge.",
             f"- Fixed long/cash rule: {base_trade.mean_gross_bps:.4f} bp per trade before costs across "
             f"{int(base_trade.trades):,} trades, using a one-second entry delay and a 60-second holding period. "
             "These returns use historical price proxies.", "",
             "These are retrospective results on a previously inspected sample. No fresh holdout was read or evaluated.", "",
             "## 2. The trading decision", "",
             "The study asks how much market turnover may occur before an order deadline, what adverse price movement "
             "may occur while waiting, and whether completed trade flow adds conditional directional information. "
             "It supports a review of order size, deadline and urgency; it does not estimate order-book depth or choose an optimal execution policy.", "",
             "Each evaluation month uses 180 earlier fitting days followed by 28 separate calibration days. "
             "Fitting, calibration and evaluation labels are purged at their boundaries. Models stay fixed within the evaluation month. "
             "Calendar profiles use weekday and UTC hour. High/low state cutoffs use only past calibration forecasts.", "",
             "## 3. Historical trading capacity", "",
             "Order notionals are 100k, 500k, 1m, 5m and 10m USDT; participation caps are 1%, 3%, 5% and 10%. "
             "Completion means the cap multiplied by observed future quote turnover reaches the order notional. "
             "Uncompleted observations remain right-censored, and remaining notional is retained. "
             "A completion-time quantile is blank if it is not reached before the deadline. Completion times are rounded up to whole minutes.", "",
             "This is a market-turnover capacity proxy. It assumes a hypothetical share of observed trading activity and does not guarantee fills.", "",
             "The conditional score table compares the same capacity models by UTC hour, weekday/weekend and historically predicted high/low capacity. "
             "It reports sample counts and paired errors against the seasonal baseline; these grouped comparisons remain descriptive.", "",
             "![Observed completion probabilities](figures/01_completion_heatmap.png)", "",
             "![Capacity and probability calibration](figures/02_capacity_calibration.png)", "",
             "## 4. Waiting risk and market states", "",
             "Buyer adverse excursion is the largest future price rise from the completed decision-minute close; "
             "seller adverse excursion is the largest future price fall. Future highs/lows measure the price path. "
             "Future realised variance sums valid squared one-second log returns. Volatility is its square root, in basis points, without annualisation.", "",
             "The following 15-minute state outcomes use a 1m USDT order and a 5% participation cap. "
             "The labels are determined from forecasts, while the reported outcomes are realised later.", "",
             markdown_table(["Predicted state", "Decisions", "Mean turnover (USDT m)", "Completion", "Buyer MAE p95 (bp)", "Seller MAE p95 (bp)"], state_rows), "",
             "High turnover can coincide with high waiting risk. A low-risk state can allow flexibility, while high risk "
             "calls for reviewing urgency and exposure alongside executable liquidity. The data does not determine a universal faster/slower rule.", "",
             "![Historical capacity and adverse price movement](figures/03_capacity_risk_frontier.png)", "",
             "![Four predicted market states](figures/04_market_states.png)", "",
             "![Risk calibration](figures/05_risk_calibration.png)", "",
             "## 5. Conditional trade flow", "",
             "Exactly three factors are specified: persistent trade flow, price-flow divergence and five-minute momentum. "
             "Divergence is the fitted contemporaneous response minus the observed return; its coefficients and all factor quintile cutoffs use historical data. "
             "The same factor definitions are evaluated over 5, 15, 30, 60 and 300 seconds, unconditionally and within the four states.", "",
             markdown_table(["Factor", "Pairs at 60 s", "Pearson IC", "Spearman IC", "Top-bottom spread (bp)"], flow_rows), "",
             "The following 60-second results condition on the predicted 15-minute state. The support column gives the sign "
             "only when both Holm-adjusted block tests support it; otherwise the estimate remains descriptive. "
             "These checks do not establish that effects differ between states.", "",
             markdown_table(["Factor", "Predicted state", "Pairs", "Pearson IC", "Top-bottom spread (bp)", "Support at both blocks"], conditional_rows), "",
             "Top-minus-bottom spreads are statistical diagnostics, not shortable spot strategies. "
             "A single pre-specified persistent-flow long/cash rule is assessed over a 60-second holding period. "
             "Entry/exit prices are delayed second-open proxies; delays are 1, 5, 15, 30 and 60 seconds, with assumed round-trip costs of 0, 1, 2, 5 and 10 bp. "
             "The same eligible trades are used across scenarios. Costs are charged once per completed round trip. "
             "No shorting, fill probability or realised execution-cost claims are made.", "",
             markdown_table(["Entry delay (s)", "Round-trip cost (bp)", "Trades", "Mean gross (bp/trade)", "Mean net (bp/trade)"], economic_rows), "",
             "These pooled numbers describe the fixed persistent-flow long/cash rule using price proxies. "
             "They are per-trade basis points, not portfolio returns. The separate matched-control experiment and reversal comparison "
             "are reported in VALIDATION_NOTE.md.", "",
             "![Conditional factor decay](figures/06_flow_decay.png)", "",
             "## 6. Robustness, scope and desk use", "",
             "Calendar-day block bootstrap uses 1,999 draws, seed 42, and 7-day/28-day sensitivity. "
             "Holm families contain 72 paired forecast-loss checks and, separately, 75 Pearson flow-correlation checks "
             "within each evaluation stage and block setting. Pooled and yearly stages are reported separately; cross-stage searching is not an additional confirmation test. "
             "Both adjusted block tests must agree in direction. Undefined checks retain their family positions. "
             "Rank IC and quantile spreads remain descriptive. The separate 15-test interaction family tests equality of state slopes. "
             "State-threshold sensitivity uses historical 40th, 50th and 60th percentiles without choosing the best variant.", "",
             "The known 24 March 2023 source gap stays missing. Returns, rolling features and labels never bridge missing seconds. "
             "Zero-volume observations remain valid records; imbalance is undefined when turnover is zero. "
             "The five-minute sampling grid limits claims about signals between decision times. "
             "Forecast residual distributions assume recent calibration errors remain informative and can fail under abrupt regime changes.", "",
             "Production use would need live data-health checks, current bid/ask prices, depth, venue fees, execution records and the desk's risk limits. "
             "No funding, open-interest, cross-venue, L2, deep-learning or dashboard module is included. "
             "The original 2026 findings remain retrospective; this extension does not turn previously inspected observations into an untouched test set.", "",
             "## Reproduction and evidence", "",
             "Run `python desk.py --config configs/full.json --research-config configs/desk.json` from the repository root. "
             "The summary records source provenance, code hashes, package versions, configuration and execution status. "
             "The tables contain yearly results, calibration, censoring, parameter sensitivity, adjusted inference and the modelled trade ledger.", ""]
    (output / "RESEARCH_NOTE.md").write_text("\n".join(lines), encoding="utf-8")


def interval_text(value, low, high, scale=1, digits=4):
    """Keep unavailable uncertainty visible in short result tables."""
    if not np.isfinite(value):
        return "Unavailable"
    text = f"{value * scale:.{digits}f}"
    if np.isfinite(low) and np.isfinite(high):
        text += f" [{low * scale:.{digits}f}, {high * scale:.{digits}f}]"
    else:
        text += " [interval unavailable]"
    return text


def write_validation_note(tables, summary, output, settings):
    """Report the added controls without selecting only favourable comparisons."""
    horizon = settings["primary_horizon_minutes"]
    scores = tables["forecast_scores"]
    capacity = scores[(scores.stage == "All") & (scores.horizon_minutes == horizon) & (scores.target == "turnover_usdt")].set_index("model")
    raw = tables["capacity_raw_scores"]
    raw = raw[(raw.stage == "All") & (raw.horizon_minutes == horizon)].set_index("model")
    capacity_rows = []
    for model in settings["capacity_models"]:
        capacity_rows.append([model, f"{raw.loc[model, 'log_mae']:.5f}", f"{capacity.loc[model, 'log_mae']:.5f}",
                              f"{capacity.loc[model, 'mae'] / 1e6:.3f}"])
    inference = tables["forecast_inference"]
    selected = inference[(inference.stage == "All") & (inference.horizon_minutes == horizon) & (inference.block_setting == "sensitivity")]
    strong = selected[(selected.candidate == "seasonal_recent") & (selected.loss == "log_mae") &
                      selected.baseline.isin(["persistence", "turnover_ewma", "persistence_raw", "turnover_ewma_raw"])]
    strong_rows = [[r.baseline, interval_text(r.estimate, r.ci95_low, r.ci95_high),
                    str(r.improves_at_both_block_lengths)] for r in strong.itertuples()]
    risk = selected[selected.test_id == "risk_activity_h" + str(horizon)].iloc[0]
    qlike_rows = [["HAR-style", interval_text(risk.baseline_loss, risk.baseline_ci95_low, risk.baseline_ci95_high)],
                  ["HAR-style + activity", interval_text(risk.candidate_loss, risk.candidate_ci95_low, risk.candidate_ci95_high)],
                  ["Paired improvement", interval_text(risk.estimate, risk.ci95_low, risk.ci95_high)]]
    coverage = tables["risk_quantile_calibration"]
    coverage = coverage[(coverage.stage == "All") & (coverage.horizon_minutes == horizon) &
                        (coverage.model == settings["risk_state_model"]) & (coverage.grouping == "All") & (coverage.block_days == 28)]
    coverage_rows = [[r.target, f"{r.nominal_coverage:.0%}",
                      interval_text(r.inclusive_coverage, r.inclusive_coverage_ci95_low, r.inclusive_coverage_ci95_high, 100, 2),
                      f"{100 * r.strict_coverage:.2f}"] for r in coverage.itertuples()]
    matched = tables["flow_matched_scores"]
    matched = matched[(matched.stage == "All") & (matched.roundtrip_cost_bps == 2)]
    matched_rows = [[r.delay_seconds, r.matched_pairs, r.unmatched_signals, f"{r.mean_signal_net_bps:.4f}",
                    f"{r.mean_control_net_bps:.4f}", f"{r.incremental_bps:.4f}"] for r in matched.itertuples()]
    control = tables["flow_control_scores"]
    control = control[control.stage == "All"]
    control_rows = []
    for seconds in settings["flow_horizons_seconds"]:
        part = control[control.horizon_seconds == seconds].set_index("model")
        simple = part.loc["reversal", "mse_bps2"]
        full = part.loc["reversal_flow", "mse_bps2"]
        control_rows.append([seconds, f"{simple:.6f}", f"{full:.6f}", f"{100 * (1 - full / simple):.4f}%"])
    interactions = tables["flow_interaction_inference"]
    interactions = interactions[(interactions.stage == "All") & (interactions.block_setting == "7_days")]
    supported = interactions[interactions.supported_at_both_block_lengths]
    momentum_rows = []
    momentum_tests = []
    if "momentum_metrics" in tables:
        momentum = tables["momentum_metrics"]
        momentum = momentum[(momentum.stage == "All") & (momentum.roundtrip_cost_bps == settings["momentum_primary_cost_bps"])]
        for row in momentum.sort_values(["lookback_days", "strategy"]).itertuples():
            momentum_rows.append([row.lookback_days, row.strategy, row.daily_intervals,
                                  f"{row.total_return_pct:.2f}", f"{row.max_drawdown_pct:.2f}",
                                  f"{100 * row.average_exposure:.1f}", f"{row.turnover_multiple:.2f}"])
        tests = tables["momentum_inference"]
        tests = tests[(tests.stage == "All") & (tests.block_setting == "28_days")]
        for row in tests.itertuples():
            momentum_tests.append([row.test_id, interval_text(row.estimate, row.ci95_low, row.ci95_high),
                                   str(row.positive_effect_at_both_block_lengths)])
    lines = ["# Stronger benchmarks and validation", "",
             str(summary.get("validation_scope", "Historical evaluation")), "",
             "## Capacity benchmarks", "",
             f"The following scores use the same {horizon}-minute outcomes. Lower errors are better. "
             "Raw persistence projects the previous equal-length window; raw EWMA projects a 30-minute-half-life activity rate. "
             "Calibration uses only earlier residuals. Both versions are retained so calibration cannot hide a stronger raw baseline.", "",
             markdown_table(["Model", "Raw log-MAE", "Calibrated log-MAE", "Calibrated MAE (USDT m)"], capacity_rows), "",
             "The fixed seasonal-plus-recent candidate is compared with each stronger baseline below. Positive differences favour the candidate. "
             "Intervals use 28-day blocks; support requires both block settings after adjustment across 72 forecast comparisons.", "",
             markdown_table(["Baseline", "Paired log-MAE improvement [95% interval]", "Positive support at both blocks"], strong_rows), "",
             "![Capacity baselines](figures/07_strong_capacity_baselines.png)", "",
             "## Risk loss and calibration", "",
             markdown_table(["Comparison", "Mean QLIKE [95% interval]"], qlike_rows), "",
             "QLIKE uses variance in squared basis points. Its absolute level depends on that scale; a paired reduction measures variance-forecast accuracy. "
             "It cannot be converted directly into trading profits or execution-cost savings. The corresponding adverse-price quantiles are reported in basis points.", "",
             markdown_table(["Risk target", "Nominal quantile", "Inclusive coverage % [95% interval]", "Strict coverage %"], coverage_rows), "",
             "Coverage uses both P(Y <= q) and P(Y < q), because zero-valued adverse excursions can create ties. "
             "These are pointwise descriptive intervals. A wide interval containing nominal coverage does not establish calibration. "
             "The tables also retain earlier-predicted risk groups, weekday/weekend comparisons, tail-probability reliability and their sample counts.", "",
             "![Risk quantile calibration](figures/08_risk_quantile_coverage.png)", "",
             "## Matched alpha and reversal controls", "",
             "Each matched flow signal is paired with the nearest earlier unused non-signal in the same fold, predicted state, UTC hour and weekday/weekend group, within seven days. "
             "No return values enter the matching rule. Exposure, holding time, delay and cost treatment are equal within each pair. "
             "This observational comparison controls these measured contexts and does not establish causality.", "",
             markdown_table(["Delay (s)", "Matched pairs", "Unmatched signals", "Signal net bp", "Control net bp", "Incremental bp"], matched_rows), "",
             "This table assumes 2 bp round-trip costs. The ledger and cost scenarios retain 0, 1, 2, 5 and 10 bp. "
             "Equal costs cancel in the incremental comparison; five delay tests form a separate family.", "",
             markdown_table(["Horizon (s)", "Return-only MSE (bp^2)", "Return + flow MSE (bp^2)", "MSE improvement"], control_rows), "",
             "Both return models are fitted on earlier observations and evaluated on the same labels. "
             "The additional completed imbalance feature tests incremental flow information after controlling for the completed return. "
             "Five paired MSE comparisons have separate Holm adjustment. Positive raw improvements still require uncertainty checks in flow_control_inference.csv.", "",
             "![Alpha controls](figures/09_alpha_controls.png)", "",
             "## Formal state interactions", "",
             f"{len(supported)} of 15 pooled omnibus tests receive support at both adjusted block lengths. "
             "Each null hypothesis states that all four state-specific factor slopes are equal. "
             "The centred block-bootstrap maximum statistic accounts for three reference-state contrasts. "
             "State-specific intercepts are retained, and historical scales keep the factor units comparable. "
             "Evidence of different slopes does not establish profitable trading in any state.", "",
             "![State interactions](figures/10_state_interactions.png)", "",
             "## Illustrative order reviews", "",
             "Clock times and review limits were fixed before these experiments. Each case uses a 1m USDT order and 5% participation. "
             "A deadline passes only if predicted completion probability is at least 80% and adverse q95 is at most 30 bp. "
             "The first passing deadline is recorded; otherwise the output calls for reviewing capacity, risk or order size. "
             "These limits are illustrative assumptions, not desk mandates. Later outcomes appear separately in decision_cases.csv.", "",
             "![Decision cases](figures/11_decision_cases.png)", "",
             "## Literature and frozen holdout", "",
             "The fixed daily momentum experiment is motivated by [Liu and Tsyvinski](https://www.nber.org/papers/w24877) "
             "and [Moskowitz, Ooi and Pedersen](https://w4.stern.nyu.edu/facdir/lpederse/papers/TimeSeriesMomentum.pdf). "
             "The first studies daily/weekly cryptocurrency momentum; the second studies monthly own-return trends across futures. "
             "Our fixed 1-, 7- and 28-day BTC long/cash implementation is an adaptation, not a replication or a claim that published returns persist here.", "",
             markdown_table(["Lookback (days)", "Portfolio", "Daily intervals", "Net return %", "Max drawdown %", "Mean BTC exposure %", "Turnover multiple"], momentum_rows), "",
             "The primary cost assumption is 2 bp round-trip, charged on actual exposure changes and terminal liquidation. "
             "Signals use completed days, and prices use delayed 00:01 UTC opens. Cash earns zero. "
             "The past-frequency BTC/cash benchmark fixes its target exposure using earlier calibration signals; realised exposure can differ from momentum. "
             "All three windows, controls and cost scenarios are retained, with no best-window selection.", "",
             markdown_table(["Paired daily net-return comparison", "Incremental bp/day [95% interval]", "Positive support at both blocks"], momentum_tests), "",
             "These nine comparisons form a separate Holm family. Return differences are compared on the same daily intervals. "
             "A positive compounded return alone does not establish an advantage over the benchmarks. "
             "Sharpe ratios in the detailed tables are descriptive and particularly unstable over a short holdout.", "",
             "![Daily momentum and controls](figures/12_literature_momentum.png)", "",
             "The candidate holdout is 6 November through 2 December 2026. It is evaluated only after actual fitted parameters, code and settings are frozen and hashed. "
             "The author confirmed that this interval had not been used for research, and the local metadata audit found no earlier source coverage beyond 5 November. "
             "At 27 days it cannot support four 7-day or four 28-day blocks. Holdout inference therefore remains insufficient_blocks; no significance threshold is relaxed.", ""]
    (output / "VALIDATION_NOTE.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    """Audit the existing data and run the three core research modules offline."""
    from desk_charts import draw_desk_charts, draw_validation_charts
    from desk_data import add_desk_features
    from desk_flow import flow_research
    from desk_momentum import momentum_research

    parser = argparse.ArgumentParser(description="Trading capacity, waiting risk and conditional trade flow")
    parser.add_argument("--config", type=Path, default=Path("configs/full.json"))
    parser.add_argument("--research-config", type=Path, default=Path("configs/desk.json"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lock = None
    output = None
    try:
        config = load_config(args.config)
        settings = load_research_config(args.research_config)
        if pd.Timestamp(config["end"]) > pd.Timestamp(settings["historical_end_exclusive"]):
            raise ValueError("This frozen run uses the previously inspected sample only; keep fresh holdout data separate.")
        output = (args.output_dir or config["report_dir"] / "desk_v2").resolve()
        source = config["data_dir"].resolve()
        if output == source or source in output.parents:
            raise ValueError("Research outputs must stay outside the raw data directory.")
        output.mkdir(parents=True, exist_ok=True)
        identity = run_identity(settings)
        write_json(output / "design.json", identity)
        write_json(output / "summary.json", {"status": "RUNNING", "started_at": now_utc()})
        lock = create_lock(config["data_dir"])
        logging.info("Auditing source files before the supplementary research")
        quality, checked_days, gaps = audit(config)
        if not quality["ready_for_analysis"]:
            write_json(output / "summary.json", {"status": "SOURCE_QUALITY_FAIL", "quality": quality})
            return 2
        minute, second_targets, provenance = prepared_data(config, settings, output / "cache", args.refresh_cache)
        features = add_desk_features(minute)
        features.index = (features.index + pd.Timedelta(minutes=1)).rename("ready_at")
        features = features[(features.index.minute % settings["decision_step_minutes"] == 0) & (features["n"] == 60)]
        folds = make_folds(features.index, settings)
        if not folds:
            raise ValueError("No monthly evaluation window after fitting and calibration.")
        tables, states = run_forecasts(minute, features, folds, settings, output / "cache")
        logging.info("Summarising completion censoring and capacity-risk states")
        tables.update(outcome_tables(minute, states, settings))
        logging.info("Testing the planned forecast-loss comparisons")
        tables["forecast_inference"] = forecast_inference(tables["forecast_daily"], settings)
        primary_states = states[states["horizon_minutes"] == settings["primary_horizon_minutes"]]
        logging.info("Testing the three fixed flow hypotheses and cost/delay sensitivity")
        tables.update(flow_research(features, second_targets, primary_states, folds, settings))
        logging.info("Evaluating the fixed literature-based momentum variants")
        tables.update(momentum_research(minute, folds, settings))
        tables["decision_cases"] = decision_case_table(states, settings)
        tables["walk_forward_folds"] = pd.DataFrame(folds)
        tables["research_log"] = pd.DataFrame([
            {"hypothesis": "H1", "scope": "Capacity beyond seasonal baseline", "status": "evaluated", "evidence": "forecast_inference.csv"},
            {"hypothesis": "H2", "scope": "Waiting risk and incremental activity", "status": "evaluated", "evidence": "forecast_scores.csv"},
            {"hypothesis": "H3", "scope": "Predicted capacity-risk states", "status": "descriptive evaluation", "evidence": "state_summary.csv"},
            {"hypothesis": "H4a", "scope": "Persistent flow", "status": "evaluated", "evidence": "flow_inference.csv"},
            {"hypothesis": "H4b", "scope": "Price-flow divergence", "status": "evaluated", "evidence": "flow_inference.csv"},
            {"hypothesis": "H4c", "scope": "Five-minute momentum", "status": "evaluated", "evidence": "flow_inference.csv"},
            {"hypothesis": "C1", "scope": "Persistence and turnover EWMA controls", "status": "evaluated", "evidence": "forecast_inference.csv"},
            {"hypothesis": "C2", "scope": "Risk quantile and tail calibration", "status": "descriptive intervals", "evidence": "risk_quantile_calibration.csv"},
            {"hypothesis": "C3", "scope": "Matched long/cash control", "status": "evaluated", "evidence": "flow_matched_inference.csv"},
            {"hypothesis": "C4", "scope": "Incremental flow over reversal", "status": "evaluated", "evidence": "flow_control_inference.csv"},
            {"hypothesis": "C5", "scope": "Equality of state factor slopes", "status": "evaluated", "evidence": "flow_interaction_inference.csv"},
            {"hypothesis": "Fresh holdout", "scope": "Separate frozen-model evaluation", "status": "separate command", "evidence": "desk_holdout.py"},
        ])
        table_dir = output / "tables"
        table_dir.mkdir(exist_ok=True)
        for name, table in tables.items():
            table.to_csv(table_dir / (name + ".csv"), index=False, encoding="utf-8")
        period = str(config["start"].date()) + " to " + str(config["end"].date()) + " UTC (end exclusive)"
        draw_desk_charts(tables, output / "figures", period, settings)
        evaluation_period = str(folds[0]["test_start"].date()) + " to " + str(folds[-1]["test_end"].date()) + " UTC (end exclusive)"
        draw_validation_charts(tables, output / "figures", "Retrospective monthly walk-forward | " + evaluation_period, settings)
        summary = {"status": "COMPLETE", "generated_at": now_utc(), "quality": quality,
                   "provenance": provenance, "run": identity, "monthly_folds": len(folds),
                   "evaluation_start": folds[0]["test_start"].isoformat(),
                   "evaluation_end_exclusive": folds[-1]["test_end"].isoformat(),
                   "decision_samples_primary_horizon": len(primary_states),
                   "figure_count": len(list((output / "figures").glob("*.png"))), "table_count": len(tables),
                   "fresh_holdout_evaluated": False, "raw_data_changed": False,
                   "validation_scope": "Retrospective walk-forward evaluation on previously inspected data"}
        write_research_note(tables, summary, output, settings)
        write_validation_note(tables, summary, output, settings)
        write_json(output / "summary.json", summary)
        logging.info("Supplementary research complete: %s", output)
        return 0
    except KeyboardInterrupt:
        if output is not None:
            write_json(output / "summary.json", {"status": "INTERRUPTED", "updated_at": now_utc()})
        return 130
    except Exception as error:
        logging.exception("Supplementary research failed")
        if output is not None:
            write_json(output / "summary.json", {"status": "FAILED", "error_type": type(error).__name__, "updated_at": now_utc()})
        return 1
    finally:
        remove_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())
