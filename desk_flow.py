"""Check three fixed trade-flow hypotheses and delayed long/cash price proxies."""

import logging
from collections import deque
import json

import numpy as np
import pandas as pd

from analysis import MOMENTS, correlations_from_sums, holm_adjust


FACTORS = ["persistent_flow", "price_flow_divergence", "momentum_5"]
STATES = ["High capacity / Low risk", "High capacity / High risk",
          "Low capacity / Low risk", "Low capacity / High risk"]


def fit_price_flow(frame):
    """Fit the current return response using past completed observations."""
    work = frame[["imbalance", "return"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(work) < 2:
        return np.nan, np.nan
    x = work["imbalance"].to_numpy()
    y = work["return"].to_numpy() * 10000
    centered = x - x.mean()
    denominator = np.dot(centered, centered)
    slope = 0.0
    if denominator > 0:
        slope = float(np.dot(centered, y - y.mean()) / denominator)
    intercept = float(y.mean() - slope * x.mean())
    return intercept, slope


def factor_values(frame, intercept, slope):
    """Keep one definition and direction for each factor throughout the study."""
    result = pd.DataFrame(index=frame.index)
    result["persistent_flow"] = frame["flow_persistent"]
    # Positive divergence means price rose less than its fitted flow response.
    result["price_flow_divergence"] = intercept + slope * frame["imbalance"] - 10000 * frame["return"]
    result["momentum_5"] = frame["momentum_5"]
    return result


def historical_buckets(values, cutoffs):
    """Apply past cutoffs without ranking the evaluation sample."""
    values = np.asarray(values, dtype=float)
    result = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    result[valid] = np.searchsorted(np.asarray(cutoffs), values[valid], side="right") + 1
    return result


def usable_flow_rows(frame):
    """Keep completed observations with all four current flow inputs available."""
    columns = ["return", "imbalance", "flow_persistent", "momentum_5"]
    return frame.loc[(frame["n"] == 60) & np.isfinite(frame[columns]).all(axis=1)].copy()


def fit_flow_bundle(fit, cal, fit_targets, fit_end, settings):
    """Save every fitted flow parameter before looking at evaluation outcomes."""
    fit, cal = usable_flow_rows(fit), usable_flow_rows(cal)
    fit_end = pd.Timestamp(fit_end)
    if len(fit) and fit.index.max() >= fit_end:
        raise ValueError("Flow fitting inputs must finish before the fit boundary.")
    enough = len(fit) >= settings.get("min_fit_rows", 200) and len(cal) >= settings.get("min_calibration_rows", 100)
    intercept, slope = fit_price_flow(fit) if enough else (np.nan, np.nan)
    enough = enough and np.isfinite(intercept) and np.isfinite(slope)
    bundle = {"status": "ok" if enough else "insufficient_history", "fit_pairs": len(fit), "cal_pairs": len(cal),
              "fit_last_ready_at": fit.index.max().isoformat() if len(fit) else None,
              "cal_last_ready_at": cal.index.max().isoformat() if len(cal) else None,
              "intercept_bps": float(intercept), "slope_bps": float(slope),
              "cutoffs": {}, "factor_scales": {}, "long_threshold": np.nan, "controls": {}}
    fit_factors, cal_factors = factor_values(fit, intercept, slope), factor_values(cal, intercept, slope)
    for factor in FACTORS:
        cutoffs = cal_factors[factor].quantile([.2, .4, .6, .8]).to_numpy() if enough else np.full(4, np.nan)
        center = float(fit_factors[factor].mean()) if enough else np.nan
        scale = float(fit_factors[factor].std(ddof=0)) if enough else np.nan
        if np.isfinite(scale) and scale < 1e-12:
            scale = 1.0
        bundle["cutoffs"][factor] = cutoffs.tolist()
        bundle["factor_scales"][factor] = {"center": center, "scale": scale}
    if enough:
        bundle["long_threshold"] = max(0.0, bundle["cutoffs"]["persistent_flow"][-1])
    for horizon in settings.get("flow_horizons_seconds", [5, 15, 30, 60, 300]):
        column = "flow_return_" + str(horizon) + "s"
        target = fit_targets[column].reindex(fit.index) if column in fit_targets else pd.Series(np.nan, index=fit.index)
        valid = target.notna() & np.isfinite(target)
        valid &= fit.index + pd.Timedelta(seconds=horizon) <= fit_end
        selected = fit.loc[valid]
        row = {"status": "insufficient_history", "fit_samples": len(selected), "fit_last_target_end": None}
        if enough and len(selected) >= settings.get("min_fit_rows", 200):
            x = np.column_stack([-10000 * selected["return"].to_numpy(), selected["imbalance"].to_numpy()])
            center, scale = x.mean(axis=0), x.std(axis=0)
            scale = np.where(scale > 1e-12, scale, 1.0)
            z = (x - center) / scale
            y = target.loc[valid].to_numpy()
            reversal = np.column_stack([np.ones(len(z)), z[:, 0]])
            combined = np.column_stack([np.ones(len(z)), z])
            row.update({"status": "ok", "feature_center": center.tolist(), "feature_scale": scale.tolist(),
                        "mean_y": float(y.mean()),
                        "coefficients_reversal": np.linalg.lstsq(reversal, y, rcond=None)[0].tolist(),
                        "coefficients_reversal_flow": np.linalg.lstsq(combined, y, rcond=None)[0].tolist(),
                        "fit_last_target_end": (selected.index.max() + pd.Timedelta(seconds=horizon)).isoformat()})
        bundle["controls"][str(horizon)] = row
    return bundle


def control_predictions(frame, model):
    """Apply the same frozen return-only and return-plus-flow regressions."""
    if model["status"] != "ok":
        return {name: np.full(len(frame), np.nan) for name in ["training_mean", "reversal", "reversal_flow"]}
    x = np.column_stack([-10000 * frame["return"].to_numpy(), frame["imbalance"].to_numpy()])
    z = (x - np.asarray(model["feature_center"])) / np.asarray(model["feature_scale"])
    simple = np.asarray(model["coefficients_reversal"])
    combined = np.asarray(model["coefficients_reversal_flow"])
    return {"training_mean": np.full(len(frame), model["mean_y"]),
            "reversal": simple[0] + simple[1] * z[:, 0],
            "reversal_flow": combined[0] + z @ combined[1:]}


def build_flow_samples(features, second_targets, states, folds, settings, frozen_models=None):
    """Fit before calibration, then apply frozen factors to the next month."""
    if not features.index.is_unique or not second_targets.index.is_unique or not states.index.is_unique:
        raise ValueError("Flow inputs need unique ready_at timestamps.")
    if features.index.tz is None or second_targets.index.tz is None:
        raise ValueError("Flow inputs need timezone-aware timestamps.")
    grid = features.index.intersection(second_targets.index).sort_values()
    base = usable_flow_rows(features.loc[grid])
    parts = []
    audits = []
    previous_end = None
    for fold in folds:
        fit_start, fit_end = pd.Timestamp(fold["fit_start"]), pd.Timestamp(fold["fit_end"])
        cal_start, cal_end = pd.Timestamp(fold["cal_start"]), pd.Timestamp(fold["cal_end"])
        left, right = pd.Timestamp(fold["test_start"]), pd.Timestamp(fold["test_end"])
        if not fit_start < fit_end <= cal_start < cal_end <= left < right:
            raise ValueError("Flow fitting, calibration and evaluation must be chronological.")
        if previous_end is not None and left < previous_end:
            raise ValueError("Flow evaluation folds must not overlap.")
        previous_end = right
        fit = base.loc[(base.index >= fit_start) & (base.index < fit_end)]
        cal = base.loc[(base.index >= cal_start) & (base.index < cal_end)]
        test = base.loc[(base.index >= left) & (base.index < right)]
        key = fold.get("fold", str(left))
        if frozen_models is None:
            bundle = fit_flow_bundle(fit, cal, second_targets, fit_end, settings)
        else:
            if key not in frozen_models:
                raise ValueError("Missing frozen flow bundle for " + str(key))
            bundle = frozen_models[key]
            if bundle["fit_last_ready_at"] and pd.Timestamp(bundle["fit_last_ready_at"]) >= fit_end:
                raise ValueError("Frozen flow fit crosses the declared fit boundary.")
            if bundle["cal_last_ready_at"] and pd.Timestamp(bundle["cal_last_ready_at"]) >= left:
                raise ValueError("Frozen flow calibration crosses the evaluation boundary.")
        intercept, slope = bundle["intercept_bps"], bundle["slope_bps"]
        enough = bundle["status"] == "ok"
        values = factor_values(test, intercept, slope)
        for name in FACTORS:
            cutoffs = bundle["cutoffs"][name]
            row = {"fold": fold.get("fold", str(left)), "factor": name,
                   "fit_start": fit_start, "fit_end_exclusive": fit_end,
                   "cal_start": cal_start, "cal_end_exclusive": cal_end,
                   "test_start": left, "test_end_exclusive": right,
                   "fit_pairs": bundle["fit_pairs"], "cal_pairs": bundle["cal_pairs"], "evaluation_anchors": len(test),
                   "fit_last_ready_at": pd.Timestamp(bundle["fit_last_ready_at"]),
                   "cal_last_ready_at": pd.Timestamp(bundle["cal_last_ready_at"]),
                   "intercept_bps": intercept, "slope_bps": slope,
                   "factor_center": bundle["factor_scales"][name]["center"],
                   "factor_scale": bundle["factor_scales"][name]["scale"],
                   "parameter_source": "historical_fit" if frozen_models is None else "frozen_bundle",
                   "control_models_json": json.dumps(bundle["controls"], sort_keys=True),
                   "status": "ok" if enough else "insufficient_history"}
            for quantile, value in zip([20, 40, 60, 80], cutoffs):
                row["q" + str(quantile)] = value
            audits.append(row)
            if enough:
                values[name + "_bucket"] = historical_buckets(values[name], cutoffs)
                scale = bundle["factor_scales"][name]
                values[name + "_z"] = (values[name] - scale["center"]) / scale["scale"]
                if name == "persistent_flow":
                    values["long_threshold"] = bundle["long_threshold"]
        if enough and len(values):
            values["reversal_1"] = -10000 * test["return"]
            for horizon, model in bundle["controls"].items():
                for name, prediction in control_predictions(test, model).items():
                    values["prediction_" + name + "_" + horizon + "s"] = prediction
            values["fold"] = fold.get("fold", str(left))
            values["fold_end"] = right
            values["state"] = states["state"].reindex(values.index).fillna("Unavailable")
            values = values.join(second_targets, how="left")
            parts.append(values)
    if not parts:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="ready_at")), pd.DataFrame(audits)
    result = pd.concat(parts).sort_index()
    result.index.name = "ready_at"
    if not result.index.is_unique:
        raise ValueError("Flow evaluation timestamps were repeated.")
    return result, pd.DataFrame(audits)


def stage_ranges(folds):
    """Keep complete calendar positions, including days with no valid pairs."""
    if not folds:
        return []
    left = min(pd.Timestamp(f["test_start"]) for f in folds)
    right = max(pd.Timestamp(f["test_end"]) for f in folds)
    rows = [("All", left, right)]
    for year in range(left.year, (right - pd.Timedelta(nanoseconds=1)).year + 1):
        start = max(left, pd.Timestamp(year=year, month=1, day=1, tz="UTC"))
        end = min(right, pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC"))
        rows.append((str(year), start, end))
    return rows


def paired_metrics(frame):
    """Report association and signed-call accuracy without discarding flat returns."""
    n = len(frame)
    result = {"pairs": n, "pearson_ic": np.nan, "spearman_ic": np.nan,
              "directional_calls": 0, "hit_rate": np.nan, "zero_return_share": np.nan,
              "mean_forward_return_bps": np.nan, "top_minus_bottom_bps": np.nan}
    if n == 0:
        return result
    x, y = frame["x"], frame["y"]
    if n >= 3 and x.std() > 0 and y.std() > 0:
        result["pearson_ic"] = float(x.corr(y))
        result["spearman_ic"] = float(x.rank().corr(y.rank()))
    calls = x != 0
    result["directional_calls"] = int(calls.sum())
    if calls.any():
        result["hit_rate"] = float((np.sign(x[calls]) * y[calls] > 0).mean())
    result["zero_return_share"] = float((y == 0).mean())
    result["mean_forward_return_bps"] = float(y.mean())
    top = y[frame["bucket"] == 5]
    bottom = y[frame["bucket"] == 1]
    if len(top) and len(bottom):
        result["top_minus_bottom_bps"] = float(top.mean() - bottom.mean())
    return result


def flow_tables(samples, folds, horizons):
    """Keep chronological metrics, historical buckets and daily paired sums."""
    metrics, profiles, daily_parts = [], [], []
    stages = stage_ranges(folds)
    for factor in FACTORS:
        for horizon in horizons:
            column = "flow_return_" + str(horizon) + "s"
            if samples.empty or column not in samples:
                work = pd.DataFrame(columns=["x", "y", "bucket", "state", "date"])
                work.index = pd.DatetimeIndex([], tz="UTC")
            else:
                work = pd.DataFrame({"x": samples[factor], "y": samples[column],
                                     "bucket": samples[factor + "_bucket"], "state": samples["state"]})
                valid = np.isfinite(work[["x", "y"]]).all(axis=1)
                valid = valid & (work.index + pd.Timedelta(seconds=horizon) <= samples["fold_end"])
                work = work.loc[valid].copy()
                work["date"] = work.index.normalize()
            for state in ["All"] + STATES:
                selected = work if state == "All" else work.loc[work["state"] == state]
                for stage, left, right in stages:
                    group = selected.loc[(selected.index >= left) & (selected.index < right)]
                    row = {"stage": stage, "factor": factor, "horizon_seconds": horizon, "state": state}
                    row.update(paired_metrics(group))
                    row["state_available_pairs"] = int(group["state"].isin(STATES).sum())
                    row["state_unavailable_pairs"] = len(group) - row["state_available_pairs"]
                    metrics.append(row)
                    for bucket in range(1, 6):
                        outcome = group.loc[group["bucket"] == bucket, "y"]
                        profiles.append({"stage": stage, "factor": factor, "horizon_seconds": horizon,
                                         "state": state, "historical_bucket": bucket, "pairs": len(outcome),
                                         "mean_return_bps": outcome.mean(), "median_return_bps": outcome.median()})
                if len(selected):
                    sums = pd.DataFrame({"date": selected["date"], "pairs": 1,
                                         "sum_x": selected["x"], "sum_y": selected["y"],
                                         "sum_xx": selected["x"] ** 2, "sum_yy": selected["y"] ** 2,
                                         "sum_xy": selected["x"] * selected["y"],
                                         "top_pairs": (selected["bucket"] == 5).astype(int),
                                         "top_return_sum": selected["y"].where(selected["bucket"] == 5, 0),
                                         "bottom_pairs": (selected["bucket"] == 1).astype(int),
                                         "bottom_return_sum": selected["y"].where(selected["bucket"] == 1, 0)})
                    sums = sums.groupby("date").sum().reset_index()
                    sums["factor"] = factor
                    sums["horizon_seconds"] = horizon
                    sums["state"] = state
                    daily_parts.append(sums)
    daily_columns = ["date"] + MOMENTS + ["top_pairs", "top_return_sum", "bottom_pairs", "bottom_return_sum",
                                          "factor", "horizon_seconds", "state"]
    daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame(columns=daily_columns)
    return pd.DataFrame(metrics), pd.DataFrame(profiles), daily


def bootstrap_counts(length, block_size, draws, seed):
    """Count resampled calendar days once and reuse them for every planned test."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, length), dtype=np.float64)
    blocks = (length + block_size - 1) // block_size
    offsets = np.arange(block_size)
    for i in range(draws):
        starts = rng.integers(0, length, size=blocks)
        indices = ((starts[:, None] + offsets) % length).ravel()[:length]
        counts[i] = np.bincount(indices, minlength=length)
    return counts


def flow_inference(daily, folds, horizons, settings):
    """Test the full fixed IC family with two calendar-block lengths and Holm adjustment."""
    keys = [(factor, horizon, state) for factor in FACTORS for horizon in horizons for state in ["All"] + STATES]
    groups = {}
    if len(daily):
        groups = dict(tuple(daily.groupby(["factor", "horizon_seconds", "state"])))
    rows = []
    draws = settings.get("bootstrap_draws", 1999)
    for stage, left, right in stage_ranges(folds):
        dates = pd.date_range(left.normalize(), (right - pd.Timedelta(nanoseconds=1)).normalize(), freq="D")
        if len(dates) == 0:
            continue
        matrix = np.zeros((len(dates), len(keys), 6))
        for j, key in enumerate(keys):
            if key in groups:
                frame = groups[key].set_index("date")[MOMENTS].reindex(dates).fillna(0)
                matrix[:, j] = frame.to_numpy()
        estimates = correlations_from_sums(matrix.sum(axis=0))
        usable = (matrix[:, :, 0] > 0).sum(axis=0)
        for size in settings.get("block_days", [7, 28]):
            logging.info("Flow IC inference: %s, %s-day blocks", stage, size)
            counts = bootstrap_counts(len(dates), size, draws, settings.get("seed", 42))
            sums = (counts @ matrix.reshape(len(dates), -1)).reshape(draws, len(keys), 6)
            bootstrap = correlations_from_sums(sums.reshape(-1, 6)).reshape(draws, len(keys))
            for j, (factor, horizon, state) in enumerate(keys):
                estimate = estimates[j]
                row = {"stage": stage, "block_setting": str(size) + "_days", "block_size": size,
                       "test_id": factor + "_" + str(horizon) + "s_" + state,
                       "factor": factor, "horizon_seconds": horizon, "state": state,
                       "estimate": estimate, "null": 0.0, "calendar_units": len(dates),
                       "usable_units": int(usable[j]), "pairs": int(matrix[:, j, 0].sum()),
                       "ci95_low": np.nan, "ci95_high": np.nan, "p_value": np.nan,
                       "bootstrap_draws": 0, "status": "insufficient_blocks"}
                if np.isfinite(estimate) and usable[j] >= 4 * size:
                    values = bootstrap[:, j]
                    values = values[np.isfinite(values)]
                    if len(values) >= 0.95 * draws:
                        low, high = 2 * estimate - np.quantile(values, [0.975, 0.025])
                        row["ci95_low"], row["ci95_high"] = np.clip([low, high], -1, 1)
                        row["p_value"] = float((1 + (np.abs(values - estimate) >= abs(estimate)).sum()) / (len(values) + 1))
                        row["bootstrap_draws"] = len(values)
                        row["status"] = "ok"
                    else:
                        row["status"] = "too_few_valid_resamples"
                rows.append(row)
    if not rows:
        return pd.DataFrame()
    return holm_adjust(pd.DataFrame(rows))


def non_overlapping_entries(times, minimum_delay, maximum_delay, hold_seconds):
    """Use the same non-overlapping entry opportunities for every delay scenario."""
    keep = np.zeros(len(times), dtype=bool)
    busy_until = None
    for i, ready_at in enumerate(times):
        earliest_entry = ready_at + pd.Timedelta(seconds=minimum_delay)
        if busy_until is None or earliest_entry >= busy_until:
            keep[i] = True
            busy_until = ready_at + pd.Timedelta(seconds=maximum_delay + hold_seconds)
    return keep


def flow_economics(samples, folds, settings):
    """Apply one round-trip cost to each delayed long/cash price-proxy trade."""
    delays = settings.get("delays_seconds", [1, 5, 15, 30, 60])
    costs = settings.get("round_trip_costs_bps", [0, 1, 2, 5, 10])
    if not delays or any(d < 1 for d in delays) or any(c < 0 for c in costs):
        raise ValueError("Use positive execution delays and nonnegative round-trip costs.")
    hold = settings.get("economic_horizon_seconds", 60)
    if hold != 60:
        raise ValueError("The pre-specified flow sensitivity uses a 60-second holding period.")
    columns = ["execution_return_60s_delay_" + str(delay) + "s" for delay in delays]
    valid = pd.Series(False, index=samples.index)
    signals = valid.copy()
    if not samples.empty:
        signals = samples["persistent_flow"] > samples["long_threshold"]
        valid = signals & np.isfinite(samples[columns]).all(axis=1)
        # A second's opening price at the next fold boundary is not available in this fold.
        valid = valid & (samples.index + pd.Timedelta(seconds=max(delays) + hold) < samples["fold_end"])
    selected = samples.loc[valid].copy()
    if len(selected):
        selected = selected.loc[non_overlapping_entries(selected.index, min(delays), max(delays), hold)]
    rows = []
    for stage, left, right in stage_ranges(folds):
        group = selected.loc[(selected.index >= left) & (selected.index < right)]
        candidate_count = int(signals.loc[(signals.index >= left) & (signals.index < right)].sum())
        for delay, column in zip(delays, columns):
            gross = group[column].to_numpy() if len(group) else np.array([])
            for cost in costs:
                net = gross - cost
                rows.append({"stage": stage, "factor": "persistent_flow", "position": "long_or_cash",
                             "holding_seconds": hold, "delay_seconds": delay, "roundtrip_cost_bps": cost,
                             "candidate_signals": candidate_count, "trades": len(gross),
                             "mean_gross_bps": float(gross.mean()) if len(gross) else np.nan,
                             "mean_net_bps": float(net.mean()) if len(net) else np.nan,
                             "median_net_bps": float(np.median(net)) if len(net) else np.nan,
                             "win_rate": float((net > 0).mean()) if len(net) else np.nan,
                             "sum_net_bps_fixed_notional": float(net.sum()),
                             "one_way_notional_turnover_approx": 2 * len(gross),
                             "time_in_market_seconds": hold * len(gross),
                             "evaluation_seconds": (right - left).total_seconds(),
                             "interpretation": "delayed price-proxy sensitivity; not observed fills"})
    ledger = pd.DataFrame(columns=["ready_at", "entry_time", "exit_time", "fold", "state", "signal",
                                   "historical_threshold", "delay_seconds", "holding_seconds", "gross_return_bps"])
    if len(selected):
        delay = min(delays)
        ledger = pd.DataFrame({"ready_at": selected.index,
                               "entry_time": selected.index + pd.Timedelta(seconds=delay),
                               "exit_time": selected.index + pd.Timedelta(seconds=delay + hold),
                               "fold": selected["fold"].to_numpy(), "state": selected["state"].to_numpy(),
                               "signal": selected["persistent_flow"].to_numpy(),
                               "historical_threshold": selected["long_threshold"].to_numpy(),
                               "delay_seconds": delay, "holding_seconds": hold,
                               "gross_return_bps": selected["execution_return_60s_delay_" + str(delay) + "s"].to_numpy()})
    return pd.DataFrame(rows), ledger


def paired_mean_tests(daily, folds, test_ids, settings, unit, positive_means):
    """Test a fixed family of paired mean differences using calendar-day blocks."""
    rows = []
    draws = settings.get("bootstrap_draws", 1999)
    for stage, left, right in stage_ranges(folds):
        dates = pd.date_range(left.normalize(), (right - pd.Timedelta(nanoseconds=1)).normalize(), freq="D")
        matrix = np.zeros((len(dates), len(test_ids), 2))
        for j, test_id in enumerate(test_ids):
            part = daily.loc[daily["test_id"] == test_id] if len(daily) else daily
            if len(part):
                matrix[:, j] = part.set_index("date")[["pairs", "sum_difference"]].reindex(dates).fillna(0).to_numpy()
        totals = matrix.sum(axis=0)
        estimates = np.divide(totals[:, 1], totals[:, 0], out=np.full(len(test_ids), np.nan), where=totals[:, 0] > 0)
        usable = (matrix[:, :, 0] > 0).sum(axis=0)
        for block in settings.get("block_days", [7, 28]):
            counts = bootstrap_counts(len(dates), block, draws, settings.get("seed", 42))
            sums = (counts @ matrix.reshape(len(dates), -1)).reshape(draws, len(test_ids), 2)
            bootstrap = np.divide(sums[:, :, 1], sums[:, :, 0], out=np.full((draws, len(test_ids)), np.nan), where=sums[:, :, 0] > 0)
            for j, test_id in enumerate(test_ids):
                estimate = estimates[j]
                row = {"stage": stage, "test_id": test_id, "block_setting": str(block) + "_days", "block_size": block,
                       "estimate": estimate, "null": 0.0, "unit": unit, "positive_means": positive_means,
                       "pairs": int(totals[j, 0]), "usable_units": int(usable[j]), "calendar_units": len(dates),
                       "ci95_low": np.nan, "ci95_high": np.nan, "p_value": np.nan,
                       "bootstrap_draws": 0, "status": "insufficient_blocks"}
                values = bootstrap[:, j]
                values = values[np.isfinite(values)]
                if np.isfinite(estimate) and usable[j] >= 4 * block and len(values) >= .95 * draws:
                    row["ci95_low"], row["ci95_high"] = 2 * estimate - np.quantile(values, [.975, .025])
                    row["p_value"] = float((1 + (np.abs(values - estimate) >= abs(estimate)).sum()) / (len(values) + 1))
                    row["bootstrap_draws"], row["status"] = len(values), "ok"
                rows.append(row)
    if not rows:
        return pd.DataFrame()
    table = holm_adjust(pd.DataFrame(rows))
    table["positive_effect_at_both_block_lengths"] = table["supported_at_both_block_lengths"] & (table["estimate"] > 0)
    return table


def flow_control_tables(samples, folds, settings):
    """Compare frozen return-only and return-plus-flow forecasts on identical labels."""
    rows, daily_parts = [], []
    horizons = settings.get("flow_horizons_seconds", [5, 15, 30, 60, 300])
    for horizon in horizons:
        target = "flow_return_" + str(horizon) + "s"
        models = ["training_mean", "reversal", "reversal_flow"]
        columns = ["prediction_" + name + "_" + str(horizon) + "s" for name in models]
        work = samples.copy()
        if len(work):
            valid = np.isfinite(work[[target] + columns]).all(axis=1)
            valid &= work.index + pd.Timedelta(seconds=horizon) <= work["fold_end"]
            work = work.loc[valid]
        for stage, left, right in stage_ranges(folds):
            part = work.loc[(work.index >= left) & (work.index < right)]
            for model, column in zip(models, columns):
                actual = part[target].to_numpy() if len(part) else np.array([])
                prediction = part[column].to_numpy() if len(part) else np.array([])
                error = actual - prediction
                ic = np.nan
                if len(part) > 2 and actual.std() > 0 and prediction.std() > 0:
                    ic = float(np.corrcoef(actual, prediction)[0, 1])
                rows.append({"stage": stage, "horizon_seconds": horizon, "model": model, "samples": len(part),
                             "mse_bps2": float((error ** 2).mean()) if len(part) else np.nan,
                             "mae_bps": float(np.abs(error).mean()) if len(part) else np.nan,
                             "prediction_ic": ic})
        if len(work):
            actual = work[target].to_numpy()
            simple = work[columns[1]].to_numpy()
            combined = work[columns[2]].to_numpy()
            daily = pd.DataFrame({"date": work.index.normalize(), "pairs": 1,
                                  "sum_difference": (actual - simple) ** 2 - (actual - combined) ** 2})
            daily = daily.groupby("date", as_index=False).sum()
            daily["test_id"] = "reversal_flow_vs_reversal_" + str(horizon) + "s"
            daily_parts.append(daily)
    daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame(columns=["date", "pairs", "sum_difference", "test_id"])
    tests = ["reversal_flow_vs_reversal_" + str(h) + "s" for h in horizons]
    inference = paired_mean_tests(daily, folds, tests, settings, "squared basis points", "lower MSE after adding flow")
    return {"flow_control_scores": pd.DataFrame(rows), "flow_control_daily": daily, "flow_control_inference": inference}


def matched_flow_pairs(samples, settings):
    """Match a signal to the latest earlier unused non-signal with the same context."""
    delays = settings.get("delays_seconds", [1, 5, 15, 30, 60])
    hold = settings.get("economic_horizon_seconds", 60)
    columns = ["execution_return_60s_delay_" + str(delay) + "s" for delay in delays]
    if samples.empty:
        return samples.copy(), pd.DataFrame(columns=["signal_position", "control_position"])
    valid = np.isfinite(samples[columns]).all(axis=1)
    valid &= samples.index + pd.Timedelta(seconds=max(delays) + hold) < samples["fold_end"]
    work = samples.loc[valid].sort_index().copy()
    work = work.loc[non_overlapping_entries(work.index, min(delays), max(delays), hold)]
    work["is_signal"] = work["persistent_flow"] > work["long_threshold"]
    queues = {}
    pairs = []
    maximum_gap = pd.Timedelta(days=settings.get("matching_max_days", 7))
    for position, row in enumerate(work.itertuples()):
        time = row.Index
        if row.state not in STATES:
            continue
        key = (row.fold, row.state, time.hour, time.dayofweek >= 5)
        queue = queues.setdefault(key, deque())
        while queue and time - work.index[queue[0]] > maximum_gap:
            queue.popleft()
        if row.is_signal:
            if queue:
                pairs.append({"signal_position": position, "control_position": queue.pop()})
        else:
            queue.append(position)
    return work, pd.DataFrame(pairs, columns=["signal_position", "control_position"])


def matched_flow_tables(samples, folds, settings):
    """Report equal-notional matched controls with identical costs and holding periods."""
    work, matches = matched_flow_pairs(samples, settings)
    delays = settings.get("delays_seconds", [1, 5, 15, 30, 60])
    costs = settings.get("round_trip_costs_bps", [0, 1, 2, 5, 10])
    holding = settings.get("economic_horizon_seconds", 60)
    signal = work.iloc[matches["signal_position"].to_numpy(dtype=int)] if len(matches) else work.iloc[:0]
    control = work.iloc[matches["control_position"].to_numpy(dtype=int)] if len(matches) else work.iloc[:0]
    rows, daily_parts = [], []
    for delay in delays:
        column = "execution_return_60s_delay_" + str(delay) + "s"
        signal_return = signal[column].to_numpy() if len(matches) else np.array([])
        control_return = control[column].to_numpy() if len(matches) else np.array([])
        difference = signal_return - control_return
        for stage, left, right in stage_ranges(folds):
            mask = (signal.index >= left) & (signal.index < right)
            eligible = work.loc[(work.index >= left) & (work.index < right)]
            count = int(mask.sum())
            signals = int(eligible["is_signal"].sum()) if len(eligible) else 0
            for cost in costs:
                rows.append({"stage": stage, "delay_seconds": delay, "holding_seconds": holding,
                             "roundtrip_cost_bps": cost, "eligible_opportunities": len(eligible),
                             "eligible_signals": signals, "matched_pairs": count, "unmatched_signals": signals - count,
                             "mean_signal_gross_bps": float(signal_return[mask].mean()) if count else np.nan,
                             "mean_control_gross_bps": float(control_return[mask].mean()) if count else np.nan,
                             "mean_signal_net_bps": float((signal_return[mask] - cost).mean()) if count else np.nan,
                             "mean_control_net_bps": float((control_return[mask] - cost).mean()) if count else np.nan,
                             "incremental_bps": float(difference[mask].mean()) if count else np.nan,
                             "signal_holding_seconds": count * holding, "control_holding_seconds": count * holding,
                             "signal_one_way_notional_units": 2 * count, "control_one_way_notional_units": 2 * count,
                             "interpretation": "matched historical non-signal control; not a causal or executable policy comparison"})
        if len(matches):
            daily = pd.DataFrame({"date": signal.index.normalize(), "pairs": 1, "sum_difference": difference})
            daily = daily.groupby("date", as_index=False).sum()
            daily["test_id"] = "matched_long_delay_" + str(delay) + "s"
            daily_parts.append(daily)
    daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame(columns=["date", "pairs", "sum_difference", "test_id"])
    tests = ["matched_long_delay_" + str(delay) + "s" for delay in delays]
    inference = paired_mean_tests(daily, folds, tests, settings, "basis points per matched pair", "signal return exceeds matched non-signal return")
    ledger = pd.DataFrame(columns=["signal_ready_at", "control_ready_at", "fold", "state", "gap_seconds",
                                   "signal_gross_bps", "control_gross_bps", "incremental_bps", "delay_seconds"])
    if len(matches):
        column = "execution_return_60s_delay_" + str(min(delays)) + "s"
        ledger = pd.DataFrame({"signal_ready_at": signal.index, "control_ready_at": control.index,
                               "fold": signal["fold"].to_numpy(), "state": signal["state"].to_numpy(),
                               "gap_seconds": (signal.index - control.index).total_seconds(),
                               "signal_gross_bps": signal[column].to_numpy(), "control_gross_bps": control[column].to_numpy(),
                               "incremental_bps": signal[column].to_numpy() - control[column].to_numpy(),
                               "delay_seconds": min(delays)})
    return {"flow_matched_scores": pd.DataFrame(rows), "flow_matched_daily": daily,
            "flow_matched_inference": inference, "flow_matched_pairs": ledger}


def slopes_from_sums(sums):
    """Recover separate state slopes with intercepts from daily cross-products."""
    values = np.asarray(sums, dtype=float)
    n, sx, sy, sxx, syy, sxy = np.moveaxis(values, -1, 0)
    centered_xx = sxx - np.divide(sx * sx, n, out=np.zeros_like(n), where=n > 0)
    centered_xy = sxy - np.divide(sx * sy, n, out=np.zeros_like(n), where=n > 0)
    return np.divide(centered_xy, centered_xx, out=np.full_like(n, np.nan), where=(n > 2) & (centered_xx > 1e-12))


def interaction_tables(samples, folds, settings):
    """Test whether a factor's four state slopes differ using paired calendar blocks."""
    horizons = settings.get("flow_horizons_seconds", [5, 15, 30, 60, 300])
    keys = [(factor, horizon) for factor in FACTORS for horizon in horizons]
    parts = []
    for factor, horizon in keys:
        x_column, y_column = factor + "_z", "flow_return_" + str(horizon) + "s"
        if samples.empty:
            continue
        valid = np.isfinite(samples[[x_column, y_column]]).all(axis=1) & samples["state"].isin(STATES)
        valid &= samples.index + pd.Timedelta(seconds=horizon) <= samples["fold_end"]
        selected = samples.loc[valid]
        x, y = selected[x_column].to_numpy(), selected[y_column].to_numpy()
        daily = pd.DataFrame({"date": selected.index.normalize(), "state": selected["state"].to_numpy(),
                              "pairs": 1, "sum_x": x, "sum_y": y, "sum_xx": x * x, "sum_yy": y * y, "sum_xy": x * y})
        daily = daily.groupby(["date", "state"], as_index=False).sum()
        daily["factor"], daily["horizon_seconds"] = factor, horizon
        parts.append(daily)
    daily = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "state", "factor", "horizon_seconds"] + MOMENTS)
    groups = dict(tuple(daily.groupby(["factor", "horizon_seconds", "state"]))) if len(daily) else {}
    rows, contrasts = [], []
    reference = STATES.index("Low capacity / Low risk")
    comparisons = [i for i in range(4) if i != reference]
    draws = settings.get("bootstrap_draws", 1999)
    for stage, left, right in stage_ranges(folds):
        dates = pd.date_range(left.normalize(), (right - pd.Timedelta(nanoseconds=1)).normalize(), freq="D")
        matrix = np.zeros((len(dates), len(keys), 4, 6))
        for j, (factor, horizon) in enumerate(keys):
            for k, state in enumerate(STATES):
                key = (factor, horizon, state)
                if key in groups:
                    matrix[:, j, k] = groups[key].set_index("date")[MOMENTS].reindex(dates).fillna(0).to_numpy()
        sums = matrix.sum(axis=0)
        slopes = slopes_from_sums(sums)
        effects = slopes[:, comparisons] - slopes[:, [reference]]
        usable = (matrix[:, :, :, 0] > 0).sum(axis=0)
        for block in settings.get("block_days", [7, 28]):
            counts = bootstrap_counts(len(dates), block, draws, settings.get("seed", 42))
            boot_sums = (counts @ matrix.reshape(len(dates), -1)).reshape(draws, len(keys), 4, 6)
            boot_slopes = slopes_from_sums(boot_sums)
            boot_effects = boot_slopes[:, :, comparisons] - boot_slopes[:, :, [reference]]
            for j, (factor, horizon) in enumerate(keys):
                estimate = effects[j]
                values = boot_effects[:, j]
                values = values[np.isfinite(values).all(axis=1)]
                row = {"stage": stage, "factor": factor, "horizon_seconds": horizon,
                       "test_id": factor + "_state_interaction_" + str(horizon) + "s",
                       "block_setting": str(block) + "_days", "block_size": block, "null": 0.0,
                       "estimate": float(np.max(np.abs(estimate))) if np.isfinite(estimate).all() else np.nan,
                       "statistic": np.nan, "p_value": np.nan, "pairs": int(sums[j, :, 0].sum()),
                       "minimum_state_usable_days": int(usable[j].min()), "calendar_units": len(dates),
                       "bootstrap_draws": 0, "status": "insufficient_blocks",
                       "unit": "maximum absolute state slope difference, bp per historical factor SD",
                       "hypothesis": "all four state slopes are equal"}
                low, high = np.full(3, np.nan), np.full(3, np.nan)
                if np.isfinite(estimate).all() and usable[j].min() >= 4 * block and len(values) >= .95 * draws:
                    standard_error = values.std(axis=0, ddof=1)
                    # A numerical floor also covers deterministic equal-slope examples.
                    denominator = np.maximum(standard_error, 1e-12)
                    statistic = float(np.max(np.abs(estimate) / denominator))
                    null_statistics = np.max(np.abs(values - estimate) / denominator, axis=1)
                    row.update({"statistic": statistic, "p_value": float((1 + (null_statistics >= statistic).sum()) / (len(values) + 1)),
                                "bootstrap_draws": len(values), "status": "ok"})
                    low, high = 2 * estimate - np.quantile(values, [.975, .025], axis=0)
                rows.append(row)
                for k, state_index in enumerate(comparisons):
                    contrasts.append({"stage": stage, "factor": factor, "horizon_seconds": horizon,
                                      "block_setting": str(block) + "_days", "state": STATES[state_index],
                                      "reference_state": STATES[reference], "state_slope": slopes[j, state_index],
                                      "reference_slope": slopes[j, reference], "slope_difference": estimate[k],
                                      "ci95_low": low[k], "ci95_high": high[k], "status": row["status"],
                                      "interpretation": "pointwise descriptive contrast; omnibus inference is separate"})
    inference = holm_adjust(pd.DataFrame(rows)) if rows else pd.DataFrame()
    return {"flow_interaction_daily": daily, "flow_interaction_inference": inference,
            "flow_interaction_contrasts": pd.DataFrame(contrasts)}


def flow_research(features, second_targets, states, folds, settings, frozen_models=None):
    """Run the frozen factor family and keep all results, including unsupported effects."""
    horizons = settings.get("flow_horizons_seconds", [5, 15, 30, 60, 300])
    samples, audit = build_flow_samples(features, second_targets, states, folds, settings, frozen_models)
    metrics, quantiles, daily = flow_tables(samples, folds, horizons)
    inference = flow_inference(daily, folds, horizons, settings)
    economics, ledger = flow_economics(samples, folds, settings)
    decay = metrics.loc[metrics["state"] == "All"].copy() if len(metrics) else pd.DataFrame()
    if len(decay) and len(inference):
        primary = str(settings.get("block_days", [7, 28])[0]) + "_days"
        intervals = inference.loc[(inference["state"] == "All") & (inference["block_setting"] == primary)]
        fields = ["stage", "factor", "horizon_seconds", "ci95_low", "ci95_high", "p_holm",
                  "supported_at_both_block_lengths", "status"]
        decay = decay.merge(intervals[fields], on=["stage", "factor", "horizon_seconds"], how="left")
    tables = {"flow_metrics": metrics, "flow_quantiles": quantiles, "flow_daily": daily,
              "flow_inference": inference, "flow_decay": decay, "flow_fit_audit": audit,
              "flow_economic_sensitivity": economics, "flow_trade_ledger": ledger}
    tables.update(flow_control_tables(samples, folds, settings))
    tables.update(matched_flow_tables(samples, folds, settings))
    tables.update(interaction_tables(samples, folds, settings))
    return tables
