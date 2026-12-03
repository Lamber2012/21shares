"""Test fixed daily momentum rules and controls on spot BTC price proxies."""

import numpy as np
import pandas as pd

from desk_flow import paired_mean_tests, stage_ranges


STRATEGIES = ["momentum", "reversal", "buy_hold", "calibrated_exposure"]


def daily_momentum_inputs(minute, settings):
    """Use only completed UTC days for signals and one-minute-delayed opening prices."""
    if minute.empty or not minute.index.is_unique or minute.index.tz is None:
        raise ValueError("Momentum inputs need unique UTC minute timestamps.")
    frame = minute[["open", "close", "n"]].sort_index().copy()
    frame.index = frame.index.tz_convert("UTC")
    lookbacks = settings.get("momentum_lookbacks_days", [1, 7, 28])
    if lookbacks != [1, 7, 28] or settings.get("momentum_execution_minute", 1) != 1:
        raise ValueError("Use the fixed daily lookbacks and one-minute execution delay.")
    dates = pd.date_range(frame.index.min().normalize(), frame.index.max().normalize(), freq="D")
    daily = frame.groupby(frame.index.normalize()).agg(close=("close", "last"), minutes=("n", "size"), seconds=("n", "sum"))
    daily["full_minutes"] = frame["n"].eq(60).groupby(frame.index.normalize()).sum()
    daily = daily.reindex(dates)
    full = (daily["minutes"] == 1440) & (daily["full_minutes"] == 1440)
    prices = daily["close"].where(full)
    result = pd.DataFrame(index=dates)
    for lookback in lookbacks:
        # A signal at midnight uses the close immediately before that midnight.
        continuous = full.astype(int).rolling(lookback + 1, min_periods=lookback + 1).sum().shift(1) == lookback + 1
        result["signal_" + str(lookback)] = np.log(prices.shift(1) / prices.shift(lookback + 1)).where(continuous)
    result["entry_time"] = dates + pd.Timedelta(minutes=1)
    result["exit_time"] = dates + pd.Timedelta(days=1, minutes=1)
    result["entry_price"] = frame["open"].reindex(pd.DatetimeIndex(result["entry_time"])).to_numpy()
    result["exit_price"] = frame["open"].reindex(pd.DatetimeIndex(result["exit_time"])).to_numpy()
    # Require each held minute and the endpoint minute to be observed in full.
    positions = frame.index.get_indexer(pd.DatetimeIndex(result["entry_time"]))
    exits = frame.index.get_indexer(pd.DatetimeIndex(result["exit_time"]))
    safe_start, safe_end = np.maximum(positions, 0), np.maximum(exits, 0)
    bad = (frame["n"].to_numpy() != 60).astype(int)
    prefix = np.r_[0, np.cumsum(bad)]
    valid = (positions >= 0) & (exits >= 0) & (exits - positions == 1440)
    valid &= prefix[safe_end + 1] - prefix[safe_start] == 0
    valid &= np.isfinite(result[["entry_price", "exit_price"]]).all(axis=1).to_numpy()
    valid &= (result["entry_price"].to_numpy() > 0) & (result["exit_price"].to_numpy() > 0)
    result["market_return"] = (result["exit_price"] / result["entry_price"] - 1).where(valid)
    result["valid_holding_interval"] = valid
    result.index.name = "decision_at"
    return result


def momentum_history_rows(inputs, fold, settings):
    """Count past calibration signals without using their future holding returns."""
    names = ["signal_" + str(window) for window in settings.get("momentum_lookbacks_days", [1, 7, 28])]
    valid = np.isfinite(inputs[names]).all(axis=1)
    valid &= (inputs.index >= pd.Timestamp(fold["cal_start"])) & (inputs.index < pd.Timestamp(fold["cal_end"]))
    return inputs.loc[valid]


def fit_momentum_bundle(minute, fold, settings):
    """Freeze the control's long fraction from past calibration decisions only."""
    if not pd.Timestamp(fold["cal_start"]) < pd.Timestamp(fold["cal_end"]) <= pd.Timestamp(fold["test_start"]):
        raise ValueError("Momentum calibration must finish before evaluation.")
    inputs = daily_momentum_inputs(minute, settings)
    history = momentum_history_rows(inputs, fold, settings)
    bundle = {"status": "ok" if len(history) else "insufficient_history",
              "calibration_start": pd.Timestamp(fold["cal_start"]).isoformat(),
              "calibration_end": pd.Timestamp(fold["cal_end"]).isoformat(),
              "calibration_last_decision_at": history.index.max().isoformat() if len(history) else None,
              "execution_minute": 1, "lookbacks_days": settings.get("momentum_lookbacks_days", [1, 7, 28]),
              "exposure_by_lookback": {}}
    for window in bundle["lookbacks_days"]:
        bundle["exposure_by_lookback"][str(window)] = {
            "long_fraction": float((history["signal_" + str(window)] > 0).mean()) if len(history) else None,
            "calibration_decisions": len(history)}
    return bundle


def build_momentum_samples(minute, folds, settings, frozen_models=None):
    """Assign each daily decision to its entry fold and preserve adjacent test months."""
    inputs = daily_momentum_inputs(minute, settings)
    lookbacks = settings.get("momentum_lookbacks_days", [1, 7, 28])
    signal_names = ["signal_" + str(window) for window in lookbacks]
    parts, audits = [], []
    ordered = sorted(folds, key=lambda item: pd.Timestamp(item["test_start"]))
    for i, fold in enumerate(ordered):
        left, right = pd.Timestamp(fold["test_start"]), pd.Timestamp(fold["test_end"])
        if i and left < pd.Timestamp(ordered[i - 1]["test_end"]):
            raise ValueError("Momentum evaluation folds must not overlap.")
        # Crossing into an adjacent evaluation month does not use a new fitting label.
        segment_end = right
        for next_fold in ordered[i + 1:]:
            if pd.Timestamp(next_fold["test_start"]) != segment_end:
                break
            segment_end = pd.Timestamp(next_fold["test_end"])
        key = fold["fold"]
        if frozen_models is None:
            history = momentum_history_rows(inputs, fold, settings)
            bundle = {"status": "ok" if len(history) else "insufficient_history",
                      "calibration_start": pd.Timestamp(fold["cal_start"]).isoformat(),
                      "calibration_end": pd.Timestamp(fold["cal_end"]).isoformat(),
                      "calibration_last_decision_at": history.index.max().isoformat() if len(history) else None,
                      "lookbacks_days": lookbacks, "execution_minute": 1,
                      "exposure_by_lookback": {str(window): {"long_fraction": float((history["signal_" + str(window)] > 0).mean()) if len(history) else None,
                                                            "calibration_decisions": len(history)} for window in lookbacks}}
        else:
            if key not in frozen_models:
                raise ValueError("Missing frozen momentum exposure for " + str(key))
            bundle = frozen_models[key]
        if bundle["lookbacks_days"] != lookbacks or bundle["execution_minute"] != 1:
            raise ValueError("Frozen momentum settings differ from this evaluation.")
        if pd.Timestamp(bundle["calibration_end"]) > left:
            raise ValueError("Frozen momentum calibration extends into evaluation.")
        valid = np.isfinite(inputs[signal_names]).all(axis=1) & inputs["valid_holding_interval"]
        valid &= (inputs.index >= left) & (inputs.index < right)
        valid &= inputs["exit_time"] < segment_end
        part = inputs.loc[valid].copy()
        for window in lookbacks:
            control = bundle["exposure_by_lookback"][str(window)]
            audits.append({"fold": key, "lookback_days": window, "calibration_start": bundle["calibration_start"],
                           "calibration_end": bundle["calibration_end"], "calibration_last_decision_at": bundle["calibration_last_decision_at"],
                           "calibration_decisions": control["calibration_decisions"], "long_fraction": control["long_fraction"],
                           "evaluation_decisions": len(part), "parameter_source": "historical_fit" if frozen_models is None else "frozen_bundle",
                           "status": bundle["status"]})
            part["exposure_" + str(window)] = control["long_fraction"]
        if bundle["status"] == "ok":
            part["fold"] = key
            parts.append(part)
    samples = pd.concat(parts).sort_index() if parts else inputs.iloc[:0].copy()
    if not samples.index.is_unique:
        raise ValueError("Momentum decisions were repeated.")
    return samples, pd.DataFrame(audits)


def rebalance_cost(previous_weight, target_weight, one_way_cost):
    """Solve the proportional fee needed to reach the post-fee target allocation."""
    if target_weight >= previous_weight:
        turnover = (target_weight - previous_weight) / (1 + one_way_cost * target_weight)
    else:
        turnover = (previous_weight - target_weight) / (1 - one_way_cost * target_weight)
    return turnover, 1 - one_way_cost * turnover


def portfolio_ledger(samples, lookback, strategy, roundtrip_cost_bps):
    """Mark wealth daily and charge fees only for actual allocation changes."""
    if strategy not in STRATEGIES or roundtrip_cost_bps < 0:
        raise ValueError("Use the fixed strategies and nonnegative costs.")
    fee = roundtrip_cost_bps / 20000
    if fee >= 1:
        raise ValueError("The assumed one-way transaction cost must be below 100 percent.")
    rows = []
    wealth, previous_weight = 1.0, 0.0
    for i, (time, row) in enumerate(samples.iterrows()):
        signal = row["signal_" + str(lookback)]
        if strategy == "momentum":
            target = float(signal > 0)
        elif strategy == "reversal":
            target = float(signal < 0)
        elif strategy == "buy_hold":
            target = 1.0
        else:
            target = float(row["exposure_" + str(lookback)])
        if not np.isfinite(target) or target < 0 or target > 1:
            raise ValueError("BTC/cash weights must be between zero and one.")
        start = i == 0 or time - samples.index[i - 1] != pd.Timedelta(days=1)
        end = i == len(samples) - 1 or samples.index[i + 1] - time != pd.Timedelta(days=1)
        if start:
            previous_weight = 0.0
        turnover, cost_factor = rebalance_cost(previous_weight, target, fee)
        gross = target * row["market_return"]
        marked_weight = target * (1 + row["market_return"]) / (1 + gross)
        terminal_turnover = marked_weight if end else 0.0
        terminal_factor = 1 - fee * terminal_turnover
        net = cost_factor * (1 + gross) * terminal_factor - 1
        next_wealth = wealth * (1 + net)
        entries = int(previous_weight <= 1e-12 and target > 1e-12)
        exits = int(previous_weight > 1e-12 and target <= 1e-12) + int(end and target > 1e-12)
        rows.append({"decision_at": time, "entry_time": row["entry_time"], "exit_time": row["exit_time"],
                     "fold": row["fold"], "lookback_days": lookback, "strategy": strategy,
                     "roundtrip_cost_bps": roundtrip_cost_bps, "signal_log_return": signal,
                     "market_return": row["market_return"], "position_weight": target, "weight_before_trade": previous_weight,
                     "gross_return": gross, "net_return": net, "trade_notional_fraction": turnover,
                     "terminal_notional_fraction": terminal_turnover, "turnover_multiple": turnover + terminal_turnover,
                     "one_way_trades": int(turnover > 1e-12) + int(terminal_turnover > 1e-12),
                     "position_entries": entries, "position_exits": exits,
                     "wealth_start": wealth, "wealth_end": next_wealth, "segment_start": start, "segment_end": end})
        wealth, previous_weight = next_wealth, 0.0 if end else marked_weight
    return pd.DataFrame(rows)


def momentum_metrics(ledger, folds):
    """Attribute yearly results to entry dates without resetting trades or fees."""
    rows = []
    if ledger.empty:
        return pd.DataFrame()
    keys = ["lookback_days", "strategy", "roundtrip_cost_bps"]
    for stage, left, right in stage_ranges(folds):
        selected = ledger[(ledger["decision_at"] >= left) & (ledger["decision_at"] < right)]
        for values, group in selected.groupby(keys):
            group = group.sort_values("decision_at")
            returns = group["net_return"].to_numpy()
            equity = np.r_[1.0, np.cumprod(1 + returns)]
            peaks = np.maximum.accumulate(equity)
            standard_deviation = returns.std(ddof=1) if len(returns) > 1 else np.nan
            sharpe = np.sqrt(365) * returns.mean() / standard_deviation if standard_deviation > 0 else np.nan
            row = dict(zip(keys, values))
            row.update({"stage": stage, "daily_intervals": len(group), "calendar_days": (right - left).total_seconds() / 86400,
                        "total_return_pct": 100 * (equity[-1] - 1),
                        "gross_compounded_return_pct": 100 * (np.prod(1 + group["gross_return"].to_numpy()) - 1),
                        "max_drawdown_pct": 100 * np.max(1 - equity / peaks),
                        "annualized_sharpe_365": sharpe, "average_exposure": float(group["position_weight"].mean()),
                        "one_way_trades": int(group["one_way_trades"].sum()),
                        "position_entries": int(group["position_entries"].sum()), "position_exits": int(group["position_exits"].sum()),
                        "turnover_multiple": float(group["turnover_multiple"].sum()),
                        "mean_daily_net_bps": float(10000 * returns.mean()),
                        "first_entry_time": group["entry_time"].min(), "last_exit_time": group["exit_time"].max(),
                        "interpretation": "compounded spot price-proxy portfolio; zero cash yield; no leverage; yearly attribution uses entry date"})
            rows.append(row)
    return pd.DataFrame(rows)


def momentum_comparisons(ledger, folds, settings):
    """Test all nine planned daily-return comparisons at the fixed primary cost."""
    primary_cost = settings.get("momentum_primary_cost_bps", 2)
    lookbacks = settings.get("momentum_lookbacks_days", [1, 7, 28])
    benchmarks = ["buy_hold", "reversal", "calibrated_exposure"]
    parts, tests = [], []
    for window in lookbacks:
        for benchmark in benchmarks:
            test_id = "momentum_" + str(window) + "d_vs_" + benchmark
            tests.append(test_id)
            if ledger.empty:
                continue
            selected = ledger[(ledger["lookback_days"] == window) & (ledger["roundtrip_cost_bps"] == primary_cost)]
            pivot = selected.pivot(index="decision_at", columns="strategy", values="net_return")
            if "momentum" not in pivot or benchmark not in pivot:
                continue
            difference = 10000 * (pivot["momentum"] - pivot[benchmark])
            valid = np.isfinite(difference)
            daily = pd.DataFrame({"date": difference.index[valid].normalize(), "pairs": 1,
                                  "sum_difference": difference.loc[valid].to_numpy(), "test_id": test_id})
            parts.append(daily)
    daily = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "pairs", "sum_difference", "test_id"])
    inference = paired_mean_tests(daily, folds, tests, settings, "basis points per evaluated day", "higher net daily return for momentum")
    return daily, inference


def momentum_research(minute, folds, settings, frozen_models=None):
    """Evaluate fixed momentum rules and all controls without choosing a winning window."""
    samples, audit = build_momentum_samples(minute, folds, settings, frozen_models)
    costs = settings.get("round_trip_costs_bps", [0, 1, 2, 5, 10])
    if settings.get("momentum_primary_cost_bps", 2) not in costs:
        raise ValueError("The primary cost must be one of the reported cost scenarios.")
    parts = []
    for window in settings.get("momentum_lookbacks_days", [1, 7, 28]):
        for strategy in STRATEGIES:
            for cost in costs:
                part = portfolio_ledger(samples, window, strategy, cost)
                if len(part):
                    parts.append(part)
    ledger = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    metrics = momentum_metrics(ledger, folds)
    daily, inference = momentum_comparisons(ledger, folds, settings)
    fields = ["exit_time", "lookback_days", "strategy", "roundtrip_cost_bps", "wealth_end"]
    equity = ledger[fields].copy() if len(ledger) else pd.DataFrame(columns=fields)
    return {"momentum_metrics": metrics, "momentum_daily_ledger": ledger, "momentum_equity": equity,
            "momentum_fit_audit": audit, "momentum_paired_daily": daily, "momentum_inference": inference}
