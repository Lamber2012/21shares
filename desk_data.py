"""Build causal minute features and forward labels for the trading-desk study."""

import hashlib
import logging

import numpy as np
import pandas as pd

from analysis import aggregate_day, minute_features, second_returns
from download import day_windows, iso, manifest_path, partition_path, read_partition


def decision_times(frame, step_minutes):
    """Use completed full minutes on a fixed UTC decision grid."""
    if step_minutes < 1 or 60 % step_minutes:
        raise ValueError("decision_step_minutes must be a positive divisor of 60.")
    times = pd.DatetimeIndex(frame["open_time"])
    counts = pd.Series(1, index=times.floor("min")).groupby(level=0).sum()
    ready = pd.DatetimeIndex(counts.index[counts == 60]) + pd.Timedelta(minutes=1)
    ready = ready[ready.minute % step_minutes == 0]
    return ready.rename("ready_at")


def second_target_table(frame, ready, settings):
    """Measure later prices and delayed open-price proxies without crossing gaps."""
    ready = pd.DatetimeIndex(ready).rename("ready_at")
    result = pd.DataFrame(index=ready)
    horizons = settings.get("flow_horizons_seconds", [5, 15, 30, 60, 300])
    delays = settings.get("delays_seconds", [1, 5, 15, 30, 60])
    economic_horizon = settings.get("economic_horizon_seconds", 60)
    if not horizons or any(int(h) != h or h < 1 for h in horizons):
        raise ValueError("Flow horizons must be positive whole seconds.")
    if not delays or any(int(d) != d or d < 1 for d in delays):
        raise ValueError("Execution delays must be positive whole seconds.")
    if int(economic_horizon) != economic_horizon or economic_horizon < 1:
        raise ValueError("The economic horizon must be positive whole seconds.")
    columns = ["flow_return_" + str(h) + "s" for h in horizons]
    columns += ["execution_return_" + str(economic_horizon) + "s_delay_" + str(d) + "s" for d in delays]
    for name in columns:
        result[name] = np.nan
    if frame.empty or len(ready) == 0:
        return result

    times = pd.DatetimeIndex(frame["open_time"]).as_unit("ns").asi8
    if np.any(np.diff(times) <= 0):
        raise ValueError("Second records must be sorted and unique.")
    clock = ready.as_unit("ns").asi8
    gap_count = np.r_[0, np.cumsum(np.diff(times) != 1_000_000_000)]
    reference = clock - 1_000_000_000
    ref_pos = np.searchsorted(times, reference)
    safe_ref = np.minimum(ref_pos, len(times) - 1)
    known_reference = (ref_pos < len(times)) & (times[safe_ref] == reference)
    close = frame["close"].to_numpy(dtype=float)
    open_price = frame["open"].to_numpy(dtype=float)

    for horizon in horizons:
        endpoint = clock + (horizon - 1) * 1_000_000_000
        end_pos = np.searchsorted(times, endpoint)
        safe_end = np.minimum(end_pos, len(times) - 1)
        valid = known_reference & (end_pos < len(times)) & (times[safe_end] == endpoint)
        valid &= gap_count[safe_end] == gap_count[safe_ref]
        values = np.log(close[safe_end] / close[safe_ref]) * 10000
        result["flow_return_" + str(horizon) + "s"] = np.where(valid, values, np.nan)

    for delay in delays:
        entry_time = clock + delay * 1_000_000_000
        exit_time = entry_time + economic_horizon * 1_000_000_000
        entry_pos = np.searchsorted(times, entry_time)
        exit_pos = np.searchsorted(times, exit_time)
        safe_entry = np.minimum(entry_pos, len(times) - 1)
        safe_exit = np.minimum(exit_pos, len(times) - 1)
        valid = known_reference & (entry_pos < len(times)) & (exit_pos < len(times))
        valid &= (times[safe_entry] == entry_time) & (times[safe_exit] == exit_time)
        # A gap during the delay also makes the price comparison unusable.
        valid &= gap_count[safe_exit] == gap_count[safe_ref]
        values = (open_price[safe_exit] / open_price[safe_entry] - 1) * 10000
        name = "execution_return_" + str(economic_horizon) + "s_delay_" + str(delay) + "s"
        result[name] = np.where(valid, values, np.nan)
    return result


def load_desk_data(config, settings, cache_dir=None, initial_tail=None):
    """Read audited days once and carry a short tail across UTC midnight."""
    windows = day_windows(config)
    minute_parts = []
    target_parts = []
    tail = pd.DataFrame()
    previous_time = None
    previous_close = None
    processed_before = pd.Timestamp(config["start"])
    context_rows = 0
    context_end = None
    if initial_tail is not None and not initial_tail.empty:
        tail = initial_tail.sort_values("open_time").copy()
        if tail["open_time"].duplicated().any() or (tail["open_time"] >= processed_before).any():
            raise ValueError("Boundary context must contain unique historical seconds before the new sample.")
        previous_time = tail["open_time"].iloc[-1]
        previous_close = tail["close"].iloc[-1]
        context_rows = len(tail)
        context_end = iso(previous_time)
    step = settings.get("decision_step_minutes", 5)
    flow_horizons = settings.get("flow_horizons_seconds", [5, 15, 30, 60, 300])
    delays = settings.get("delays_seconds", [1, 5, 15, 30, 60])
    economic_horizon = settings.get("economic_horizon_seconds", 60)
    lookahead = max(max(flow_horizons) - 1, max(delays) + economic_horizon)
    rows = 0
    receipts = hashlib.sha256()

    for i, window in enumerate(windows):
        frame = read_partition(partition_path(config, window))
        rows += len(frame)
        receipt = manifest_path(config, window)
        if not receipt.exists():
            raise ValueError("Run the source audit before loading desk data.")
        receipts.update(window["key"].encode("ascii"))
        receipts.update(receipt.read_bytes())
        if not frame.empty:
            returns = second_returns(frame, previous_time, previous_close)
            minute, _, _ = aggregate_day(frame, window, returns)
            minute_parts.append(minute)
            previous_time = frame["open_time"].iloc[-1]
            previous_close = frame["close"].iloc[-1]
        else:
            previous_time = None
            previous_close = None

        combined = frame
        if not tail.empty:
            combined = pd.concat([tail, frame], ignore_index=True)
        if not combined.empty:
            ready = decision_times(combined, step)
            cutoff = pd.Timestamp(window["end"]) - pd.Timedelta(seconds=lookahead)
            selected = ready[(ready >= processed_before) & (ready < cutoff)]
            target_parts.append(second_target_table(combined, selected, settings))
            # This includes the full minute immediately before the pending decisions.
            tail_start = cutoff - pd.Timedelta(minutes=1)
            tail = combined.loc[combined["open_time"] >= tail_start].copy()
            processed_before = cutoff
        if (i + 1) % 100 == 0 or i + 1 == len(windows):
            logging.info("Desk aggregation: %s / %s daily partitions", i + 1, len(windows))

    if not minute_parts:
        raise ValueError("No observed records are available for the desk study.")
    if not tail.empty:
        ready = decision_times(tail, step)
        selected = ready[ready >= processed_before]
        target_parts.append(second_target_table(tail, selected, settings))
    minute = minute_features(pd.concat(minute_parts))
    second_targets = pd.concat(target_parts).sort_index()
    if not second_targets.index.is_unique:
        raise ValueError("A decision was processed more than once.")
    provenance = {
        "source": "Audited Binance Spot BTCUSDT one-second Parquet partitions",
        "start": iso(config["start"]),
        "end_exclusive": iso(config["end"]),
        "source_partitions": len(windows),
        "observed_seconds": rows,
        "minute_rows": len(minute),
        "decision_rows": len(second_targets),
        "receipt_sha256": receipts.hexdigest(),
        "decision_step_minutes": step,
        "cache_reused": False,
        "boundary_context_rows": context_rows,
        "boundary_context_last_second": context_end,
        "raw_data_changed": False,
        "execution_price": "Delayed second open, used only as a hypothetical price proxy",
    }
    return minute, second_targets, provenance


def add_desk_features(minute):
    """Use completed minutes and restart rolling estimates after each gap."""
    result = minute_features(minute)
    full = result["n"] == 60
    sources = {
        "turnover": result["quote_volume"].where(full),
        "trades": result["trade_count"].where(full),
        "variance": result["rv2"].where(full & (result["valid_returns"] == 60)),
    }
    for size in [5, 30, 120]:
        same_block = result["block"] == result["block"].shift(size - 1)
        for name, values in sources.items():
            result[name + "_" + str(size)] = values.rolling(size, min_periods=size).mean().where(same_block)
    for size in [15, 60]:
        same_block = result["block"] == result["block"].shift(size - 1)
        result["turnover_" + str(size)] = sources["turnover"].rolling(size, min_periods=size).mean().where(same_block)
    result["variance_ewma"] = np.nan
    result["turnover_ewma"] = np.nan
    result["flow_persistent"] = np.nan
    for _, group in result.groupby("block", sort=False):
        variance = group["rv2"].where((group["n"] == 60) & (group["valid_returns"] == 60))
        result.loc[group.index, "variance_ewma"] = variance.ewm(halflife=30, adjust=False, min_periods=5).mean()
        turnover = group["quote_volume"].where(group["n"] == 60)
        result.loc[group.index, "turnover_ewma"] = turnover.ewm(halflife=30, adjust=False, min_periods=5).mean()
        flow = group["imbalance"].ewm(halflife=5, adjust=False, min_periods=5).mean()
        result.loc[group.index, "flow_persistent"] = flow.where(group["imbalance"].notna())
    same_block = result["block"] == result["block"].shift(5)
    adjacent = result.index.to_series().diff(5) == pd.Timedelta(minutes=5)
    result["momentum_5"] = (np.log(result["close"] / result["close"].shift(5)) * 10000).where(full & same_block & adjacent)
    result["variance_ewma"] = result["variance_ewma"].where(full)
    result["turnover_ewma"] = result["turnover_ewma"].where(full)
    return result


def valid_horizon(minute, horizon):
    """Require a full current minute and every future minute through the deadline."""
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("The horizon must be a positive whole number of minutes.")
    same_block = minute["block"] == minute["block"].shift(-horizon)
    adjacent = minute.index.to_series().shift(-horizon) - minute.index.to_series() == pd.Timedelta(minutes=horizon)
    return (minute["n"] == 60) & (minute["n"].shift(-horizon) == 60) & same_block & adjacent


def make_targets(minute, horizon):
    """Label future turnover and waiting risk after the completed decision minute."""
    valid = valid_horizon(minute, horizon)
    quote = minute["quote_volume"].rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    variance = minute["rv2"].rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    returns = minute["valid_returns"].rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    high = minute["high"].rolling(horizon, min_periods=horizon).max().shift(-horizon)
    low = minute["low"].rolling(horizon, min_periods=horizon).min().shift(-horizon)
    result = pd.DataFrame(index=minute.index)
    result["turnover_usdt"] = quote.where(valid)
    result["variance_bps2"] = (variance * 1e8).where(valid & (returns == 60 * horizon))
    result["abs_return_bps"] = (np.log(minute["close"].shift(-horizon) / minute["close"]).abs() * 10000).where(valid)
    # Rising prices hurt a buyer who is still waiting; falling prices hurt a seller.
    result["buy_mae_bps"] = ((high / minute["close"] - 1).clip(lower=0) * 10000).where(valid)
    result["sell_mae_bps"] = ((1 - low / minute["close"]).clip(lower=0) * 10000).where(valid)
    result.index = (minute.index + pd.Timedelta(minutes=1)).rename("ready_at")
    result["target_end"] = result.index + pd.Timedelta(minutes=horizon)
    result["valid_window"] = valid.to_numpy()
    return result


def completion_times(minute, anchor_ready_index, required_turnover_array, horizon):
    """Keep valid unfinished orders as infinity; missing future windows stay undefined."""
    ready = pd.DatetimeIndex(anchor_ready_index).rename("ready_at")
    needed = np.asarray(required_turnover_array, dtype=float)
    if needed.ndim == 0:
        needed = np.full(len(ready), float(needed))
    if needed.shape != (len(ready),) or not np.isfinite(needed).all() or (needed < 0).any():
        raise ValueError("Required turnover must be a nonnegative value for each decision.")
    result = np.full(len(ready), np.nan)
    positions = minute.index.get_indexer(ready - pd.Timedelta(minutes=1))
    safe = np.maximum(positions, 0)
    valid = (positions >= 0) & valid_horizon(minute, horizon).to_numpy()[safe]
    prefix = np.r_[0.0, np.cumsum(minute["quote_volume"].to_numpy(dtype=float))]
    target = prefix[safe + 1] + needed
    hit = np.searchsorted(prefix, target, side="left")
    elapsed = hit - (safe + 1)
    elapsed = np.where(needed == 0, 0, elapsed)
    result[valid] = np.where(elapsed[valid] <= horizon, elapsed[valid], np.inf)
    return pd.Series(result, index=ready, name="completion_minutes")
