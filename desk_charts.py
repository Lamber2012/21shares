"""Draw the trading-desk findings and their validation checks."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np


COLORS = {"seasonal": "#7c8995", "seasonal_recent": "#087f8c", "ewma": "#b87932",
          "har": "#5173ac", "har_activity": "#a95335", "persistence": "#8270a0",
          "turnover_ewma": "#b87932", "seasonal_activity": "#a95335"}
LABELS = {"seasonal": "Seasonal", "seasonal_recent": "Seasonal + recent activity",
          "ewma": "EWMA", "har": "HAR-style", "har_activity": "HAR-style + activity",
          "persistence": "Persistence", "turnover_ewma": "Turnover EWMA",
          "seasonal_activity": "Seasonal + activity"}
STATES = ["High capacity / Low risk", "High capacity / High risk",
          "Low capacity / Low risk", "Low capacity / High risk"]


def select_rows(table, horizon=None, target=None):
    """Use pooled historical evaluation rows for the main figures."""
    selected = table.loc[table["stage"].astype(str) == "All"].copy()
    if horizon is not None:
        selected = selected.loc[selected["horizon_minutes"] == horizon]
    if target is not None:
        selected = selected.loc[selected["target"] == target]
    return selected


def money_label(value):
    """Keep large USDT values readable on axes and cards."""
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:g}m"
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def interval_label(row, low, high, scale=1, decimals=1):
    """Show an interval only when the inference table contains finite bounds."""
    left, right = row.get(low, np.nan), row.get(high, np.nan)
    if np.isfinite(left) and np.isfinite(right):
        return f" [{left * scale:.{decimals}f}, {right * scale:.{decimals}f}]"
    return ""


def finish_figure(fig, path, title, subtitle, period, note):
    """Leave space for the study period and the meaning of each figure."""
    fig.suptitle(title, x=.06, y=.985, ha="left", fontsize=17, fontweight="bold", color="#183443")
    fig.text(.06, .935, subtitle, fontsize=10, color="#405667")
    fig.text(.06, .046, period, fontsize=8.5, color="#526474")
    fig.text(.06, .020, note, fontsize=8.5, color="#526474")
    fig.tight_layout(rect=[.025, .075, .99, .91])
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def reference_line(ax, maximum=1, logarithmic=False, minimum=0):
    """Mark perfect calibration without extending through zero on log axes."""
    ax.plot([minimum, maximum], [minimum, maximum], "--", color="#a3adb5", linewidth=1, zorder=0)
    if logarithmic:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.grid(alpha=.18)


def draw_completion(table, output, period, settings):
    """Compare observed turnover-threshold completion across order sizes and deadlines."""
    data = select_rows(table)
    horizons = settings["horizons_minutes"]
    orders = settings["order_notionals_usdt"]
    rates = settings["participation_rates"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    for ax, rate in zip(axes.ravel(), rates):
        part = data.loc[np.isclose(data["participation_rate"], rate)]
        matrix = part.pivot(index="order_notional_usdt", columns="horizon_minutes", values="completion_rate").reindex(index=orders, columns=horizons)
        ax.imshow(100 * matrix.to_numpy(), vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
        ax.set_title(f"Participation cap: {rate:.0%}", loc="left", fontweight="bold")
        labels = []
        for horizon in horizons:
            count = part.loc[part["horizon_minutes"] == horizon, "samples"].max()
            labels.append(f"{horizon} min\nn={int(count):,}" if np.isfinite(count) else f"{horizon} min")
        ax.set_xticks(range(len(horizons)), labels, fontsize=9)
        ax.set_yticks(range(len(orders)), [money_label(n) for n in orders])
        ax.set_ylabel("Order notional (USDT)")
        for row, order in enumerate(orders):
            for col, horizon in enumerate(horizons):
                match = part.loc[(part["order_notional_usdt"] == order) & (part["horizon_minutes"] == horizon)]
                if len(match) == 0:
                    continue
                item = match.iloc[0]
                value = item["completion_rate"]
                if not np.isfinite(value):
                    continue
                color = "white" if value > .55 else "#173346"
                interval = interval_label(item, "completion_ci95_low", "completion_ci95_high", 100, 2)
                ax.text(col, row, f"{value:.2%}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
                if interval:
                    ax.text(col, row + .27, interval.strip(), ha="center", va="center", color=color, fontsize=8)
    finish_figure(fig, output / "01_completion_heatmap.png", "Historical order completion by turnover threshold",
                  "Observed outcomes; unfinished orders remain in the denominator. Brackets: 95% intervals, in percent (%).",
                  period, "Historical trading-capacity proxy; no guaranteed execution. Intervals use 28-day calendar blocks.")


def draw_capacity(tables, output, period, settings):
    """Compare turnover forecasts and the primary order's completion probabilities."""
    horizon = settings["primary_horizon_minutes"]
    volume = select_rows(tables["forecast_calibration"], horizon, "turnover_usdt")
    probability = select_rows(tables["probability_calibration"], horizon, "completion")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8))
    maximum = 0.0
    for model in ["seasonal", settings["capacity_state_model"]]:
        group = volume.loc[volume["model"] == model].sort_values("predicted")
        if group.empty:
            continue
        count = int(group["samples"].sum())
        x, y = group["predicted"] / 1e6, group["actual"] / 1e6
        maximum = max(maximum, x.max(), y.max())
        axes[0].plot(x, y, "o-", color=COLORS[model], label=f"{LABELS[model]} (n={count:,})")
        group = probability.loc[probability["model"] == model].sort_values("predicted")
        axes[1].plot(100 * group["predicted"], 100 * group["actual"], "o-", color=COLORS[model], label=LABELS[model])
    reference_line(axes[0], max(maximum * 1.05, 1))
    axes[0].set(xlabel="Predicted turnover (USDT million)", ylabel="Observed turnover (USDT million)", title="Future turnover: calibration-bin means")
    axes[0].legend(frameon=False, fontsize=9)
    reference_line(axes[1], 100)
    axes[1].set(xlim=(-2, 102), ylim=(-2, 102), xlabel="Predicted completion probability (%)", ylabel="Observed completion rate (%)", title="Completion probability: calibration-bin means")
    axes[1].legend(frameon=False, fontsize=9)
    order = money_label(settings["primary_order_notional_usdt"])
    rate = settings["primary_participation_rate"]
    finish_figure(fig, output / "02_capacity_calibration.png", "Does current information improve capacity forecasts?",
                  f"{horizon}-minute horizon | Completion scenario: {order} USDT order, {rate:.0%} participation cap | Forecasts formed before each outcome",
                  period, "Retrospective monthly walk-forward evaluation. Dashed lines indicate perfect calibration.")


def draw_frontier(table, output, period, settings):
    """Show the observed activity and waiting-risk trade-off across UTC hours."""
    horizon = settings["primary_horizon_minutes"]
    data = select_rows(table, horizon).sort_values("hour_utc")
    fig, ax = plt.subplots(figsize=(12.5, 7))
    size = 45 + 120 * data["samples"] / max(data["samples"].max(), 1)
    points = ax.scatter(data["turnover_usdt_mean"] / 1e6, data["buy_mae_bps_p95"], c=data["hour_utc"],
                        s=size, cmap="viridis", norm=Normalize(0, 23), edgecolors="white", linewidth=.7)
    for row in data.itertuples(index=False):
        if row.hour_utc in [0, 6, 12, 14, 15, 18, 23]:
            ax.annotate(f"{int(row.hour_utc):02d}:00", (row.turnover_usdt_mean / 1e6, row.buy_mae_bps_p95),
                        xytext=(7, 7 if row.hour_utc % 2 == 0 else -12), textcoords="offset points", fontsize=9)
    colorbar = fig.colorbar(points, ax=ax, pad=.025, fraction=.035)
    colorbar.set_label("UTC hour of decision")
    colorbar.set_ticks([0, 6, 12, 18, 23])
    ax.set_xlabel("Mean observed future turnover (USDT million)")
    ax.set_ylabel("95th percentile of buyer waiting MAE (bp)")
    ax.grid(alpha=.18)
    count = int(data["samples"].sum())
    finish_figure(fig, output / "03_capacity_risk_frontier.png", "Trading activity and short-horizon waiting risk",
                  f"Observed {horizon}-minute outcomes by UTC decision hour | n={count:,} decisions | Marker area reflects sample count",
                  period, "Descriptive capacity-risk comparison. Buyer MAE measures the largest future price rise; this is not an optimal execution frontier.")


def draw_states(table, output, period, settings):
    """Put realised outcomes in four states defined by historical forecasts."""
    horizon = settings["primary_horizon_minutes"]
    data = select_rows(table, horizon)
    colors = ["#e5f2ee", "#fbefe1", "#eaf0f6", "#f7e8e7"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.7))
    for ax, state, color in zip(axes.ravel(), STATES, colors):
        ax.set_axis_off()
        ax.add_patch(Rectangle((.01, .01), .98, .98, transform=ax.transAxes, facecolor=color, edgecolor="#cad6dd", linewidth=1))
        ax.text(.05, .88, state, transform=ax.transAxes, fontsize=13, fontweight="bold", color="#183443")
        group = data.loc[data["state"] == state]
        if group.empty:
            ax.text(.05, .68, "No eligible decisions in this state", transform=ax.transAxes, fontsize=11)
            continue
        row = group.iloc[0]
        completion_ci = interval_label(row, "completion_ci95_low", "completion_ci95_high", 100, 1)
        mae_ci = interval_label(row, "buy_mae_ci95_low", "buy_mae_ci95_high", 1, 1)
        lines = [f"Observed turnover: {row['turnover_usdt_mean'] / 1e6:.1f}m USDT",
                 f"Observed realised volatility: {row['rv_bps_mean']:.1f} bp",
                 f"Mean buyer MAE: {row['buy_mae_bps_mean']:.1f} bp{mae_ci}",
                 f"Tail buyer / seller MAE (p95): {row['buy_mae_bps_p95']:.1f} / {row['sell_mae_bps_p95']:.1f} bp",
                 f"Completion rate: {row['completion_rate']:.1%}{completion_ci}",
                 f"Tail-variance event rate: {row['tail_event_rate']:.1%}",
                 f"n={int(row['samples']):,} decisions"]
        for i, line in enumerate(lines):
            ax.text(.05, .72 - i * .095, line, transform=ax.transAxes, fontsize=10.5, color="#264352")
    order = money_label(settings["primary_order_notional_usdt"])
    rate = settings["primary_participation_rate"]
    finish_figure(fig, output / "04_market_states.png", "Observed outcomes in forecast-defined market states",
                  f"{horizon}-minute horizon | {order} USDT order at {rate:.0%} participation | State cutoffs use past calibration forecasts",
                  period, "Brackets: 95% intervals from 28-day calendar blocks. State labels describe capacity and waiting risk; they are not trade instructions.")


def draw_risk(tables, output, period, settings):
    """Compare future-variance calibration with the predicted chance of a tail event."""
    horizon = settings["primary_horizon_minutes"]
    variance = select_rows(tables["forecast_calibration"], horizon, "variance_bps2")
    tails = select_rows(tables["probability_calibration"], horizon, "variance_bps2")
    tails = tails.loc[tails["kind"] == "tail_event"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8))
    low, high = np.inf, 0.0
    models = ["seasonal", "ewma", "har", settings["risk_state_model"]]
    for model in models:
        group = variance.loc[variance["model"] == model].sort_values("predicted")
        group = group.loc[(group["predicted"] > 0) & (group["actual"] > 0)]
        if group.empty:
            continue
        low = min(low, group["predicted"].min(), group["actual"].min())
        high = max(high, group["predicted"].max(), group["actual"].max())
        axes[0].plot(group["predicted"], group["actual"], "o-", color=COLORS[model], label=LABELS[model], markersize=4)
    if np.isfinite(low):
        reference_line(axes[0], high * 1.1, True, max(low / 1.1, 1e-8))
    axes[0].set(xlabel="Predicted variance (bp squared, log scale)", ylabel="Observed variance (bp squared, log scale)", title="Future variance: calibration-bin means")
    axes[0].legend(frameon=False, fontsize=9)
    for model in ["har", settings["risk_state_model"]]:
        group = tails.loc[tails["model"] == model].sort_values("predicted")
        axes[1].plot(100 * group["predicted"], 100 * group["actual"], "o-", color=COLORS[model], label=LABELS[model])
    shown = tails.loc[tails["model"].isin(["har", settings["risk_state_model"]])]
    upper = 100 * shown[["predicted", "actual"]].max().max()
    upper = min(100, max(10, upper * 1.1)) if np.isfinite(upper) else 100
    reference_line(axes[1], upper)
    axes[1].set(xlim=(-.02 * upper, 1.02 * upper), ylim=(-.02 * upper, 1.02 * upper), xlabel="Predicted tail-event probability (%)", ylabel="Observed tail-event rate (%)", title="Variance above the past 95th-percentile threshold")
    axes[1].legend(frameon=False, fontsize=9)
    primary = variance.loc[variance["model"] == settings["risk_state_model"]]
    count = int(primary["samples"].sum())
    finish_figure(fig, output / "05_risk_calibration.png", "Are short-horizon risk forecasts calibrated?",
                  f"{horizon}-minute horizon | n={count:,} decisions | Forecasts and tail thresholds use historical information only",
                  period, "Retrospective monthly walk-forward evaluation. Dashed lines indicate perfect calibration.")


def draw_flow(table, output, period, settings):
    """Show all three fixed signals, including weak and negative associations."""
    data = select_rows(table)
    if "state" in data:
        data = data.loc[data["state"] == "All"]
    factors = ["persistent_flow", "price_flow_divergence", "momentum_5"]
    names = ["Persistent aggressive flow", "Price-flow divergence", "Five-minute momentum"]
    horizons = settings["flow_horizons_seconds"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.7), sharey=True)
    for ax, factor, title in zip(axes, factors, names):
        group = data.loc[data["factor"] == factor].sort_values("horizon_seconds")
        ax.axhline(0, color="#93a2af", linewidth=1)
        ax.plot(group["horizon_seconds"], group["pearson_ic"], "o-", color="#087f8c", linewidth=1.7)
        if "ci95_low" in group and "ci95_high" in group:
            valid = np.isfinite(group[["ci95_low", "ci95_high"]]).all(axis=1)
            part = group.loc[valid]
            ax.fill_between(part["horizon_seconds"].to_numpy(dtype=float), part["ci95_low"].to_numpy(dtype=float),
                            part["ci95_high"].to_numpy(dtype=float), color="#087f8c", alpha=.17)
        if "supported_at_both_block_lengths" in group:
            supported = group.loc[group["supported_at_both_block_lengths"] == True]
            ax.scatter(supported["horizon_seconds"], supported["pearson_ic"], marker="*", s=100, color="#bc7033", zorder=5)
        ax.set_xscale("log")
        ax.set_xticks(horizons, [str(h) + "s" if h < 60 else str(h // 60) + "m" for h in horizons])
        ax.set_xlabel("Forward-return horizon")
        count = group["pairs"]
        sample_text = "n=0"
        if len(count):
            sample_text = f"n={int(count.min()):,}"
            if count.min() != count.max():
                sample_text += f"-{int(count.max()):,}"
        ax.set_title(title + "\n" + sample_text + " pairs", loc="left", fontsize=11, fontweight="bold")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Pearson time-series IC")
    primary = settings["block_days"][0]
    finish_figure(fig, output / "06_flow_decay.png", "Short-horizon information in three pre-specified flow signals",
                  f"Signals use completed minutes on a {settings['decision_step_minutes']}-minute decision grid | Shading: 95% intervals from {primary}-day calendar blocks",
                  period, "Stars: Holm-adjusted support at both block lengths. Associations are statistical diagnostics, not executable long-short returns.")


def draw_strong_baselines(tables, output, period, settings):
    """Show raw and calibrated forecasts against the same future turnover labels."""
    horizon = settings["primary_horizon_minutes"]
    calibrated = select_rows(tables["forecast_scores"], horizon, "turnover_usdt").set_index("model")
    raw = select_rows(tables["capacity_raw_scores"], horizon).set_index("model")
    models = ["seasonal", "persistence", "turnover_ewma", "seasonal_recent", "seasonal_activity"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    x = np.arange(len(models))
    axes[0].bar(x - .18, raw.loc[models, "log_mae"], .36, color="#a5b2bd", label="Raw point forecast")
    axes[0].bar(x + .18, calibrated.loc[models, "log_mae"], .36, color="#087f8c", label="Past-residual calibration")
    axes[0].set_xticks(x, [LABELS[m].replace(" + ", "\n+ ") for m in models], fontsize=9)
    axes[0].set(ylabel="Mean absolute log1p turnover error", title="Capacity accuracy: lower is better")
    axes[0].legend(frameon=False, fontsize=9)
    inference = select_rows(tables["forecast_inference"], horizon)
    group = inference[(inference.candidate == "seasonal_recent") & (inference.loss == "log_mae") &
                      inference.baseline.isin(["persistence", "turnover_ewma", "persistence_raw", "turnover_ewma_raw"]) &
                      (inference.block_setting == "sensitivity")].sort_values("baseline")
    axes[1].axvline(0, color="#8c9aa5", linewidth=1)
    y = np.arange(len(group))
    axes[1].scatter(group.estimate, y, color="#087f8c", zorder=3)
    for i, row in enumerate(group.itertuples()):
        if np.isfinite(row.ci95_low) and np.isfinite(row.ci95_high):
            axes[1].plot([row.ci95_low, row.ci95_high], [i, i], color="#087f8c")
    axes[1].set_yticks(y, [b.replace("_", " ") for b in group.baseline], fontsize=9)
    axes[1].set(xlabel="Baseline log-MAE minus candidate log-MAE", title="Seasonal + recent activity: paired improvement")
    for ax in axes:
        ax.grid(axis="y", alpha=.15)
    finish_figure(fig, output / "07_strong_capacity_baselines.png", "Does the capacity model beat simple recent-activity baselines?",
                  f"{horizon}-minute horizon | Persistence uses the previous {horizon} minutes; turnover EWMA has a 30-minute half-life",
                  period, "Right: pointwise 95% intervals using 28-day blocks. Adjusted inference is in forecast_inference.csv; missing intervals mean insufficient history.")


def draw_quantile_coverage(table, output, period, settings):
    """Show observed quantile coverage with pointwise calendar-block uncertainty."""
    data = select_rows(table, settings["primary_horizon_minutes"])
    data = data[(data.model == settings["risk_state_model"]) & (data.grouping == "All") & (data.block_days == 28)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.8))
    for ax, target, name in zip(axes, ["variance_bps2", "buy_mae_bps", "sell_mae_bps"],
                                ["Future variance", "Buyer adverse movement", "Seller adverse movement"]):
        part = data[data.target == target].sort_values("nominal_coverage")
        x = 100 * part.nominal_coverage.to_numpy()
        y = 100 * part.inclusive_coverage.to_numpy()
        ax.plot([45, 100], [45, 100], "--", color="#a5b2bd", label="Nominal coverage")
        ax.plot(x, y, "o-", color="#087f8c", label="Observed P(Y <= q)")
        ax.plot(x, 100 * part.strict_coverage, "x", color="#a95335", label="Observed P(Y < q)")
        for i, row in enumerate(part.itertuples()):
            if np.isfinite(row.inclusive_coverage_ci95_low):
                ax.plot([x[i], x[i]], [100 * row.inclusive_coverage_ci95_low, 100 * row.inclusive_coverage_ci95_high], color="#087f8c")
        ax.set(xlabel="Nominal quantile (%)", ylabel="Observed coverage (%)", title=name, xlim=(45, 100), ylim=(35, 101))
        ax.set_xticks([50, 90, 95])
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False, fontsize=8)
    finish_figure(fig, output / "08_risk_quantile_coverage.png", "Do the reported risk quantiles match subsequent outcomes?",
                  f"{settings['primary_horizon_minutes']}-minute horizon | HAR-style + activity | Strict and inclusive coverage distinguish ties at zero",
                  period, "Intervals: pointwise 95%, 28-day blocks; unavailable for short samples. Conditional calibration by day type and risk level is retained in tables.")


def draw_alpha_controls(tables, output, period, settings):
    """Compare matching and reversal controls without converting errors into P&L."""
    matched = select_rows(tables["flow_matched_scores"])
    matched = matched[matched.roundtrip_cost_bps == 0].sort_values("delay_seconds")
    control = select_rows(tables["flow_control_scores"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8))
    axes[0].axhline(0, color="#93a2af", linewidth=1)
    axes[0].plot(matched.delay_seconds, matched.mean_signal_gross_bps, "o-", color="#087f8c", label="Matched flow signals")
    axes[0].plot(matched.delay_seconds, matched.mean_control_gross_bps, "o-", color="#b87932", label="Earlier matched non-signals")
    axes[0].set(xlabel="Entry delay (seconds)", ylabel="Mean gross return (bp per trade)", title="Equal exposure, holding time and cost treatment")
    axes[0].legend(frameon=False, fontsize=9)
    baseline = control[control.model == "reversal"].set_index("horizon_seconds")
    combined = control[control.model == "reversal_flow"].set_index("horizon_seconds")
    horizons = settings["flow_horizons_seconds"]
    improvement = 100 * (1 - combined.loc[horizons, "mse_bps2"] / baseline.loc[horizons, "mse_bps2"])
    axes[1].bar(np.arange(len(horizons)), improvement, color="#087f8c")
    axes[1].axhline(0, color="#93a2af", linewidth=1)
    axes[1].set_xticks(np.arange(len(horizons)), [str(h) + "s" for h in horizons])
    axes[1].set(xlabel="Forward-return horizon", ylabel="MSE improvement over return-only model (%)", title="Incremental completed flow after controlling for reversal")
    for ax in axes:
        ax.grid(axis="y", alpha=.15)
    finish_figure(fig, output / "09_alpha_controls.png", "Does flow add information beyond matched activity and reversal?",
                  "Left: fixed 60-second long/cash rule, zero assumed costs | Right: historically fitted models on the same evaluation rows",
                  period, "Price-proxy sensitivity; matched controls are historical, not causal. Forecast-error percentages are not trading returns. See separate adjusted tests.")


def draw_interactions(table, output, period, settings):
    """Show the more conservative adjusted p-value across the two block lengths."""
    data = select_rows(table)
    factors = ["persistent_flow", "price_flow_divergence", "momentum_5"]
    horizons = settings["flow_horizons_seconds"]
    matrix = np.full((len(factors), len(horizons)), np.nan)
    for i, factor in enumerate(factors):
        for j, horizon in enumerate(horizons):
            part = data[(data.factor == factor) & (data.horizon_seconds == horizon)]
            if len(part) == 2 and (part.status == "ok").all() and part.p_holm.notna().all():
                matrix[i, j] = part.p_holm.max()
    fig, ax = plt.subplots(figsize=(12, 6.5))
    values = -np.log10(np.maximum(matrix, 1e-4))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#edf0f3")
    ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=3, aspect="auto")
    ax.set_yticks(range(3), ["Persistent flow", "Price-flow divergence", "Five-minute momentum"])
    ax.set_xticks(range(len(horizons)), [str(h) + " seconds" for h in horizons])
    for i in range(3):
        for j in range(len(horizons)):
            p = matrix[i, j]
            label = "Insufficient\nhistory" if not np.isfinite(p) else f"p = {p:.4f}" + (" *" if p < .05 else "")
            ax.text(j, i, label, ha="center", va="center", color="white" if np.isfinite(p) and p < .01 else "#173346", fontsize=11)
    finish_figure(fig, output / "10_state_interactions.png", "Are factor slopes different across the four predicted market states?",
                  "Omnibus null: all four slopes are equal | Factors use historical scales | Holm family: 15 factor-horizon tests",
                  period, "Cells show max(adjusted p at 7-day blocks, adjusted p at 28-day blocks). * Both pass 5%; individual state contrasts remain descriptive.")


def draw_decision_cases(table, output, period, settings):
    """Plot clock-selected buyer reviews using forecasts known at each decision time."""
    data = table[table.side == "buy"]
    times = list(data.ready_at.unique())[:4]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, ready in zip(axes.ravel(), times):
        part = data[data.ready_at == ready].sort_values("horizon_minutes")
        x = 100 * part.predicted_completion_probability
        y = part.predicted_adverse_q95_bps
        ax.plot(x, y, "o-", color="#087f8c")
        for row in part.itertuples():
            ax.annotate(str(row.horizon_minutes) + "m", (100 * row.predicted_completion_probability, row.predicted_adverse_q95_bps),
                        xytext=(5, 5), textcoords="offset points", fontsize=9)
        ax.axvline(100 * settings["decision_min_completion_probability"], color="#b87932", linestyle="--")
        ax.axhline(settings["decision_max_adverse_bps"], color="#a95335", linestyle="--")
        ax.set(title=str(ready)[:16] + " UTC", xlabel="Predicted capacity completion probability (%)",
               ylabel="Predicted buyer adverse q95 (bp)", xlim=(-2, 102))
        ax.grid(alpha=.15)
    for ax in axes.ravel()[len(times):]:
        ax.set_visible(False)
    finish_figure(fig, output / "11_decision_cases.png", "Illustrative order reviews at preselected clock times",
                  "1m USDT order, 5% participation | Fixed review limits: completion probability >= 80%, adverse q95 <= 30 bp",
                  period, "Points are alternative deadlines known at the same decision time. These illustrative limits are not desk mandates; later outcomes are in decision_cases.csv.")


def draw_momentum(tables, output, period, settings):
    """Keep all fixed trend windows and their drawdowns visible at the primary cost."""
    cost = settings["momentum_primary_cost_bps"]
    equity = tables["momentum_equity"]
    equity = equity[equity.roundtrip_cost_bps == cost]
    metrics = select_rows(tables["momentum_metrics"])
    metrics = metrics[metrics.roundtrip_cost_bps == cost]
    lookbacks = settings["momentum_lookbacks_days"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    colors = ["#087f8c", "#b87932", "#8270a0"]
    for window, color in zip(lookbacks, colors):
        part = equity[(equity.lookback_days == window) & (equity.strategy == "momentum")].sort_values("exit_time")
        axes[0].plot(part.exit_time, part.wealth_end, color=color, label=str(window) + "-day momentum")
    part = equity[(equity.lookback_days == lookbacks[0]) & (equity.strategy == "buy_hold")].sort_values("exit_time")
    axes[0].plot(part.exit_time, part.wealth_end, color="#7c8995", linestyle="--", label="Buy and hold")
    axes[0].set(ylabel="Compounded wealth from 1 (log scale)", title="Daily net equity; all fixed lookbacks", yscale="log")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].tick_params(axis="x", rotation=25)
    x = np.arange(len(lookbacks))
    for offset, strategy, label, color in [(-.25, "momentum", "Momentum", "#087f8c"),
                                          (0, "reversal", "Reversal", "#a95335"),
                                          (.25, "calibrated_exposure", "Past-frequency BTC/cash", "#b87932")]:
        part = metrics[metrics.strategy == strategy].set_index("lookback_days")
        axes[1].bar(x + offset, part.loc[lookbacks, "max_drawdown_pct"], .25, color=color, label=label)
    buyhold = metrics[metrics.strategy == "buy_hold"].max_drawdown_pct.iloc[0]
    axes[1].axhline(buyhold, color="#7c8995", linestyle="--", label="Buy and hold")
    axes[1].set_xticks(x, [str(w) + " days" for w in lookbacks])
    axes[1].set(ylabel="Maximum drawdown (%)", xlabel="Fixed signal lookback", title="Drawdown and benchmark context")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.15)
    finish_figure(fig, output / "12_literature_momentum.png", "Literature-motivated BTC spot momentum with explicit controls",
                  f"Long/cash, no leverage | {cost:g} bp round-trip cost assumption | Completed-day signals; 00:01 UTC price proxies",
                  period, "Costs apply to exposure changes and terminal liquidation. Cash yield is zero. Daily return comparisons and all cost scenarios remain in the tables.")


def draw_validation_charts(tables, output_dir, period, settings):
    """Save focused figures for stronger baselines, controls and review cases."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        draw_strong_baselines(tables, output, period, settings)
        draw_quantile_coverage(tables["risk_quantile_calibration"], output, period, settings)
        draw_alpha_controls(tables, output, period, settings)
        draw_interactions(tables["flow_interaction_inference"], output, period, settings)
        if len(tables.get("decision_cases", [])):
            draw_decision_cases(tables["decision_cases"], output, period, settings)
        if len(tables.get("momentum_metrics", [])):
            draw_momentum(tables, output, period, settings)


def draw_desk_charts(tables, output_dir, period, settings):
    """Save the six planned figures from generated research tables."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    folds = tables.get("walk_forward_folds")
    if folds is not None and len(folds):
        start = str(folds["test_start"].min())[:10]
        end = str(folds["test_end"].max())[:10]
        period = f"Retrospective monthly walk-forward | Evaluation: {start} to {end} UTC (end exclusive)"
    else:
        period = "Source coverage: " + period
    style = {"font.family": "DejaVu Sans", "font.size": 10,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.titlepad": 12, "axes.labelcolor": "#264352"}
    with plt.rc_context(style):
        draw_completion(tables["completion_outcomes"], output, period, settings)
        draw_capacity(tables, output, period, settings)
        draw_frontier(tables["hourly_frontier"], output, period, settings)
        draw_states(tables["state_summary"], output, period, settings)
        draw_risk(tables, output, period, settings)
        draw_flow(tables["flow_decay"], output, period, settings)
