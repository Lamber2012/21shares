# Canonical data dictionary

One row represents one observed Binance spot BTCUSDT one-second candle. Raw data has 12 exchange fields. The exchange's unused final `ignore` field remains in raw payloads but is omitted from canonical Parquet.

| Column | Canonical Arrow type | Unit / interpretation |
|---|---|---|
| `open_time` | `timestamp[us, tz=UTC]` | Start of candle; unique whole-second identifier within a valid partition |
| `open` | `float64` | First trade price in the second, USDT per BTC |
| `high` | `float64` | Highest trade price in the second, USDT per BTC |
| `low` | `float64` | Lowest trade price in the second, USDT per BTC |
| `close` | `float64` | Last trade price in the second, USDT per BTC |
| `volume` | `float64` | Traded base-asset amount, BTC |
| `close_time` | `timestamp[us, tz=UTC]` | Exchange candle end; a default REST response has millisecond resolution |
| `quote_volume` | `float64` | Traded quote-asset amount, USDT |
| `trade_count` | `int64` | Number of trades reported by the exchange |
| `taker_buy_base_volume` | `float64` | BTC amount bought by takers |
| `taker_buy_quote_volume` | `float64` | USDT amount bought by takers |

Every canonical column is required. Null values fail the data-quality checks. Raw REST timestamps are interpreted explicitly as milliseconds. Microsecond storage resolution does not add source precision: for example, a source close time ending `.999` becomes `.999000`, not `.999999`. Column types are checked with ordinary pandas dtype checks.

Prices and amounts use float64 for analytical efficiency, not exact financial accounting. The original exchange decimal strings are retained in compressed raw payloads for reprocessing at decimal precision if required. Taker-volume comparison allows a tolerance of `max(1e-8, abs(total_volume) * 1e-12)` to avoid insignificant numerical roundoff.

The dataset does not contain bid/ask spread, order-book depth, individual trade ordering, execution latency or venue-wide consolidated market prices. A one-second candle cannot reveal the order in which its high and low occurred. Empty-trade candles and missing records are separate concepts.

## Quality output definitions

- **Expected seconds:** whole seconds in the requested `[start, end)` window.
- **Observed unique seconds:** distinct on-grid open times inside the window from trusted files.
- **Missing seconds:** expected minus observed unique seconds. An untrusted file leaves its entire window uncovered.
- **Known missing seconds:** missing observations inside the documented 2023-03-24 12:39:42–14:00:00 UTC interval, from a partition that passes file checks.
- **Unexpected missing seconds:** all other missing observations, including the entire window of a missing or untrusted partition.
- **Duplicate seconds:** extra rows after the first row at the same open timestamp; duplicates do not compensate for missing seconds.
- **Coverage fraction:** observed unique seconds divided by expected seconds.
- **Zero-volume seconds:** observed records with zero BTC volume, preserved as records rather than missing data.
- **Daily quality:** the same checks for each requested UTC-day window, including partial days.

The audit saves `quality.json`, `daily_quality.csv` and `gaps.csv`. Gap rows include `status` and `reason`; a gap crossing the known boundary is split so unexpected seconds remain visible. Actual coverage is never adjusted upward for the exception.

`PASS` means complete coverage and no errors. `WARNING` accepts only the documented source gap, keeps `ready_for_analysis=true`, and requires gap-aware analysis. Any other missing data, row violation or file issue remains `FAIL`; untrusted daily files retain `UNTRUSTED`. Rule counts can overlap on one row. No observations are imputed or rewritten.

## Supplementary research fields

The desk study reads the same canonical data. Minute aggregates use the minute's opening timestamp. Forecast inputs use `ready_at`, one minute later, when that minute is complete. A decision at 12:00 UTC can use the 11:59 minute; its future labels begin at 12:00. Decision times are sampled every five minutes. All timestamps are UTC.

| Field | Unit / interpretation |
|---|---|
| `turnover_5`, `turnover_30`, `turnover_120` | Mean USDT turnover per minute in the completed trailing window |
| `trades_5` | Mean trades per minute in the last five completed minutes |
| `variance_5`, `variance_30`, `variance_120` | Mean sum of squared one-second log returns per minute in the completed window |
| `variance_ewma` | Past-only exponentially weighted variance per minute, with a 30-minute half-life |
| `flow_persistent` | Past-only exponentially weighted trade imbalance, with a five-minute half-life |
| `momentum_5` | Completed five-minute log return, in basis points |
| `turnover_usdt` | Total future quote turnover over the specified horizon |
| `variance_bps2` | Sum of future squared one-second log returns multiplied by 100,000,000 |
| `rv_bps` | Square root of `variance_bps2`; no annualisation |
| `abs_return_bps` | Absolute log return from the completed minute close to the horizon close, multiplied by 10,000 |
| `buy_mae_bps` | Maximum future price rise relative to the decision close, floored at zero, in basis points |
| `sell_mae_bps` | Maximum future price fall relative to the decision close, floored at zero, in basis points |
| `target_end` | Exclusive end of the future observation window |
| `state` | High/low predicted capacity crossed with high/low predicted variance; cutoffs use past calibration forecasts |

Rolling features and labels require continuous observations. A zero-turnover minute has undefined imbalance. Here `MAE` in a waiting-risk label means maximum adverse excursion; `mae` in a forecast score means mean absolute error.

Completion occurs when `participation_rate * cumulative_future_quote_turnover >= order_notional_usdt`. Time is rounded up to the first whole minute meeting the threshold. Unfinished observations remain right-censored at the deadline. An unavailable completion-time quantile is written as an empty CSV cell. `remaining_usdt_mean` includes both completed and unfinished orders. This is a turnover-based capacity proxy, without spread, queue position or market impact.

`flow_return_*s` uses future close-to-close log returns in basis points. The separate economic sensitivity uses simple returns between delayed second-open prices, also in basis points. `roundtrip_cost_bps` is deducted once per completed trade. `sum_net_bps_fixed_notional` adds equal-notional trade returns; it is not a compounded portfolio return. The trade ledger records the shortest-delay scenario, and the sensitivity table keeps all pre-specified delays and costs.

`qlike` is `log(predicted_variance) + actual_variance / predicted_variance`, with a small positive floor on the prediction. Lower is better; use paired loss differences rather than percentage improvements. A Brier score is the mean squared error of a forecast probability against its binary outcome. Calibration bins use earlier calibration predictions or fixed probability intervals. `stage=All` pools only walk-forward evaluation observations; yearly rows use subsets of those observations, not the full source year.

The inference tables retain every planned comparison, including undefined ones. Positive forecast loss differences favour the candidate over its stated baseline. Positive and negative flow ICs are both reported; negative evidence does not validate a pre-specified positive-direction rule. Support flags require Holm-adjusted evidence with consistent direction under both block lengths. Conditional state summaries are descriptive; version 2 records its formal slope-interaction tests separately.

## Version 2 validation outputs

`turnover_15` and `turnover_60` complete the horizon-matched persistence inputs; each remains a mean per completed minute. `turnover_ewma` is a past-only per-minute activity estimate with a 30-minute half-life. Persistence and EWMA multiply these rates by the forecast horizon. `capacity_raw_scores.csv` retains scores for uncalibrated point forecasts; `forecast_scores.csv` retains scores for forecasts calibrated using earlier residuals.

`forecast_inference.csv` now includes `baseline_loss`, `candidate_loss`, their intervals and the paired difference. The 72-test family includes comparisons against both raw and calibrated strong baselines. QLIKE is shown in its original loss scale. `risk_quantile_calibration.csv` records strict coverage `P(Y < q)`, inclusive coverage `P(Y <= q)`, the difference due to ties, nominal coverage and pointwise block intervals. `risk_reliability.csv` records mean forecast versus actual outcomes, tail-event calibration and paired probability errors.

`flow_matched_pairs.csv` records the signal and earlier control timestamps. A control is used once and matches the fold, state, UTC hour and weekday/weekend category. The two legs have equal holding time and cost assumptions. `incremental_bps` is signal return minus matched control return. The pairing is observational and has no causal interpretation.

`flow_control_scores.csv` compares `training_mean`, `reversal` and `reversal_flow` forecasts. MSE is in squared basis points. A positive paired loss difference favours the extra completed-flow input. `flow_interaction_inference.csv` tests equality of all four factor slopes, using a historical factor standard deviation as the unit. Its 15 omnibus tests are separate from descriptive reference-state contrast intervals.

`decision_cases.csv` separates forecasts and fixed review rules from subsequent realised outcomes. `first_acceptable_horizon_minutes` is empty when no deadline satisfies both illustrative limits. It is computed from forecast probabilities and risk quantiles only. Passing the review limits does not imply a guaranteed fill.

Daily momentum outputs use completed UTC-day signals and 00:01 UTC opening-price proxies. `position_weight` is the post-rebalance BTC fraction of wealth; the remainder is cash. `wealth_start` and `wealth_end` include transaction costs and compound through the evaluated history. `net_return` and `market_return` are fractions, while `total_return_pct` and `max_drawdown_pct` are percentage points. `mean_daily_net_bps` and momentum inference differences are basis points per evaluated day. Costs apply to actual exposure changes, including fraction-weight rebalancing and terminal liquidation. The past-calibrated exposure control has its own realised exposure, which is reported alongside the momentum strategy.

The holdout freeze contains fitted numerical parameters and checksums of models, code, configurations and the research design. `refit_during_holdout=false` applies to coefficients, distributions, state thresholds and benchmark calibration; rolling predictors still update with completed observations. The 27-day holdout has insufficient history for the frozen four-block rule, so inferential status and missing intervals must be read alongside point estimates.
