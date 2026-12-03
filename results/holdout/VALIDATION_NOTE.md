# Stronger benchmarks and validation

Previously uninspected temporal holdout; frozen models; descriptive short-sample evaluation

## Capacity benchmarks

The following scores use the same 15-minute outcomes. Lower errors are better. Raw persistence projects the previous equal-length window; raw EWMA projects a 30-minute-half-life activity rate. Calibration uses only earlier residuals. Both versions are retained so calibration cannot hide a stronger raw baseline.

| Model | Raw log-MAE | Calibrated log-MAE | Calibrated MAE (USDT m) |
| --- | --- | --- | --- |
| unconditional | 0.62557 | 0.62795 | 8.507 |
| seasonal | 0.59496 | 0.60139 | 8.316 |
| persistence | 0.47413 | 0.50237 | 8.549 |
| turnover_ewma | 0.45627 | 0.47271 | 7.281 |
| seasonal_recent | 0.40908 | 0.42641 | 6.264 |
| seasonal_activity | 0.40877 | 0.43232 | 6.337 |

The fixed seasonal-plus-recent candidate is compared with each stronger baseline below. Positive differences favour the candidate. Intervals use 28-day blocks; support requires both block settings after adjustment across 72 forecast comparisons.

| Baseline | Paired log-MAE improvement [95% interval] | Positive support at both blocks |
| --- | --- | --- |
| persistence | 0.0760 [interval unavailable] | False |
| persistence_raw | 0.0477 [interval unavailable] | False |
| turnover_ewma | 0.0463 [interval unavailable] | False |
| turnover_ewma_raw | 0.0299 [interval unavailable] | False |

![Capacity baselines](figures/07_strong_capacity_baselines.png)

## Risk loss and calibration

| Comparison | Mean QLIKE [95% interval] |
| --- | --- |
| HAR-style | 7.1164 [interval unavailable] |
| HAR-style + activity | 7.1109 [interval unavailable] |
| Paired improvement | 0.0056 [interval unavailable] |

QLIKE uses variance in squared basis points. Its absolute level depends on that scale; a paired reduction measures variance-forecast accuracy. It cannot be converted directly into trading profits or execution-cost savings. The corresponding adverse-price quantiles are reported in basis points.

| Risk target | Nominal quantile | Inclusive coverage % [95% interval] | Strict coverage % |
| --- | --- | --- | --- |
| abs_return_bps | 50% | 47.18 [interval unavailable] | 47.18 |
| abs_return_bps | 90% | 86.48 [interval unavailable] | 86.48 |
| abs_return_bps | 95% | 92.65 [interval unavailable] | 92.65 |
| buy_mae_bps | 50% | 46.79 [interval unavailable] | 46.79 |
| buy_mae_bps | 90% | 88.14 [interval unavailable] | 88.14 |
| buy_mae_bps | 95% | 93.40 [interval unavailable] | 93.40 |
| sell_mae_bps | 50% | 45.95 [interval unavailable] | 45.95 |
| sell_mae_bps | 90% | 86.83 [interval unavailable] | 86.83 |
| sell_mae_bps | 95% | 92.82 [interval unavailable] | 92.82 |
| variance_bps2 | 50% | 35.26 [interval unavailable] | 35.26 |
| variance_bps2 | 90% | 87.02 [interval unavailable] | 87.02 |
| variance_bps2 | 95% | 93.41 [interval unavailable] | 93.41 |

Coverage uses both P(Y <= q) and P(Y < q), because zero-valued adverse excursions can create ties. These are pointwise descriptive intervals. A wide interval containing nominal coverage does not establish calibration. The tables also retain earlier-predicted risk groups, weekday/weekend comparisons, tail-probability reliability and their sample counts.

![Risk quantile calibration](figures/08_risk_quantile_coverage.png)

## Matched alpha and reversal controls

Each matched flow signal is paired with the nearest earlier unused non-signal in the same fold, predicted state, UTC hour and weekday/weekend group, within seven days. No return values enter the matching rule. Exposure, holding time, delay and cost treatment are equal within each pair. This observational comparison controls these measured contexts and does not establish causality.

| Delay (s) | Matched pairs | Unmatched signals | Signal net bp | Control net bp | Incremental bp |
| --- | --- | --- | --- | --- | --- |
| 1 | 675 | 115 | -2.2237 | -1.4852 | -0.7386 |
| 5 | 675 | 115 | -2.0418 | -1.2739 | -0.7679 |
| 15 | 675 | 115 | -2.3198 | -1.0768 | -1.2430 |
| 30 | 675 | 115 | -2.3243 | -0.8055 | -1.5189 |
| 60 | 675 | 115 | -2.0215 | -0.9958 | -1.0257 |

This table assumes 2 bp round-trip costs. The ledger and cost scenarios retain 0, 1, 2, 5 and 10 bp. Equal costs cancel in the incremental comparison; five delay tests form a separate family.

| Horizon (s) | Return-only MSE (bp^2) | Return + flow MSE (bp^2) | MSE improvement |
| --- | --- | --- | --- |
| 5 | 7.163239 | 7.161048 | 0.0306% |
| 15 | 19.889515 | 19.886491 | 0.0152% |
| 30 | 42.737794 | 42.738908 | -0.0026% |
| 60 | 80.744274 | 80.756705 | -0.0154% |
| 300 | 327.726268 | 327.795365 | -0.0211% |

Both return models are fitted on earlier observations and evaluated on the same labels. The additional completed imbalance feature tests incremental flow information after controlling for the completed return. Five paired MSE comparisons have separate Holm adjustment. Positive raw improvements still require uncertainty checks in flow_control_inference.csv.

![Alpha controls](figures/09_alpha_controls.png)

## Formal state interactions

0 of 15 pooled omnibus tests receive support at both adjusted block lengths. Each null hypothesis states that all four state-specific factor slopes are equal. The centred block-bootstrap maximum statistic accounts for three reference-state contrasts. State-specific intercepts are retained, and historical scales keep the factor units comparable. Evidence of different slopes does not establish profitable trading in any state.

![State interactions](figures/10_state_interactions.png)

## Illustrative order reviews

Clock times and review limits were fixed before these experiments. Each case uses a 1m USDT order and 5% participation. A deadline passes only if predicted completion probability is at least 80% and adverse q95 is at most 30 bp. The first passing deadline is recorded; otherwise the output calls for reviewing capacity, risk or order size. These limits are illustrative assumptions, not desk mandates. Later outcomes appear separately in decision_cases.csv.

![Decision cases](figures/11_decision_cases.png)

## Literature and frozen holdout

The fixed daily momentum experiment is motivated by [Liu and Tsyvinski](https://www.nber.org/papers/w24877) and [Moskowitz, Ooi and Pedersen](https://w4.stern.nyu.edu/facdir/lpederse/papers/TimeSeriesMomentum.pdf). The first studies daily/weekly cryptocurrency momentum; the second studies monthly own-return trends across futures. Our fixed 1-, 7- and 28-day BTC long/cash implementation is an adaptation, not a replication or a claim that published returns persist here.

| Lookback (days) | Portfolio | Daily intervals | Net return % | Max drawdown % | Mean BTC exposure % | Turnover multiple |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | buy_hold | 26 | -21.49 | 22.48 | 100.0 | 2.00 |
| 1 | calibrated_exposure | 26 | -11.24 | 11.82 | 50.0 | 1.11 |
| 1 | momentum | 26 | -10.42 | 10.42 | 38.5 | 16.00 |
| 1 | reversal | 26 | -12.63 | 14.70 | 61.5 | 18.00 |
| 7 | buy_hold | 26 | -21.49 | 22.48 | 100.0 | 2.00 |
| 7 | calibrated_exposure | 26 | -2.49 | 2.64 | 10.7 | 0.26 |
| 7 | momentum | 26 | -1.07 | 1.07 | 3.8 | 2.00 |
| 7 | reversal | 26 | -20.67 | 22.48 | 96.2 | 4.00 |
| 28 | buy_hold | 26 | -21.49 | 22.48 | 100.0 | 2.00 |
| 28 | calibrated_exposure | 26 | -8.91 | 9.39 | 39.3 | 0.89 |
| 28 | momentum | 26 | 0.00 | 0.00 | 0.0 | 0.00 |
| 28 | reversal | 26 | -21.49 | 22.48 | 100.0 | 2.00 |

The primary cost assumption is 2 bp round-trip, charged on actual exposure changes and terminal liquidation. Signals use completed days, and prices use delayed 00:01 UTC opens. Cash earns zero. The past-frequency BTC/cash benchmark fixes its target exposure using earlier calibration signals; realised exposure can differ from momentum. All three windows, controls and cost scenarios are retained, with no best-window selection.

| Paired daily net-return comparison | Incremental bp/day [95% interval] | Positive support at both blocks |
| --- | --- | --- |
| momentum_1d_vs_buy_hold | 48.6770 [interval unavailable] | False |
| momentum_1d_vs_reversal | 8.2234 [interval unavailable] | False |
| momentum_1d_vs_calibrated_exposure | 3.5038 [interval unavailable] | False |
| momentum_7d_vs_buy_hold | 86.2360 [interval unavailable] | False |
| momentum_7d_vs_reversal | 82.2712 [interval unavailable] | False |
| momentum_7d_vs_calibrated_exposure | 5.5638 [interval unavailable] | False |
| momentum_28d_vs_buy_hold | 90.3547 [interval unavailable] | False |
| momentum_28d_vs_reversal | 90.3547 [interval unavailable] | False |
| momentum_28d_vs_calibrated_exposure | 35.5005 [interval unavailable] | False |

These nine comparisons form a separate Holm family. Return differences are compared on the same daily intervals. A positive compounded return alone does not establish an advantage over the benchmarks. Sharpe ratios in the detailed tables are descriptive and particularly unstable over a short holdout.

![Daily momentum and controls](figures/12_literature_momentum.png)

The candidate holdout is 6 November through 2 December 2026. It is evaluated only after actual fitted parameters, code and settings are frozen and hashed. The author confirmed that this interval had not been used for research, and the local metadata audit found no earlier source coverage beyond 5 November. At 27 days it cannot support four 7-day or four 28-day blocks. Holdout inference therefore remains insufficient_blocks; no significance threshold is relaxed.
