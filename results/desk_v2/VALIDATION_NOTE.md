# Stronger benchmarks and validation

Retrospective walk-forward evaluation on previously inspected data

## Capacity benchmarks

The following scores use the same 15-minute outcomes. Lower errors are better. Raw persistence projects the previous equal-length window; raw EWMA projects a 30-minute-half-life activity rate. Calibration uses only earlier residuals. Both versions are retained so calibration cannot hide a stronger raw baseline.

| Model | Raw log-MAE | Calibrated log-MAE | Calibrated MAE (USDT m) |
| --- | --- | --- | --- |
| unconditional | 0.75086 | 0.75446 | 13.692 |
| seasonal | 0.67294 | 0.65166 | 12.339 |
| persistence | 0.43128 | 0.46456 | 10.124 |
| turnover_ewma | 0.42586 | 0.44444 | 8.934 |
| seasonal_recent | 0.38308 | 0.41058 | 7.808 |
| seasonal_activity | 0.38457 | 0.41097 | 7.820 |

The fixed seasonal-plus-recent candidate is compared with each stronger baseline below. Positive differences favour the candidate. Intervals use 28-day blocks; support requires both block settings after adjustment across 72 forecast comparisons.

| Baseline | Paired log-MAE improvement [95% interval] | Positive support at both blocks |
| --- | --- | --- |
| persistence | 0.0540 [0.0491, 0.0595] | True |
| persistence_raw | 0.0207 [0.0164, 0.0252] | True |
| turnover_ewma | 0.0339 [0.0294, 0.0387] | True |
| turnover_ewma_raw | 0.0153 [0.0106, 0.0203] | True |

![Capacity baselines](figures/07_strong_capacity_baselines.png)

## Risk loss and calibration

| Comparison | Mean QLIKE [95% interval] |
| --- | --- |
| HAR-style | 6.3688 [6.2125, 6.5259] |
| HAR-style + activity | 6.3641 [6.2077, 6.5199] |
| Paired improvement | 0.0046 [0.0028, 0.0066] |

QLIKE uses variance in squared basis points. Its absolute level depends on that scale; a paired reduction measures variance-forecast accuracy. It cannot be converted directly into trading profits or execution-cost savings. The corresponding adverse-price quantiles are reported in basis points.

| Risk target | Nominal quantile | Inclusive coverage % [95% interval] | Strict coverage % |
| --- | --- | --- | --- |
| abs_return_bps | 50% | 49.94 [49.11, 50.72] | 49.94 |
| abs_return_bps | 90% | 89.72 [89.16, 90.30] | 89.72 |
| abs_return_bps | 95% | 94.81 [94.47, 95.17] | 94.81 |
| buy_mae_bps | 50% | 49.84 [49.16, 50.52] | 49.84 |
| buy_mae_bps | 90% | 89.84 [89.46, 90.21] | 89.84 |
| buy_mae_bps | 95% | 94.93 [94.71, 95.17] | 94.93 |
| sell_mae_bps | 50% | 50.12 [49.27, 50.98] | 50.12 |
| sell_mae_bps | 90% | 89.88 [89.40, 90.35] | 89.88 |
| sell_mae_bps | 95% | 94.95 [94.68, 95.23] | 94.95 |
| variance_bps2 | 50% | 49.59 [47.53, 51.51] | 49.59 |
| variance_bps2 | 90% | 89.97 [89.56, 90.33] | 89.97 |
| variance_bps2 | 95% | 94.97 [94.74, 95.18] | 94.97 |

Coverage uses both P(Y <= q) and P(Y < q), because zero-valued adverse excursions can create ties. These are pointwise descriptive intervals. A wide interval containing nominal coverage does not establish calibration. The tables also retain earlier-predicted risk groups, weekday/weekend comparisons, tail-probability reliability and their sample counts.

![Risk quantile calibration](figures/08_risk_quantile_coverage.png)

## Matched alpha and reversal controls

Each matched flow signal is paired with the nearest earlier unused non-signal in the same fold, predicted state, UTC hour and weekday/weekend group, within seven days. No return values enter the matching rule. Exposure, holding time, delay and cost treatment are equal within each pair. This observational comparison controls these measured contexts and does not establish causality.

| Delay (s) | Matched pairs | Unmatched signals | Signal net bp | Control net bp | Incremental bp |
| --- | --- | --- | --- | --- | --- |
| 1 | 64490 | 7549 | -2.1919 | -1.3309 | -0.8609 |
| 5 | 64490 | 7549 | -2.2099 | -1.3305 | -0.8794 |
| 15 | 64490 | 7549 | -2.1345 | -1.2839 | -0.8506 |
| 30 | 64490 | 7549 | -2.0616 | -1.2529 | -0.8087 |
| 60 | 64490 | 7549 | -2.0059 | -1.1988 | -0.8071 |

This table assumes 2 bp round-trip costs. The ledger and cost scenarios retain 0, 1, 2, 5 and 10 bp. Equal costs cancel in the incremental comparison; five delay tests form a separate family.

| Horizon (s) | Return-only MSE (bp^2) | Return + flow MSE (bp^2) | MSE improvement |
| --- | --- | --- | --- |
| 5 | 4.916144 | 4.915999 | 0.0029% |
| 15 | 14.164075 | 14.161026 | 0.0215% |
| 30 | 26.391711 | 26.391807 | -0.0004% |
| 60 | 48.508549 | 48.511250 | -0.0056% |
| 300 | 213.167154 | 213.203796 | -0.0172% |

Both return models are fitted on earlier observations and evaluated on the same labels. The additional completed imbalance feature tests incremental flow information after controlling for the completed return. Five paired MSE comparisons have separate Holm adjustment. Positive raw improvements still require uncertainty checks in flow_control_inference.csv.

![Alpha controls](figures/09_alpha_controls.png)

## Formal state interactions

9 of 15 pooled omnibus tests receive support at both adjusted block lengths. Each null hypothesis states that all four state-specific factor slopes are equal. The centred block-bootstrap maximum statistic accounts for three reference-state contrasts. State-specific intercepts are retained, and historical scales keep the factor units comparable. Evidence of different slopes does not establish profitable trading in any state.

![State interactions](figures/10_state_interactions.png)

## Illustrative order reviews

Clock times and review limits were fixed before these experiments. Each case uses a 1m USDT order and 5% participation. A deadline passes only if predicted completion probability is at least 80% and adverse q95 is at most 30 bp. The first passing deadline is recorded; otherwise the output calls for reviewing capacity, risk or order size. These limits are illustrative assumptions, not desk mandates. Later outcomes appear separately in decision_cases.csv.

![Decision cases](figures/11_decision_cases.png)

## Literature and frozen holdout

The fixed daily momentum experiment is motivated by [Liu and Tsyvinski](https://www.nber.org/papers/w24877) and [Moskowitz, Ooi and Pedersen](https://w4.stern.nyu.edu/facdir/lpederse/papers/TimeSeriesMomentum.pdf). The first studies daily/weekly cryptocurrency momentum; the second studies monthly own-return trends across futures. Our fixed 1-, 7- and 28-day BTC long/cash implementation is an adaptation, not a replication or a claim that published returns persist here.

| Lookback (days) | Portfolio | Daily intervals | Net return % | Max drawdown % | Mean BTC exposure % | Turnover multiple |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | buy_hold | 1192 | 175.62 | 52.92 | 100.0 | 2.00 |
| 1 | calibrated_exposure | 1192 | 89.60 | 29.94 | 50.5 | 9.00 |
| 1 | momentum | 1192 | 62.76 | 33.56 | 50.7 | 615.97 |
| 1 | reversal | 1192 | 49.74 | 44.85 | 49.3 | 615.97 |
| 7 | buy_hold | 1192 | 175.62 | 52.92 | 100.0 | 2.00 |
| 7 | calibrated_exposure | 1192 | 100.52 | 31.45 | 54.5 | 14.63 |
| 7 | momentum | 1192 | 45.06 | 41.11 | 53.6 | 217.99 |
| 7 | reversal | 1192 | 81.94 | 39.83 | 46.4 | 217.99 |
| 28 | buy_hold | 1192 | 175.62 | 52.92 | 100.0 | 2.00 |
| 28 | calibrated_exposure | 1192 | 79.87 | 34.82 | 57.5 | 17.70 |
| 28 | momentum | 1192 | 151.72 | 33.95 | 57.2 | 107.99 |
| 28 | reversal | 1192 | 7.16 | 48.29 | 42.8 | 109.99 |

The primary cost assumption is 2 bp round-trip, charged on actual exposure changes and terminal liquidation. Signals use completed days, and prices use delayed 00:01 UTC opens. Cash earns zero. The past-frequency BTC/cash benchmark fixes its target exposure using earlier calibration signals; realised exposure can differ from momentum. All three windows, controls and cost scenarios are retained, with no best-window selection.

| Paired daily net-return comparison | Incremental bp/day [95% interval] | Positive support at both blocks |
| --- | --- | --- |
| momentum_1d_vs_buy_hold | -6.0071 [-15.3188, 2.5664] | False |
| momentum_1d_vs_reversal | 0.3995 [-11.8219, 13.5535] | False |
| momentum_1d_vs_calibrated_exposure | -0.7580 [-6.7377, 5.8786] | False |
| momentum_7d_vs_buy_hold | -6.8936 [-16.5200, 1.4666] | False |
| momentum_7d_vs_reversal | -2.0416 [-15.3786, 11.1502] | False |
| momentum_7d_vs_calibrated_exposure | -2.3229 [-8.9610, 4.1815] | False |
| momentum_28d_vs_buy_hold | -2.1421 [-11.1767, 6.2898] | False |
| momentum_28d_vs_reversal | 7.2790 [-6.5115, 21.9720] | False |
| momentum_28d_vs_calibrated_exposure | 3.0411 [-3.6385, 10.3146] | False |

These nine comparisons form a separate Holm family. Return differences are compared on the same daily intervals. A positive compounded return alone does not establish an advantage over the benchmarks. Sharpe ratios in the detailed tables are descriptive and particularly unstable over a short holdout.

![Daily momentum and controls](figures/12_literature_momentum.png)

The candidate holdout is 6 November through 2 December 2026. It is evaluated only after actual fitted parameters, code and settings are frozen and hashed. The author confirmed that this interval had not been used for research, and the local metadata audit found no earlier source coverage beyond 5 November. At 27 days it cannot support four 7-day or four 28-day blocks. Holdout inference therefore remains insufficient_blocks; no significance threshold is relaxed.
