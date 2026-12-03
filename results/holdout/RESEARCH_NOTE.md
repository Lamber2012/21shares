# Frozen Holdout Evaluation

The author confirmed that this interval had not been used for research before the design was frozen. The local inventory contained no candidate-period market files at that point. This declaration and the acquisition timestamps are recorded in the freeze and result summaries.

- Interval: 2026-11-06T00:00:00+00:00 to 2026-12-03T00:00:00+00:00 (end exclusive).
- Model freeze: 2026-12-03T10:47:15.887397Z.
- Fitted coefficients, calibration residuals, state thresholds and flow controls stayed fixed for the entire interval.
- Completed observations update rolling and EWMA inputs. Holdout outcomes never refit the models or thresholds.

## Capacity at the primary 15-minute horizon

| Model | Decisions | Log-MAE | MAE (USDT m) |
| --- | --- | --- | --- |
| persistence | 7,773 | 0.50237 | 8.549 |
| seasonal | 7,773 | 0.60139 | 8.316 |
| seasonal_activity | 7,773 | 0.43232 | 6.337 |
| seasonal_recent | 7,773 | 0.42641 | 6.264 |
| turnover_ewma | 7,773 | 0.47271 | 7.281 |
| unconditional | 7,773 | 0.62795 | 8.507 |

The raw-baseline table separately reports persistence and EWMA without forecast-distribution calibration. Risk tables retain raw QLIKE losses, quantile coverage and probability reliability. Flow tables retain the matched benchmark, reversal controls and formal state-interaction estimates.

Daily momentum tables separately compare the frozen 1-, 7- and 28-day signals with buy-and-hold, simple reversal and past-calibrated long/cash exposure controls. Their costs and execution timing follow the same settings recorded before acquisition.

## Interpretation

The interval contains 27 calendar days. The frozen inference rule requires at least four calendar blocks. This sample cannot support the planned 7-day or 28-day block inference. Point estimates remain descriptive, while unsupported intervals and p-values remain undefined. The study does not replace the planned block lengths with shorter ones after seeing the data.

## Detailed validation

[Stronger benchmarks, controls and decision cases](VALIDATION_NOTE.md)

Order completion remains a turnover-based capacity proxy. Delayed second-open prices are execution proxies. Neither output establishes actual fills or implementation costs. These observations are now inspected and cannot be reused as a new untouched test after further method changes.

- [07 strong capacity baselines](figures/07_strong_capacity_baselines.png)
- [08 risk quantile coverage](figures/08_risk_quantile_coverage.png)
- [09 alpha controls](figures/09_alpha_controls.png)
- [10 state interactions](figures/10_state_interactions.png)
- [11 decision cases](figures/11_decision_cases.png)
- [12 literature momentum](figures/12_literature_momentum.png)