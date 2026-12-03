# When Is BTC Most Tradeable?

Historical trading capacity, short-horizon waiting risk and conditional trade-flow signals.

## 1. Executive findings

The source sample contains 121,387,182 observed one-second candles. Historical walk-forward evaluation covers 2023-08-01T00:00:00+00:00 to 2026-11-06T00:00:00+00:00 (end exclusive). Decisions are sampled every five minutes; the default reporting horizon is 15 minutes.

- Capacity: adding recent activity to the seasonal baseline changes log-volume MAE by 36.99% (positive means improvement). Positive improvement supported under both adjusted block tests: True.
- Waiting risk: adding activity to HAR-style variance features reduces mean QLIKE loss by 0.00465 (positive means improvement). Positive improvement supported under both adjusted block tests: True.
- Flow: 20 of the 75 pooled, pre-specified factor/horizon/state correlation checks pass Holm adjustment under both block lengths: 6 positive and 14 negative. Negative support opposes the pre-specified positive factor direction. Correlation support alone does not establish an executable trading edge.
- Fixed long/cash rule: -0.1978 bp per trade before costs across 72,039 trades, using a one-second entry delay and a 60-second holding period. These returns use historical price proxies.

These are retrospective results on a previously inspected sample. No fresh holdout was read or evaluated.

## 2. The trading decision

The study asks how much market turnover may occur before an order deadline, what adverse price movement may occur while waiting, and whether completed trade flow adds conditional directional information. It supports a review of order size, deadline and urgency; it does not estimate order-book depth or choose an optimal execution policy.

Each evaluation month uses 180 earlier fitting days followed by 28 separate calibration days. Fitting, calibration and evaluation labels are purged at their boundaries. Models stay fixed within the evaluation month. Calendar profiles use weekday and UTC hour. High/low state cutoffs use only past calibration forecasts.

## 3. Historical trading capacity

Order notionals are 100k, 500k, 1m, 5m and 10m USDT; participation caps are 1%, 3%, 5% and 10%. Completion means the cap multiplied by observed future quote turnover reaches the order notional. Uncompleted observations remain right-censored, and remaining notional is retained. A completion-time quantile is blank if it is not reached before the deadline. Completion times are rounded up to whole minutes.

This is a market-turnover capacity proxy. It assumes a hypothetical share of observed trading activity and does not guarantee fills.

The conditional score table compares the same capacity models by UTC hour, weekday/weekend and historically predicted high/low capacity. It reports sample counts and paired errors against the seasonal baseline; these grouped comparisons remain descriptive.

![Observed completion probabilities](figures/01_completion_heatmap.png)

![Capacity and probability calibration](figures/02_capacity_calibration.png)

## 4. Waiting risk and market states

Buyer adverse excursion is the largest future price rise from the completed decision-minute close; seller adverse excursion is the largest future price fall. Future highs/lows measure the price path. Future realised variance sums valid squared one-second log returns. Volatility is its square root, in basis points, without annualisation.

The following 15-minute state outcomes use a 1m USDT order and a 5% participation cap. The labels are determined from forecasts, while the reported outcomes are realised later.

| Predicted state | Decisions | Mean turnover (USDT m) | Completion | Buyer MAE p95 (bp) | Seller MAE p95 (bp) |
| --- | --- | --- | --- | --- | --- |
| High capacity / High risk | 146,614 | 30.82 | 52.9% | 65.83 | 67.74 |
| High capacity / Low risk | 26,421 | 15.91 | 22.7% | 32.86 | 32.45 |
| Low capacity / High risk | 26,543 | 12.24 | 13.0% | 42.47 | 43.63 |
| Low capacity / Low risk | 143,926 | 9.19 | 6.8% | 28.40 | 28.47 |

High turnover can coincide with high waiting risk. A low-risk state can allow flexibility, while high risk calls for reviewing urgency and exposure alongside executable liquidity. The data does not determine a universal faster/slower rule.

![Historical capacity and adverse price movement](figures/03_capacity_risk_frontier.png)

![Four predicted market states](figures/04_market_states.png)

![Risk calibration](figures/05_risk_calibration.png)

## 5. Conditional trade flow

Exactly three factors are specified: persistent trade flow, price-flow divergence and five-minute momentum. Divergence is the fitted contemporaneous response minus the observed return; its coefficients and all factor quintile cutoffs use historical data. The same factor definitions are evaluated over 5, 15, 30, 60 and 300 seconds, unconditionally and within the four states.

| Factor | Pairs at 60 s | Pearson IC | Spearman IC | Top-bottom spread (bp) |
| --- | --- | --- | --- | --- |
| persistent_flow | 343,584 | -0.02057 | -0.03282 | -0.4033 |
| price_flow_divergence | 343,584 | 0.03269 | 0.02298 | 0.2239 |
| momentum_5 | 343,584 | -0.02908 | -0.02175 | -0.1552 |

The following 60-second results condition on the predicted 15-minute state. The support column gives the sign only when both Holm-adjusted block tests support it; otherwise the estimate remains descriptive. These checks do not establish that effects differ between states.

| Factor | Predicted state | Pairs | Pearson IC | Top-bottom spread (bp) | Support at both blocks |
| --- | --- | --- | --- | --- | --- |
| persistent_flow | High capacity / Low risk | 26,421 | -0.03640 | -0.4183 | Negative |
| persistent_flow | High capacity / High risk | 146,614 | -0.02908 | -0.8560 | Negative |
| persistent_flow | Low capacity / Low risk | 143,926 | -0.00988 | -0.0841 | Not supported |
| persistent_flow | Low capacity / High risk | 26,543 | -0.01902 | -0.2674 | Not supported |
| price_flow_divergence | High capacity / Low risk | 26,421 | 0.02046 | 0.2442 | Not supported |
| price_flow_divergence | High capacity / High risk | 146,614 | 0.03748 | 0.2597 | Not supported |
| price_flow_divergence | Low capacity / Low risk | 143,926 | 0.01548 | 0.1936 | Positive |
| price_flow_divergence | Low capacity / High risk | 26,543 | 0.00047 | 0.0308 | Not supported |
| momentum_5 | High capacity / Low risk | 26,421 | -0.01100 | -0.0692 | Not supported |
| momentum_5 | High capacity / High risk | 146,614 | -0.03633 | -0.2476 | Not supported |
| momentum_5 | Low capacity / Low risk | 143,926 | 0.00614 | 0.0285 | Not supported |
| momentum_5 | Low capacity / High risk | 26,543 | 0.00606 | 0.0864 | Not supported |

Top-minus-bottom spreads are statistical diagnostics, not shortable spot strategies. A single pre-specified persistent-flow long/cash rule is assessed over a 60-second holding period. Entry/exit prices are delayed second-open proxies; delays are 1, 5, 15, 30 and 60 seconds, with assumed round-trip costs of 0, 1, 2, 5 and 10 bp. The same eligible trades are used across scenarios. Costs are charged once per completed round trip. No shorting, fill probability or realised execution-cost claims are made.

| Entry delay (s) | Round-trip cost (bp) | Trades | Mean gross (bp/trade) | Mean net (bp/trade) |
| --- | --- | --- | --- | --- |
| 1 | 0 | 72,039 | -0.1978 | -0.1978 |
| 1 | 2 | 72,039 | -0.1978 | -2.1978 |
| 1 | 5 | 72,039 | -0.1978 | -5.1978 |
| 15 | 0 | 72,039 | -0.1330 | -0.1330 |
| 15 | 2 | 72,039 | -0.1330 | -2.1330 |
| 15 | 5 | 72,039 | -0.1330 | -5.1330 |
| 60 | 0 | 72,039 | -0.0034 | -0.0034 |
| 60 | 2 | 72,039 | -0.0034 | -2.0034 |
| 60 | 5 | 72,039 | -0.0034 | -5.0034 |

These pooled numbers describe the fixed persistent-flow long/cash rule using price proxies. They are per-trade basis points, not portfolio returns. This sensitivity has no matched unconditional long/cash benchmark, so it does not isolate incremental signal value from unconditional price drift.

![Conditional factor decay](figures/06_flow_decay.png)

## 6. Robustness, scope and desk use

Calendar-day block bootstrap uses 1,999 draws, seed 42, and 7-day/28-day sensitivity. Holm families contain 24 paired forecast-loss checks and, separately, 75 Pearson flow-correlation checks within each evaluation stage and block setting. Pooled and yearly stages are reported separately; cross-stage searching is not an additional confirmation test. Both adjusted block tests must agree in direction. Undefined checks retain their family positions. Rank IC and quantile spreads remain descriptive. State differences are not formal interaction tests. State-threshold sensitivity uses historical 40th, 50th and 60th percentiles without choosing the best variant.

The known 24 March 2023 source gap stays missing. Returns, rolling features and labels never bridge missing seconds. Zero-volume observations remain valid records; imbalance is undefined when turnover is zero. The five-minute sampling grid limits claims about signals between decision times. Forecast residual distributions assume recent calibration errors remain informative and can fail under abrupt regime changes.

Production use would need live data-health checks, current bid/ask prices, depth, venue fees, execution records and the desk's risk limits. No funding, open-interest, cross-venue, L2, deep-learning or dashboard module is included. The original 2026 findings remain retrospective; this extension does not turn previously inspected observations into an untouched test set.

## Reproduction and evidence

Run `python desk.py --config configs/full.json --research-config configs/desk.json` from the repository root. The summary records source provenance, code hashes, package versions, configuration and execution status. The tables contain yearly results, calibration, censoring, parameter sensitivity, adjusted inference and the modelled trade ledger.
