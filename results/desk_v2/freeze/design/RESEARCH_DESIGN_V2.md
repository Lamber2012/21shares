# Validation design and literature

The existing sample, 1 January 2023 through 5 November 2026, has already been inspected. All research on that interval is retrospective. This design fixes the additional experiments before opening the candidate holdout, 6 November through 2 December 2026. No variant is selected using holdout performance.

## Capacity and waiting risk

Capacity candidates are evaluated against an unconditional baseline, weekday/UTC-hour seasonality, horizon-matched persistence and turnover EWMA. Persistence projects the turnover of the immediately preceding window of the same length. EWMA uses a fixed 30-minute half-life and scales its per-minute estimate to the forecast horizon. Raw point forecasts and forecasts calibrated with earlier residuals are both retained.

The forecast family contains 72 comparisons: 18 per horizon at 5, 15, 30 and 60 minutes. These include candidate log-MAE against raw and calibrated persistence/EWMA, completion Brier scores against calibrated baselines, and the original seasonal and variance comparisons. Candidate and baseline use identical valid observations. There is no best-window or best-baseline selection on the evaluation data.

Risk calibration reports strict and inclusive coverage at the 50th, 90th and 95th percentiles. Their difference records probability mass at a predicted quantile, including zero adverse movement. Overall results cover all horizons; additional day-type, predicted-risk and tail-probability groups use the primary 15-minute horizon. Bin definitions use earlier calibration predictions or fixed probability intervals. Calendar-block confidence intervals are pointwise diagnostics. An interval containing nominal coverage is not proof that a risk model is calibrated.

QLIKE is `log(predicted variance) + realised variance / predicted variance`, with variance measured in squared basis points. Tables show both raw loss levels, their intervals and paired differences. QLIKE changes are not percentage returns or execution-cost savings. Waiting-risk quantiles and realised exceedances provide a separate interpretation in basis points of adverse price movement.

## Flow controls and conditional effects

The original three factors and 75 Pearson IC checks remain unchanged.

- A fixed persistent-flow long/cash signal is paired with an earlier unused non-signal opportunity in the same evaluation fold, predicted state, UTC hour and weekday/weekend category, within seven days. Matching uses no future return values. Both members receive the same notional, 60-second holding period, entry delay and round-trip cost. Unmatched signals remain visible. This is an observational historical control, not a causal comparison or a directly executable benchmark policy.
- A completed-return model is compared with a completed-return-plus-imbalance model, fitted on earlier observations and evaluated on identical future returns. Five paired MSE comparisons test incremental flow information beyond simple return reversal. The original divergence includes a negative current-return component; its standalone IC does not isolate flow information.
- Fifteen omnibus interaction tests cover three factors and five horizons. Each tests equality of the four state-specific slopes with state-specific intercepts. Factor scales use historical fitting observations. A centred calendar-block maximum statistic accounts for the three contrasts to the low-capacity/low-risk reference state. Individual contrast intervals remain descriptive.

The matched-return family contains five delay comparisons. Identical assumed costs cancel in paired incremental returns; cost scenarios are not counted as separate confirmation tests. The reversal-control and interaction families contain five and fifteen tests respectively. Holm adjustment is applied separately to each stated family within each pooled/yearly stage and block setting. This does not claim a single global error rate across all research families or stages.

## Momentum literature and implementation

| Source | Evidence relevant to the hypothesis | Application here |
|---|---|---|
| Liu and Tsyvinski, *Risks and Returns of Cryptocurrency*, NBER WP 24877 (2018); RFS 34(6), 2021 | Investigates own-return momentum at daily and weekly frequencies in an earlier cryptocurrency sample | Fixed one-day and seven-day return-sign signals |
| Moskowitz, Ooi and Pedersen, *Time Series Momentum*, JFE 104(2), 2012 | Studies own-return persistence over monthly horizons across liquid futures; its main strategy uses a 12-month lookback | A fixed 28-day signal provides a slower BTC trend comparison; this is an adaptation, not a replication |
| Liu, Tsyvinski and Wu, *Common Risk Factors in Cryptocurrency*, Journal of Finance 77(2), 2022 | Studies cross-sectional market, size and momentum factors across cryptocurrencies | Context only: one BTC pair cannot reproduce the multi-asset cross-sectional strategy |

Sources: [Liu and Tsyvinski](https://www.nber.org/papers/w24877), [Moskowitz, Ooi and Pedersen](https://w4.stern.nyu.edu/facdir/lpederse/papers/TimeSeriesMomentum.pdf), [Liu, Tsyvinski and Wu](https://www.nber.org/papers/w25882).

The separate BTC momentum experiment fixes lookbacks at 1, 7 and 28 completed UTC days. A positive return gives a long position; otherwise the strategy holds cash. There is no shorting or leverage. Signals are formed at midnight and use the next 00:01 UTC minute opening price as a delayed execution proxy. Cash earns zero interest. The position is carried until the next daily rebalance, with costs charged on changes in exposure rather than on every unchanged day. The last position is liquidated within the evaluated price series.

Benchmarks are buy-and-hold, a reversed-sign rule and a BTC/cash mix whose fixed exposure is estimated from the earlier calibration-period long frequency. The last benchmark is set using past data; its realised exposure need not exactly match the strategy. Reports show both exposures. No evaluation-period scaling is used to force a match.

Round-trip cost scenarios are 0, 1, 2, 5 and 10 bp; one-way changes pay half that rate. The primary inferential scenario is 2 bp. A separate nine-test family compares three lookbacks against three benchmarks using paired daily net returns. Equity curves, turnover, exposure, drawdown and descriptive Sharpe ratios are retained for all variants. Reported profitability is not automatically incremental alpha.

A holding interval may cross adjacent evaluation-month boundaries so the portfolio remains continuous. Benchmark fitting uses past signal frequencies, without forward-return labels. Intervals are still excluded when they cross an actual data gap or the overall historical/holdout endpoint. The frozen 27-day holdout can supply at most 26 full 00:01-to-00:01 daily intervals. Published historical effects do not establish persistence in this sample, and these implementations differ from the original papers' portfolios and execution assumptions.

## Fixed decision examples

Historical examples use 5 and 10 October 2026 at 08:00 and 14:00 UTC. Holdout examples use 6, 7, 8 and 9 November at 14:00 UTC. Times are fixed before evaluating the new experiments, without selecting successful outcomes.

Each example reviews a 1m USDT order at 5% participation across the four deadlines. Illustrative limits require at least 80% predicted capacity completion probability and at most 30 bp predicted 95th-percentile adverse movement. These are research assumptions, not actual desk mandates. The first deadline passing both limits is recorded; if none passes, the output flags a capacity/risk review. Subsequent turnover and price excursions are shown separately and never determine the decision.

## Frozen temporal holdout

The author confirmed that the candidate interval had not been used for research. A metadata-only inventory found no local source partitions or research coverage after 5 November. This records the available evidence; it cannot independently verify external observation history.

Freeze one model bundle with a historical information cutoff of 6 November 00:00 UTC: 180 fitting days ending 9 October, followed by 28 calibration days ending 6 November. The manifest records the actual snapshot creation time separately. Save fitted coefficients, historical profiles, full residual distributions, probability-bin edges, state thresholds, flow controls and momentum benchmark exposures. Code, settings, the model bundle, this design and source provenance receive checksums before any new market values are requested. Holdout evaluation loads the bundle without refitting. Past-only rolling features may update as new observations arrive.

The block lengths remain 7 and 28 calendar days, with 1,999 bootstrap draws and seed 42. At least four blocks of usable days are required. The 27-day candidate interval is too short for either setting, so its inferential outputs must retain `insufficient_blocks`; point estimates, realised outcomes and descriptive calibration are still reported. No block length, strategy, threshold or endpoint is changed to obtain significance.
