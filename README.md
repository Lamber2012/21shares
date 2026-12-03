# BTC/USDT Trading Patterns

This is my submission for **Option B** of the 21Shares take-home: find trading patterns in BTC/USDT 1-second candles from January 2023 onwards.

I used Binance Spot data from **1 January 2023 to 5 November 2026** (end exclusive: `2026-11-06T00:00:00Z`). The project covers downloading the data, checking it, and analysing trading activity, volatility and short-term price movements.

AI use (original submission): Tests were primarily developed through prompting; other code was manually structured and AI-reviewed.

**Start here:** [Presentation](presentation/BTC-21shares.pdf) · [Research charts](results/analysis/figures) · [Research tables](results/analysis/tables) · [Quality report](results/quality/quality.json) · [Data dictionary](docs/DATA_DICTIONARY.md)

## Trading-desk update

The supplementary study adds order-capacity forecasts, waiting risk, flow controls and literature-motivated daily momentum. The frozen new-sample evaluation runs through 2 December 2026.

- [Trading-desk brief (PDF)](output/pdf/BTC_Trading_Desk_Brief_EN.pdf)
- [Historical results](results/desk_v2/VALIDATION_NOTE.md) and [frozen holdout results](results/holdout/VALIDATION_NOTE.md)
- [Research design and literature](docs/RESEARCH_DESIGN_V2.md)

AI use (desk extension): Implementation, tests and report preparation used AI assistance.

## What I found

A few results stood out in the full sample:

| Pattern | Result |
|---|---|
| Busy hours | 14:00–16:00 UTC accounts for 13.91% of daily BTC volume and 16.66% of daily realised variance on average. |
| London–New York overlap | Turnover and variance per minute are 1.60× and 1.89× their respective daily averages. |
| Weekends | Median within-week weekend/weekday ratios are 0.463 for BTC volume and 0.548 for daily realised volatility. |
| Volatility clustering | The lag-1 correlation of absolute 1-minute returns is 0.383, while signed-return correlation is near zero. |
| Taker imbalance | Correlation with same-minute returns is 0.421, but only 0.0125 with next-minute returns. |

The overlap effect, absolute-return persistence and lower weekend turnover within regional windows hold up across the three chronological periods under both block-length checks. Short-horizon forecasting is much less convincing: the next-minute imbalance relationship fails the longer-block adjusted test in 2026, and the simple return models do not show a robust MSE improvement in that period.

![Pattern comparisons across periods](results/analysis/figures/14_pattern_stability.png)

These are **observed patterns, not trading signals or claims of profitability**. The 2026 period is a *retrospective* test because I had already inspected some of its data before fixing the validation design.

## How the code works

The pipeline is deliberately split into a few small parts:

| File | What it does |
|---|---|
| `run.py` | CLI, config and task selection |
| `download.py` | Fetches API pages, caches responses, writes daily Parquet files and resumes interrupted downloads |
| `quality.py` | Checks files, timestamps and OHLCV consistency |
| `analysis.py` | Builds aggregates, runs the pattern analysis and validation, and produces charts |
| `scripts/eda.py` | Builds additional descriptive charts from saved analysis tables |
| `tests/test_run.py` | Offline tests for downloads, checks and calculations |

The raw responses are cached before conversion. Data is processed **one day at a time**, saved as Zstd-compressed Parquet, and read back as needed. This keeps memory usage manageable without loading years of second-level data at once. Each daily partition has a receipt recording its source, time range and SHA-256 hash.

The repository includes saved outputs in `results/`. Raw downloads, caches, virtual environments, logs and working files are not committed. New runs write to `reports/`.

## Run it

Tested on Windows using **Python 3.9.21**; supported Python versions are 3.9–3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Activate the environment, or use its Python executable for the commands below (`.venv/bin/python` on macOS/Linux).

```powershell
# See what the one-day demo would request (no API calls)
python run.py --config configs/demo.json plan

# Download and check one day
python run.py --config configs/demo.json run

# Run the complete download and checks
python run.py --config configs/full.json run

# Check files already on disk
python run.py --config configs/full.json check

# Run the research
python analysis.py --config configs/full.json

# Make the extra descriptive charts
python scripts/eda.py

# Offline tests
python -m pytest -q
```

`run` means `fetch` followed by `check`; `fetch` also works on its own. Downloads can resume from cached pages, and completed partitions are reused when their hashes match. Date and path overrides are available with `--start`, `--end`, `--data-dir` and `--report-dir`; analysis also supports `--output-dir`.

The full period requires **at least 122,235 API requests**. At the default pacing, that is roughly **8.49 hours before network latency, retries and processing**. Try `configs/demo.json` first. It tests the pipeline, but a single day cannot reproduce the multi-year findings.

To rebuild only the descriptive figures from committed results, copy `results/analysis/tables/` to `reports/full/analysis/tables/` and run `python scripts/eda.py`.

## Data checks

Source: Binance Spot [`/api/v3/klines`](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md), `BTCUSDT`, `1s`, using `https://data-api.binance.vision` without an API key. Requests use UTC `[start, end)` windows. **REST timestamps are milliseconds**; I convert them to UTC and store timestamps at microsecond precision. The downloader does not import Binance historical ZIP files, which have a different timestamp convention from 2025 onwards.

The checker looks for bad file hashes, missing/duplicate/off-grid/out-of-order timestamps, invalid or inconsistent prices and volumes, bad OHLC ordering, incorrect close times and taker-volume inconsistencies. Zero-volume candles are kept; they are not treated as missing data.

| Full-run check | Result |
|---|---:|
| Daily partitions | 1,405 |
| Expected / observed seconds | 121,392,000 / 121,387,182 |
| Timestamp coverage | 99.996031% |
| Missing seconds | 4,818, all within the known gap |
| Unexpected missing seconds | 0 |
| Zero-volume seconds observed | 8,833,704 |
| Complete analysis days / comparison weeks | 1,404 / 199 |

The final audit is **`WARNING` rather than `PASS`** because of one known gap: `2023-03-24 12:39:42 UTC` to `14:00:00 UTC` (4,818 seconds). The jump is present in a cached REST response, a repeated request and the official daily archive. Binance reported a [spot trading halt](https://www.binance.com/en/blog/from-our-ceo/6789340645608890113) and a [14:00 UTC recovery](https://www.binance.com/en/support/announcement/detail/813a31506e9f478ea8c1058b425df87a).

There are also 4,338 recorded zero-trade/zero-volume candles from 11:27:24 to 12:39:41 UTC, before the missing interval. The published incident information does not explain the difference. The [official daily ZIP](https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-2023-03-24.zip) (checked against its [checksum](https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-2023-03-24.zip.CHECKSUM)) contains the same unique timestamps, plus 36 identical duplicate rows. I kept the REST dataset as the source of record.

The known gap is explicitly allowed as a warning, not filled in. Any other missing timestamps, invalid data or untrusted partitions cause a `FAIL`. Returns do not cross gaps, and analysis stops on `FAIL`.

## Analysis and validation

I use log returns and realised volatility calculated from adjacent seconds. Daily realised volatility is `100 * sqrt(sum(second_log_return ** 2))`, without annualisation. Minute-level returns need two complete adjacent minutes.

For activity patterns, I normalise within each complete UTC day before averaging, so a handful of high-volume days do not dominate the intraday profile. Weekend comparisons use complete Monday–Sunday weeks. Hong Kong, London and New York windows are defined as **09:00–17:00 local time**, including historical daylight-saving rules where applicable. These are *time windows*, **not the actual locations of traders**, and some windows overlap.

For the short-horizon work, I compare signed- and absolute-return autocorrelation and use taker imbalance:

`imbalance = 2 * taker_buy_quote_volume / quote_volume - 1`

Imbalance is undefined when quote volume is zero. I keep its **same-minute association** separate from any relationship with **future** returns. Full-day normalisation and full-sample extreme-day thresholds are descriptive only, not inputs to forecasts.

The forecast exercise is small by design:

| Period | Role |
|---|---|
| 2023–2024 | Fit feature scaling and linear-model parameters |
| 2025 | Choose a model for each horizon using MSE |
| 2026 through 5 November | Retrospective evaluation with the selected training parameters frozen |

I test **1-, 5- and 15-minute horizons**, comparing a training-mean baseline, a return-only linear model and an imbalance-only linear model. Signals use completed minutes, and targets cannot cross gaps or period boundaries. The reported improvement is `100 * (1 - model_MSE / baseline_MSE)`; it is **not a trading P&L**.

Since adjacent forward-return labels overlap, I do not treat each minute as an independent observation. Inference uses circular calendar-block bootstrap with **7/28-day blocks** for daily statistics and **4/8-week blocks** for weekly statistics, **1,999 draws**, seed **42**. The checks use basic bootstrap intervals and approximate centred two-sided p-values; Holm correction is applied across **39 planned checks** per stage and block setting. A finding counts as supported only if the adjusted p-value is below 0.05 and the effect direction agrees under both block lengths. Detailed outputs are in `results/analysis/tables/`, including `inference.csv` (234 checks across stages/settings), `feature_audit.csv`, `forecast_scores.csv` and `forecast_models.csv`.

## Outputs and practical notes

- `results/quality/`: audit, per-day checks and missing intervals
- `results/analysis/tables/`: hourly activity, regional windows, weekend ratios, correlations, forecasts and validation
- `results/analysis/figures/`: the main research charts
- `results/analysis/summary.json`: run details, coverage and analysis settings
- `results/eda/`: distributions, heatmaps, volatility calendar and other descriptive plots

The main analysis produces **22 CSV tables and 14 figures**; EDA adds **3 CSV tables and 5 figures**. Yearly/monthly results use actual data coverage: **2026 is partial**, and November contains only five days.

If a download is interrupted, rerun the same command. If a hard kill leaves `data/<run>/.writer.lock`, make sure its PID is no longer running before deleting the lock. A hash mismatch stops the process; keep the affected file for inspection and rebuild from trusted cached pages. Exit codes are `0` (success or accepted warning), `1` (runtime/config issue), `2` (quality failure or invalid CLI), and `130` (interrupted).

**Limits:** This is one exchange's trade data, not a global BTC tape. Candles do not show order-book depth, spread, trader location or the ordering of individual trades within a second. The persistence estimates do not fully remove intraday seasonality. The extension below evaluates activity inputs for future variance. Post-event recovery analysis remains future research. A genuinely untouched test would require freezing the method **before** collecting new observations.

For API details, see the [Binance REST documentation](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md) and [public market-data FAQ](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md). Source data remains subject to the provider's terms.

## Trading-desk extension

The supplementary study asks whether an order can fit within a deadline and participation cap, how much prices may move while waiting, and whether completed trade flow contains conditional directional information. It runs separately from the original option B analysis and uses the same checked source data.

| Module | Research output |
|---|---|
| Historical trading capacity | Future quote-turnover forecasts, completion probabilities, censored completion times and remaining notional |
| Waiting risk | Future realised variance, absolute returns and buyer/seller adverse price excursions |
| Capacity-risk states | Four states formed from forecasts, with later realised outcomes and threshold sensitivity |
| Conditional flow | Persistent flow, price-flow divergence and five-minute momentum over five future horizons |
| Daily momentum | Literature-motivated 1-, 7- and 28-day long/cash rules, costs, equity curves and benchmark comparisons |

The capacity proxy assumes that an order can receive a fixed share of observed market turnover. Orders range from 100k to 10m USDT, participation caps from 1% to 10%, and deadlines from 5 to 60 minutes. Unfinished orders stay in the denominator. This estimates historical market activity available under an assumption; it does not estimate executable depth, impact or guaranteed fills.

Each evaluation month uses 180 earlier fitting days followed by 28 separate calibration days. Features use completed minutes, labels are purged at every period boundary, and fitted parameters stay fixed during each evaluation month. Decision times are sampled every five minutes. The 15-minute horizon, 1m USDT order and 5% participation cap are fixed reporting choices.

Seasonal capacity forecasts use weekday and UTC hour; simple regressions add recent turnover, trades and variance. Version 2 adds horizon-matched persistence and 30-minute turnover EWMA, retaining both raw point forecasts and calibrated distributions. Risk candidates include recent variance, EWMA and HAR-style features. Calibration uses past forecast errors to estimate probabilities and quantiles. Coverage, zero-mass ties, tail reliability and conditional errors are checked separately; these estimates can deteriorate when market conditions change.

Version 2 has separate fixed inference families: 72 forecast-loss comparisons, 75 flow IC checks, five matched-control return comparisons, five reversal-control MSE comparisons, 15 omnibus state-interaction tests and nine daily momentum comparisons. Tests use 1,999 calendar-block bootstrap draws, 7-day and 28-day blocks, and Holm adjustment within each family, pooled/yearly stage and block setting. Undefined comparisons retain their positions. This does not claim a single overall error rate across every family. Coverage intervals are pointwise diagnostics.

The command audits source files before every run and writes to `reports/full/desk_v2/`. Derived Parquet caches are hash-checked; `--refresh-cache` rebuilds them. `configs/desk.json` specifies the research settings and prevents this historical command from reading beyond the previously inspected sample. Historical results remain retrospective; `desk_holdout.py` provides the separate freeze and evaluation workflow.

`design.json` and `summary.json` record settings, source receipt hashes, code hashes, package versions, sample counts and completion status. The note reports both favourable and unfavourable findings. Detailed tables retain monthly fits, calibration, yearly comparisons, censoring, state sensitivity and the modelled trade ledger. `capacity_conditional_scores.csv` compares forecast errors and completion Brier scores by UTC hour, weekday/weekend and predicted high/low capacity, using paired observations against the seasonal baseline. These grouped comparisons are descriptive. Raw seconds and working caches remain outside Git.

The initial extension reported a 36.99% capacity log-MAE improvement against seasonality, a 0.00465 QLIKE reduction after adding activity, and -0.1978 bp per trade for the fixed persistent-flow long/cash rule before costs. Its preserved outputs are in `results/desk/`. The strengthened experiments assess these findings against more demanding baselines; their current evidence is in `results/desk_v2/`.

The completed version 2 historical run covers 40 monthly evaluation folds and produces 44 tables and 12 figures. Its main qualifications are:

- At 15 minutes, seasonal-plus-recent turnover reduces log-MAE by 3.59% against raw EWMA. The pooled comparison has adjusted support under both block lengths; the 2025 and 2026 comparisons do not.
- HAR plus activity reduces QLIKE by 0.00465, with a 28-day-block interval of [0.00282, 0.00656]. Pooled risk coverage is close to its nominal level, but weekend variance q95 coverage is only 93.39% [92.98%, 93.77%]. These conditional coverage intervals are pointwise diagnostics.
- The fixed flow signal underperforms its matched control at all five delays. Adding flow to the return-only model gives no supported pooled MSE gain. Nine of 15 pooled state-interaction tests have adjusted support, falling to two in 2026.
- At 2 bp round-trip costs, the 1-, 7- and 28-day momentum rules return 62.76%, 45.06% and 151.72% over 1,192 daily intervals. Buy-and-hold returns 175.62%. The 28-day rule has a 33.95% maximum drawdown versus 52.92% for buy-and-hold, but none of the nine paired momentum comparisons has positive support under both adjusted block tests.
- None of the fixed order-review examples passes both illustrative limits. This outcome is retained rather than selecting different examples after evaluation.

Price-flow divergence includes the negative completed-minute return. The new return-only versus return-plus-flow comparison tests the incremental contribution on identical future labels. The matched long/cash experiment pairs each signal with an earlier unused non-signal in the same fold, state, UTC hour and weekday/weekend category, within seven days. Costs and holding exposure match within each pair; unmatched observations remain visible. This is an observational historical control.

Daily momentum is motivated by [Liu and Tsyvinski](https://www.nber.org/papers/w24877) and [Moskowitz, Ooi and Pedersen](https://w4.stern.nyu.edu/facdir/lpederse/papers/TimeSeriesMomentum.pdf). The BTC spot implementation is an adaptation with fixed lookbacks, midnight signals, 00:01 price proxies, long/cash positions and 0-10 bp round-trip cost scenarios. Costs apply to exposure changes. Benchmarks include buy-and-hold, reversed-sign positions and a BTC/cash exposure estimated from past calibration signals. All variants are reported; none is selected using evaluation results.

### Frozen temporal holdout

The candidate interval is `[2026-11-06, 2026-12-03)` UTC. The author confirmed that it had not been used for research, and a metadata-only local inventory found no earlier candidate-period market files. The first-run sequence is:

```powershell
python desk.py --config configs/full.json --research-config configs/desk.json
python desk_holdout.py freeze --confirm-unseen
python run.py --config configs/holdout.json run
python desk_holdout.py evaluate
```

The freeze directory is immutable and the command refuses to overwrite it or label pre-existing candidate data as newly untouched. Exact replay requires the original frozen bundle, acquisition receipts, audited source data and aggregate caches; the evaluation command checks this provenance. The Git repository retains the bundle and result tables, while raw data and working caches stay local. Frozen parameters include actual fitted coefficients, residual distributions, state thresholds, flow controls and momentum benchmark exposure. Code, configuration and the research design are hashed. Evaluation checks these hashes and every new raw page's acquisition timestamp before reading new market values. Git attributes preserve the original entry modules' line endings and the frozen files' exact bytes.

The 27-day holdout is shorter than the minimum four blocks needed for either the 7-day or 28-day inference setting. Its predictive scores, calibration and economic outcomes are descriptive; p-values and confidence intervals remain unavailable when history is insufficient. Once inspected, this interval cannot be relabelled as fresh after another method change.

The run completed with 2,332,800 source seconds, no gaps, 43 result tables and six figures. The actual freeze was created on 3 December 2026 at 10:47:15 UTC, before the first acquisition at 10:47:43 UTC. All 2,349 pages were acquired after freezing, and evaluation used the stored parameters without refitting. This is a previously uninspected historical interval, not a prospective live trading record.

At the primary 15-minute horizon, the capacity candidate reduces log-MAE by 6.54% against raw EWMA. Risk calibration deteriorates: variance q95 coverage is 93.41% overall and 88.80% on weekends; median coverage is 35.26%. These are short-sample observations. All 724 formal inference rows remain `insufficient_blocks`; zero support flags mean that evidence is unavailable, rather than that every hypothesis was tested and rejected.

The momentum experiment has 26 full daily holding intervals. At 2 bp round-trip costs, the 1-, 7- and 28-day rules return -10.42%, -1.07% and 0.00%, versus -21.49% for buy-and-hold. The 28-day rule stays entirely in cash. Its loss avoidance in this interval does not establish stable timing alpha. All predefined windows and controls remain in the published tables.

The frozen implementation omits the first forecast at 6 November 00:00 because the cached historical and new minute aggregates carry different block IDs at their boundary. Forecasts start at 00:05, leaving 7,773 eligible 15-minute decisions. Source seconds are complete. This conservative omission is retained and disclosed; the evaluated code and model bundle were not changed after inspecting the interval.

### Extension files

| File | Role |
|---|---|
| `desk.py` | Capacity and waiting-risk forecasts, calibration, inference and order cases |
| `desk_data.py` | Past-only features and gap-safe forward labels |
| `desk_flow.py` | Flow factors, matched/reversal controls and state interactions |
| `desk_momentum.py` | Daily momentum portfolios, costs and benchmark comparisons |
| `desk_holdout.py` | Actual model freeze, acquisition checks and replay |
| `desk_charts.py` | Research figures |

Run historical research with `python desk.py --config configs/full.json --research-config configs/desk.json`. The complete offline suite passed 185 tests.

`results/desk_v2/` contains 44 historical tables, 12 figures and the frozen bundle. `results/holdout/` contains 43 tables and six figures. The initial extension remains in `results/desk/`.
