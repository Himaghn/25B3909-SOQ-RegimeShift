# 25B3909-SOQ-RegimeShift

# RegimeShift: HMM-Based Market Regime Detection & Portfolio Optimization

A system that detects the Indian equity market's hidden "regime" (Bull, Correction, or Crisis) using a Hidden Markov Model (HMM), and reallocates a NIFTY / Gold / Bond portfolio to match — validated with walk-forward testing to avoid lookahead bias, and backtested with transaction costs against static benchmarks.

## What this does

1. Pulls daily prices for Nifty 50, gold, government bonds, and India VIX.
2. Calculates momentum, volatility, and drawdown features from NIFTY's price history.
3. Fits a 3-state Gaussian HMM to detect Bull / Correction / Crisis regimes.
4. Solves a per-regime convex portfolio optimization (cvxpy) to pick the weights of different assets.
5. Validates everything with expanding-window walk-forward testing — at no step does the model see the data from the future.
6. Backtests the resulting strategy, with transaction costs, against static 60/40 and equal-weight benchmarks.

## Data & assets

|    Asset   |       Ticker       |            Role            |

|   Equity   | `^NSEI` (Nifty 50) |           Growth           |
|    Gold    |    `GOLDBEES.NS`   |        Diversifier         |
|    Bonds   |   `LTGILTBEES.NS`  |         Defensive          |
| Volatility |    `^INDIAVIX`     | Fear gauge / feature input |

**Why `LTGILTBEES.NS` and not a more obvious cash-like fund:** we initially tested `LIQUIDBEES.NS`, but its annualized volatility was ~1% — it's an overnight/cash proxy, not a real bond, and wouldn't behave the way a "bonds" leg should in a regime-shift story. `LTGILTBEES.NS` (long-duration gilt) has ~16% annualized volatility and reacts to real rate-hike cycles (visible in 2022). The tradeoff: it only trades reliably from **2020 onward** — much data is not available prior to that (fewer than 40% of expected trading days in 2018-2019), so the full dataset starts **2020-01-02** rather than 2015. Momentum, volatility, and drawdown features are still computed from NIFTY's full 2015+ history first, so the 63-day rolling windows have enough buffer to not lose the actual COVID crash dates once the dataset is trimmed to 2020+.

## Regime detection

A 3-state Gaussian HMM is fit on four features: 63-day momentum, 21-day volatility, India VIX, and drawdown-from-peak. States are fit with **10 random restarts, keeping the best log-likelihood** — only a single fit can converge on a bad local optimum (I saw this directly: one run produced two near-duplicate "calm" states instead of three meaningfully different ones).

Raw HMM states (0/1/2) are mapped to labels post-hoc: the highest-volatility state is always **Crisis**; of the remaining two, the higher-volatility one is **Correction**, the calmer one is **Bull**. I deliberately did *not* name the middle state "Bear" using momentum sign — when I did this in an earlier iteration, it gave really bad results, labeling a genuine
6-month rally as "Bear" simply because it was less bullish than the other state in that fold. "Correction" is a more honest name: this 2020-2026 window never contained a sustained bear market outside COVID, so the model is describing what's actually in the data rather than a label assumed to exist.

## Avoiding lookahead bias

- **Walk-forward validation**: expanding windows (min. 500 days training, 126-day test blocks), 9 folds total. The scaler, the HMM, and the portfolio optimizer are all refit from scratch every fold, using only that fold's training data.
- **Regime identity is re-derived every fold** — HMM state numbers don't carry meaning across refits, so "which state means Crisis" is recomputed fresh each time, never reused from a previous fold.
- All 2020 data (~500 days) is training-only in every fold and never receives an out-of-sample regime label — meaning the Crisis detector was trained on the COVID crash but **never tested out-of-sample against a real crisis-scale event**, since none occurred later in this window. This is a genuine limitation, not an oversight.

## Portfolio optimization

Each regime gets its own cvxpy problem: maximize expected return subject to a volatility ceiling (rather than the more common "maximize return minus a risk penalty" approach). I started with the penalty-based version but found the arbitrary
`risk_aversion` coefficients dominated the result more than the underlying return/risk tradeoff did. The volatility-ceiling version is more interpretable: each regime is allowed up to a fixed multiple of its own minimum-achievable risk — **1.6x for Bull, 1.3x for Correction, 1.1x (near risk-minimal) for Crisis.**

Two additional constraints, both of wehich are deliberate risk-management choices rather than outputs of the data:
- **Max 60% in any single asset** — without this, the optimizer repeatedly produced corner solutions (e.g. 90%+ gold), because gold had the best raw risk-adjusted return across most of this sample.
- **Minimum bond allocation** in Correction (20%) and Crisis (30%) — added because the optimizer otherwise assigned bonds 0% in nearly every regime, since bonds' raw return (not risk-adjusted return) was consistently the lowest of the three assets.

**Shrinkage**: regime-specific mean returns and covariances are blended 60/40 with the fold's overall statistics, to reduce overreaction to small samples — Crisis regimes sometimes had as few as ~55-70 days of training data in a fold.

**Regime persistence filter**: the strategy only switches its *effective* regime after a new label holds for 5 consecutive days, reducing whipsaw-driven rebalancing.

## Validation discipline (dev / holdout split)

To avoid quietly overfitting hyperparameters to the backtest (the brief explicitly warns against this), the last 2 folds (~193 days, Sept 2025–Jul 2026) were held out and never used while tuning shrinkage strength, volatility multipliers, or bond floors. Those were tuned only against the earlier "dev" period. The holdout was evaluated exactly once, after tuning was finished, and is reported below without further adjustment.

## Results

**Dev period (2022-01-24 to 2025-09-25):**

|              |  Sharpe |Sortino| Max DD | Calmar |

|   Strategy   |   1.53  | 2.22  | -9.7%  |  1.50  |
|    60/40     |   0.99  | 1.31  | -10.7% |  0.82  |
| Equal-weight |   1.98  | 2.86  | -6.9%  |  1.96  |

**Holdout period (2025-09-26 to 2026-07-15, never used for tuning):**

|              | Sharpe | Sortino | Max DD | Calmar |

|   Strategy   |  0.74  |   0.82  | -18.9% |  0.89  |
|    60/40     | -0.09  |  -0.12  | -9.9%  | -0.08  |
| Equal-weight |  0.63  |   0.72  | -12.8% |  0.71  |

**Transaction cost impact (full period, 7.5bps per rebalance, 21 rebalances total):** Sharpe 1.155 (with costs) vs. 1.171 (without) — costs reduce total return by **0.92%** over the full ~4.5-year backtest. This is low, because the persistence filter kept turnover down.

**Honest interpretation:** the strategy clearly and consistently beats a static 60/40 portfolio. Its comparison to naive equal-weighting is mixed and **reverses direction** between the dev and holdout periods — losing on every metric in dev, winning on Sharpe/Sortino/Calmar (though not max drawdown) in holdout. Given how small each window is, the best inference from this reversal is that the comparison is sensitive to which specific market episodes fall in each window, rather than a stable, reliable edge in either direction.

## Sensitivity check

I tested whether the risk constraints above (bond floors, volatility multipliers) were overly conservative, by rerunning the dev-period backtest with looser settings (half the bond floors, ~1.5-2x the volatility headroom). The looser variant **underperformed on every risk-adjusted metric** (Sharpe 1.44 vs. 1.53, Calmar 1.35 vs. 1.50), suggesting the conservative settings weren't costing meaningful return.

## Why the strategy doesn't clearly beat equal-weight: a likely explanation

Correlation matrices computed separately for every regime (Bull, Correction, Crisis) showed **weak cross-asset correlation throughout — never exceeding 0.17 in magnitude**. Mean-variance optimization's edge over naive equal-weighting comes from exploiting correlation structure; with correlations this weak in every regime I measured, there is limited real diversification benefit for any optimizer — conservative or aggressive — to find. This is consistent with the well-documented "1/N puzzle" (DeMiguel, Garlappi & Uppal), where naive equal-weighting frequently beats optimized portfolios out-of-sample, particularly with limited estimation data.

## Known limitations

- Crisis-regime detection was trained on the 2020 COVID crash but never tested out-of-sample against a real crisis-scale event, since the 2022-2026 window contained none.
- Regime-specific statistics, especially for Crisis (as few as ~55-70 days per fold), are inherently noisy despite shrinkage.
- Momentum-based features lag real turning points by construction — one drawdown episode (Sept-Dec 2024) was labeled "Bull" while price was actively falling, likely because trailing 63-day momentum hadn't yet caught up.
- The bond ETF's limited trading history (reliable only from 2020) constrains the overall dataset to ~5.5 years, and specifically prevents testing regime detection against pre-2020 market history.
- "60/40" benchmark uses NIFTY/BOND only (gold excluded), per the standard meaning of the term.

## Reproducing this

Requires: `numpy`, `pandas`, `yfinance`, `matplotlib`, `cvxpy`, `hmmlearn`, `scikit-learn`. Run the single script top to bottom — it downloads fresh data through the current date, so results will extend slightly further than the dates shown above on a later run.
