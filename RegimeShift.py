import datetime
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import cvxpy as cp
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 1: Download data
# ============================================================
tickers = ["^NSEI", "GOLDBEES.NS", "LTGILTBEES.NS", "^INDIAVIX"]
end_date = datetime.date.today().isoformat()
raw = yf.download(tickers, start="2015-01-01", end=end_date, progress=False, auto_adjust=True)

close_prices = raw["Close"].copy()
close_prices.columns.name = None
close_prices = close_prices.rename(columns={
    "^NSEI": "NIFTY", "GOLDBEES.NS": "GOLD",
    "LTGILTBEES.NS": "BOND", "^INDIAVIX": "VIX",
})

# ============================================================
# STEP 2: Align assets, build returns (bond data starts ~2018)
# ============================================================
master_prices = close_prices.dropna()
asset_returns = np.log(master_prices[["NIFTY", "GOLD", "BOND"]]).diff().dropna()

# ============================================================
# STEP 3: Features — built from FULL NIFTY history (since 2015)
# ============================================================
nifty_price_full = close_prices["NIFTY"].dropna()
mom_63d_full = nifty_price_full.pct_change(63)
vol_21d_full = np.log(nifty_price_full).diff().rolling(21).std() * np.sqrt(252)
drawdown_full = (nifty_price_full / nifty_price_full.cummax()) - 1

feature_block = pd.DataFrame({
    "mom_63d": mom_63d_full,
    "vol_21d": vol_21d_full,
    "drawdown": drawdown_full,
})

master_df = asset_returns.join(master_prices["VIX"], how="inner")
master_df = master_df.join(feature_block, how="inner").dropna()
master_df = master_df[master_df.index >= "2020-01-01"]
features_df = master_df.copy()

print(f"Dataset: {features_df.shape[0]} rows, "
      f"{features_df.index.min().date()} to {features_df.index.max().date()}")

feature_cols = ["mom_63d", "vol_21d", "VIX", "drawdown"]
asset_cols = ["NIFTY", "GOLD", "BOND"]

# ============================================================
# Reusable: multi-seed HMM fit
# ============================================================
def fit_best_hmm(X_scaled, n_components=3, n_seeds=10, covariance_type="diag"):
    best_model, best_score = None, -np.inf
    for seed in range(n_seeds):
        m = hmm.GaussianHMM(n_components=n_components, covariance_type=covariance_type,
                             n_iter=1000, random_state=seed)
        m.fit(X_scaled)
        score = m.score(X_scaled)
        if score > best_score:
            best_score, best_model = score, m
    return best_model

def label_states(stats_df):
    crisis_id = stats_df["vol_21d"].idxmax()
    remaining = stats_df.drop(index=crisis_id)
    correction_id = remaining["vol_21d"].idxmax()
    bull_id = remaining["vol_21d"].idxmin()
    return {crisis_id: "Crisis", correction_id: "Correction", bull_id: "Bull"}

# ============================================================
# Full-sample HMM fit (exploratory — trained and evaluated on
# the same data, so NOT used as the graded/backtest result)
# ============================================================
X_scaled_full = StandardScaler().fit_transform(features_df[feature_cols].values)
full_model = fit_best_hmm(X_scaled_full)
features_df["regime"] = full_model.predict(X_scaled_full)

full_stats = features_df.groupby("regime")[feature_cols].mean()
full_mapping = label_states(full_stats)
features_df["regime_label"] = features_df["regime"].map(full_mapping)

print("\n--- Full-sample regime detection (exploratory only) ---")
print(features_df["regime_label"].value_counts())
print("\nTransition matrix (rows=from, cols=to):\n", np.round(full_model.transmat_, 3))

fig, ax = plt.subplots(figsize=(14, 5))
price_line = master_prices["NIFTY"].reindex(features_df.index)
ax.plot(features_df.index, price_line, color="black", linewidth=0.8)
label_colors = {"Bull": "tab:blue", "Correction": "tab:orange", "Crisis": "tab:red"}
for label, color in label_colors.items():
    mask = features_df["regime_label"] == label
    ax.fill_between(features_df.index, price_line.min(), price_line.max(),
                     where=mask.values, color=color, alpha=0.3, label=label)
ax.legend()
ax.set_title("NIFTY price with HMM-inferred regimes (full-sample, exploratory)")
plt.tight_layout()
plt.show()

# ============================================================
# Reusable: walk-forward splits, target-vol optimizer, shrinkage
# ============================================================
def expanding_walk_forward_splits(n_obs, min_train_size=500, test_size=126):
    splits = []
    start_test = min_train_size
    while start_test < n_obs:
        train_idx = np.arange(0, start_test)
        test_idx = np.arange(start_test, min(start_test + test_size, n_obs))
        if len(test_idx) == 0:
            break
        splits.append((train_idx, test_idx))
        start_test += test_size
    return splits

def min_variance_weights(cov_matrix, max_weight=0.6, min_bond_weight=0.0):
    n = cov_matrix.shape[0]
    w = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(w, cov_matrix))
    constraints = [cp.sum(w) == 1, w >= 0, w <= max_weight]
    if min_bond_weight > 0:
        constraints.append(w[2] >= min_bond_weight)
    problem = cp.Problem(objective, constraints)
    problem.solve()
    if problem.status != "optimal":
        return np.array([1 / n] * n), None
    return w.value, np.sqrt(problem.value)

def optimize_portfolio_target_vol(mean_returns, cov_matrix, target_vol, max_weight=0.6, min_bond_weight=0.0):
    n = len(mean_returns)
    w = cp.Variable(n)
    objective = cp.Maximize(mean_returns @ w)
    constraints = [cp.sum(w) == 1, w >= 0, w <= max_weight,
                   cp.quad_form(w, cov_matrix) <= target_vol ** 2]
    if min_bond_weight > 0:
        constraints.append(w[2] >= min_bond_weight)
    problem = cp.Problem(objective, constraints)
    problem.solve()
    if problem.status != "optimal":
        mv_weights, _ = min_variance_weights(cov_matrix, max_weight, min_bond_weight)
        return mv_weights
    return w.value

def shrunk_stats(subset, full_train, asset_cols, mean_shrinkage=0.4, cov_shrinkage=0.4):
    regime_mean = subset[asset_cols].mean()
    overall_mean = full_train[asset_cols].mean()
    blended_mean = (mean_shrinkage * overall_mean + (1 - mean_shrinkage) * regime_mean).values * 252

    regime_cov = subset[asset_cols].cov()
    overall_cov = full_train[asset_cols].cov()
    blended_cov = (cov_shrinkage * overall_cov + (1 - cov_shrinkage) * regime_cov).values * 252
    return blended_mean, blended_cov

MIN_BOND = {"Bull": 0.0, "Correction": 0.20, "Crisis": 0.30}
VOL_MULTIPLIER = {"Bull": 1.6, "Correction": 1.3, "Crisis": 1.1}

# ============================================================
# Walk-forward regime detection + fold-local portfolio weights.
# Nothing here ever uses data from outside its own fold's
# training window — this is the actual valid evaluation.
# ============================================================
n_obs = len(features_df)
splits = expanding_walk_forward_splits(n_obs, min_train_size=500, test_size=126)
print(f"\n--- Walk-forward regime detection + fold-local portfolio weights ({len(splits)} folds) ---")

daily_records = []

for fold_num, (train_idx, test_idx) in enumerate(splits):
    train_slice = features_df.iloc[train_idx]
    test_slice = features_df.iloc[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_slice[feature_cols].values)
    X_test_scaled = scaler.transform(test_slice[feature_cols].values)

    model = fit_best_hmm(X_train_scaled, n_seeds=5)

    train_states = model.predict(X_train_scaled)
    train_with_state = train_slice.copy()
    train_with_state["state"] = train_states
    fold_stats = train_with_state.groupby("state")[feature_cols].mean()
    mapping = label_states(fold_stats)
    train_with_state["regime_label"] = train_with_state["state"].map(mapping)

    fold_weights = {}
    for label in ["Bull", "Correction", "Crisis"]:
        subset = train_with_state[train_with_state["regime_label"] == label]
        if len(subset) < 30:
            fold_weights[label] = np.array([1 / 3, 1 / 3, 1 / 3])
        else:
            mean_returns, cov_matrix = shrunk_stats(subset, train_with_state, asset_cols)
            _, min_vol = min_variance_weights(cov_matrix, min_bond_weight=MIN_BOND[label])
            if min_vol is None:
                fold_weights[label] = np.array([1 / 3, 1 / 3, 1 / 3])
            else:
                target_vol = min_vol * VOL_MULTIPLIER[label]
                fold_weights[label] = optimize_portfolio_target_vol(
                    mean_returns, cov_matrix, target_vol, min_bond_weight=MIN_BOND[label])
    fold_weights["Unknown"] = np.array([1 / 3, 1 / 3, 1 / 3])

    test_states = model.predict(X_test_scaled)
    test_labels = [mapping.get(s, "Unknown") for s in test_states]

    for date, label in zip(test_slice.index, test_labels):
        daily_records.append((date, label, fold_weights))

    print(f"Fold {fold_num+1}/{len(splits)}: test regime counts = "
          f"{pd.Series(test_labels).value_counts().to_dict()}")

oos_df = pd.DataFrame([(d, l) for d, l, w in daily_records],
                       columns=["date", "regime_label"]).set_index("date")

fig, ax = plt.subplots(figsize=(14, 5))
price_line = master_prices["NIFTY"].reindex(oos_df.index)
ax.plot(oos_df.index, price_line, color="black", linewidth=0.8)
label_colors_oos = {"Bull": "tab:blue", "Correction": "tab:orange", "Crisis": "tab:red", "Unknown": "gray"}
for label, color in label_colors_oos.items():
    mask = oos_df["regime_label"] == label
    ax.fill_between(oos_df.index, price_line.min(), price_line.max(),
                     where=mask.values, color=color, alpha=0.3, label=label)
ax.legend()
ax.set_title("NIFTY price with WALK-FORWARD (out-of-sample) regimes")
plt.tight_layout()
plt.show()

# ============================================================
# Regime persistence filter
# ============================================================
def apply_persistence(daily_records, min_persistence=5):
    smoothed = []
    current_regime = daily_records[0][1]
    candidate_regime, candidate_count = None, 0

    for date, raw_label, fold_weights_dict in daily_records:
        if raw_label == current_regime:
            candidate_regime, candidate_count = None, 0
        else:
            if raw_label == candidate_regime:
                candidate_count += 1
            else:
                candidate_regime, candidate_count = raw_label, 1
            if candidate_count >= min_persistence:
                current_regime = candidate_regime
                candidate_regime, candidate_count = None, 0
        smoothed.append((date, current_regime, fold_weights_dict[current_regime]))
    return smoothed

daily_records_smoothed = apply_persistence(daily_records, min_persistence=5)

# ============================================================
# Dev / holdout split — tuning only ever happens against dev
# ============================================================
test_days_per_fold = [len(test_idx) for _, test_idx in splits]
holdout_fold_count = 2
holdout_size = sum(test_days_per_fold[-holdout_fold_count:])
holdout_start_idx = len(daily_records_smoothed) - holdout_size

dev_records = daily_records_smoothed[:holdout_start_idx]
holdout_records = daily_records_smoothed[holdout_start_idx:]

# ============================================================
# Backtest engine + performance metrics
# ============================================================
def run_backtest(records, features_df, asset_cols, txn_cost_bps=7.5):
    returns, dates, turnover_log = [], [], []
    prev_weights = None
    for date, label, weights in records:
        day_return = (features_df.loc[date, asset_cols].values * weights).sum()
        cost = 0.0
        if prev_weights is not None:
            turnover = np.abs(weights - prev_weights).sum()
            if turnover > 1e-6:
                cost = turnover * (txn_cost_bps / 10000)
                turnover_log.append(turnover)
        returns.append(day_return - cost)
        dates.append(date)
        prev_weights = weights
    return pd.Series(returns, index=dates), turnover_log

def perf_metrics(returns, freq=252):
    ann_return = returns.mean() * freq
    ann_vol = returns.std() * np.sqrt(freq)
    sharpe = ann_return / ann_vol
    downside = returns[returns < 0]
    sortino = ann_return / (downside.std() * np.sqrt(freq)) if len(downside) > 0 else np.nan
    equity = (1 + returns).cumprod()
    max_dd = (equity / equity.cummax() - 1).min()
    calmar = ann_return / abs(max_dd) if max_dd != 0 else np.nan
    return {"Sharpe": sharpe, "Sortino": sortino, "MaxDD": max_dd, "Calmar": calmar}

# ============================================================
# Development-period performance (all tuning happens here)
# ============================================================
strat_series, turnover_log = run_backtest(dev_records, features_df, asset_cols)
oos_asset_returns = features_df.loc[strat_series.index, asset_cols]
bench_6040 = oos_asset_returns[["NIFTY", "BOND"]].dot([0.6, 0.4])
bench_eq = oos_asset_returns.dot([1 / 3, 1 / 3, 1 / 3])

print("\n--- Development-period performance ---")
print("Strategy:", perf_metrics(strat_series))
print("60/40 benchmark:", perf_metrics(bench_6040))
print("Equal-weight benchmark:", perf_metrics(bench_eq))

fig, ax = plt.subplots(figsize=(14, 5))
(1 + strat_series).cumprod().plot(ax=ax, label="Regime strategy (net of costs)")
(1 + bench_6040).cumprod().plot(ax=ax, label="60/40 (NIFTY/BOND)")
(1 + bench_eq).cumprod().plot(ax=ax, label="Equal-weight")
ax.legend()
ax.set_title("Development period: strategy vs benchmarks")
plt.tight_layout()
plt.show()

# ============================================================
# Holdout evaluation — run once, report as-is, no re-tuning
# ============================================================
RUN_HOLDOUT_EVAL = True

if RUN_HOLDOUT_EVAL:
    holdout_strat, holdout_turnover = run_backtest(holdout_records, features_df, asset_cols)
    holdout_assets = features_df.loc[holdout_strat.index, asset_cols]
    holdout_6040 = holdout_assets[["NIFTY", "BOND"]].dot([0.6, 0.4])
    holdout_eq = holdout_assets.dot([1 / 3, 1 / 3, 1 / 3])

    print("\n--- Holdout-period performance (final check) ---")
    print("Strategy:", perf_metrics(holdout_strat))
    print("60/40 benchmark:", perf_metrics(holdout_6040))
    print("Equal-weight benchmark:", perf_metrics(holdout_eq))

# ============================================================
# Transaction cost impact (with vs without), full OOS period
# ============================================================
full_oos_records = dev_records + holdout_records

strat_with_costs, turnover_with = run_backtest(full_oos_records, features_df, asset_cols, txn_cost_bps=7.5)
strat_no_costs, _ = run_backtest(full_oos_records, features_df, asset_cols, txn_cost_bps=0)

print("\n--- Transaction cost impact ---")
print("WITH costs:   ", perf_metrics(strat_with_costs))
print("WITHOUT costs:", perf_metrics(strat_no_costs))

final_with = (1 + strat_with_costs).cumprod().iloc[-1]
final_without = (1 + strat_no_costs).cumprod().iloc[-1]
print(f"Final portfolio value: WITH costs = {final_with:.3f}x, WITHOUT costs = {final_without:.3f}x")
print(f"Cost drag on total return: {(final_without - final_with) / final_without * 100:.2f}%")

fig, ax = plt.subplots(figsize=(14, 5))
(1 + strat_with_costs).cumprod().plot(ax=ax, label="Strategy (with 7.5bps costs)")
(1 + strat_no_costs).cumprod().plot(ax=ax, label="Strategy (no costs)")
ax.legend()
ax.set_title("Full out-of-sample: cost impact on strategy returns")
plt.tight_layout()
plt.show()

# ============================================================
# Performance summary table
# ============================================================
full_oos_dates = strat_with_costs.index
oos_asset_returns_full = features_df.loc[full_oos_dates, asset_cols]
bench_6040_full = oos_asset_returns_full[["NIFTY", "BOND"]].dot([0.6, 0.4])
bench_eq_full = oos_asset_returns_full.dot([1 / 3, 1 / 3, 1 / 3])

summary = pd.DataFrame({
    "Strategy (with costs)": perf_metrics(strat_with_costs),
    "60/40": perf_metrics(bench_6040_full),
    "Equal-weight": perf_metrics(bench_eq_full),
}).T
summary["Turnover"] = [np.sum(turnover_with), np.nan, np.nan]
print("\n--- Performance summary ---")
print(summary.round(3))

# ============================================================
# SUPPLEMENTARY: sensitivity check on constraint tightness.
# Not part of the core pipeline — set to True to reproduce.
# ============================================================
RUN_SENSITIVITY_CHECK = False

if RUN_SENSITIVITY_CHECK:
    def run_regime_pipeline(min_bond_dict, vol_mult_dict, n_seeds=5):
        records = []
        for fold_num, (train_idx, test_idx) in enumerate(splits):
            train_slice = features_df.iloc[train_idx]
            test_slice = features_df.iloc[test_idx]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(train_slice[feature_cols].values)
            X_test_scaled = scaler.transform(test_slice[feature_cols].values)

            model = fit_best_hmm(X_train_scaled, n_seeds=n_seeds)

            train_states = model.predict(X_train_scaled)
            train_with_state = train_slice.copy()
            train_with_state["state"] = train_states
            fold_stats = train_with_state.groupby("state")[feature_cols].mean()
            mapping = label_states(fold_stats)
            train_with_state["regime_label"] = train_with_state["state"].map(mapping)

            fold_weights = {}
            for label in ["Bull", "Correction", "Crisis"]:
                subset = train_with_state[train_with_state["regime_label"] == label]
                if len(subset) < 30:
                    fold_weights[label] = np.array([1 / 3, 1 / 3, 1 / 3])
                else:
                    mean_returns, cov_matrix = shrunk_stats(subset, train_with_state, asset_cols)
                    _, min_vol = min_variance_weights(cov_matrix, min_bond_weight=min_bond_dict[label])
                    if min_vol is None:
                        fold_weights[label] = np.array([1 / 3, 1 / 3, 1 / 3])
                    else:
                        target_vol = min_vol * vol_mult_dict[label]
                        fold_weights[label] = optimize_portfolio_target_vol(
                            mean_returns, cov_matrix, target_vol, min_bond_weight=min_bond_dict[label])
            fold_weights["Unknown"] = np.array([1 / 3, 1 / 3, 1 / 3])

            test_states = model.predict(X_test_scaled)
            test_labels = [mapping.get(s, "Unknown") for s in test_states]
            for date, label in zip(test_slice.index, test_labels):
                records.append((date, label, fold_weights))
        return records

    MIN_BOND_AGGRESSIVE = {"Bull": 0.0, "Correction": 0.10, "Crisis": 0.15}
    VOL_MULTIPLIER_AGGRESSIVE = {"Bull": 2.5, "Correction": 2.0, "Crisis": 1.5}

    print("\nRunning sensitivity check (refits all folds again, takes a minute)...")
    records_aggressive = run_regime_pipeline(MIN_BOND_AGGRESSIVE, VOL_MULTIPLIER_AGGRESSIVE)
    records_aggressive_smoothed = apply_persistence(records_aggressive, min_persistence=5)
    dev_records_aggressive = records_aggressive_smoothed[:holdout_start_idx]
    strat_aggressive, turnover_aggressive = run_backtest(dev_records_aggressive, features_df, asset_cols)

    print("\n--- Sensitivity check: dev period, original vs. looser constraints ---")
    comparison = pd.DataFrame({
        "Original (conservative)": perf_metrics(strat_series),
        "Aggressive (looser constraints)": perf_metrics(strat_aggressive),
    }).T
    comparison["Turnover"] = [np.sum(turnover_log), np.sum(turnover_aggressive)]
    print(comparison.round(3))