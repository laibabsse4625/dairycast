"""
DairyCast: clustering + forecasting + shortage alert.
Run after generate_data.py:   python src/train_model.py
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, mean_absolute_error, precision_score, recall_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
daily = pd.read_csv(ROOT / "data" / "daily_shop.csv", parse_dates=["date"])
cust = pd.read_csv(ROOT / "data" / "customers.csv")

# ---------- 1. Customer clustering ----------
cols = ["avg_qty_litres", "skip_rate", "pause_days", "qty_changes"]
scaler_c = StandardScaler()
X = scaler_c.fit_transform(cust[cols])
best = None
for k in [2, 3, 4, 5]:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X, km.labels_)
    print(f"k={k}  silhouette={sil:.3f}")
    if best is None or sil > best[0]:
        best = (sil, k, km)
sil, K, kmeans = best
cust["cluster"] = kmeans.labels_
print(f"\nChosen k={K}")
print(cust.groupby("cluster")[cols].mean().round(2))
mix = pd.crosstab(cust["shop_id"], cust["cluster"], normalize="index")
mix.columns = [f"cluster{c}_share" for c in mix.columns]
mix = mix.reset_index()

# ---------- 2. Features (predict tomorrow from today) ----------
daily = daily.sort_values(["shop_id", "date"]).reset_index(drop=True)
g = daily.groupby("shop_id")["total_litres"]
for lag in [0, 1, 6, 13]:
    daily[f"lag_{lag+1}"] = g.shift(lag)
daily["wk2"] = g.shift(13)   # same weekday 2 weeks before tomorrow
daily["wk3"] = g.shift(20)
daily["wk_mean"] = (g.shift(6) + g.shift(13) + g.shift(20)) / 3
daily["roll7"] = g.transform(lambda x: x.rolling(7).mean())
daily["roll14"] = g.transform(lambda x: x.rolling(14).mean())
# tomorrow's calendar info (known in advance)
for c in ["weekday", "month", "is_weekend", "is_ramadan", "is_eid"]:
    daily[f"tmr_{c}"] = daily.groupby("shop_id")[c].shift(-1)
daily = daily.merge(mix, on="shop_id", how="left")
share_cols = [c for c in daily.columns if c.endswith("_share")]
features = (["lag_1", "lag_2", "lag_7", "lag_14", "wk2", "wk3", "wk_mean", "roll7", "roll14",
             "active_customers", "paused_customers", "skipped_customers",
             "temp_c", "tmr_weekday", "tmr_month", "tmr_is_weekend",
             "tmr_is_ramadan", "tmr_is_eid"] + share_cols)

# Baselines
daily["base_lastweek"] = g.shift(6)      # same weekday as tomorrow
daily["base_wkmean"] = daily["wk_mean"]
daily["base_avg7"] = daily["roll7"]

df = daily.dropna(subset=features + ["next_day_litres", "base_lastweek", "base_wkmean",
                                     "owner_stock_litres"]).reset_index(drop=True)

# ---------- 3. Time based split 70 / 15 / 15 ----------
dates = np.sort(df["date"].unique())
t1, t2 = dates[int(len(dates) * 0.70)], dates[int(len(dates) * 0.85)]
train = df[df["date"] < t1]
val = df[(df["date"] >= t1) & (df["date"] < t2)]
test = df[df["date"] >= t2]
print(f"\nRows  train={len(train)}  val={len(val)}  test={len(test)}")

def mape(y, p):
    return np.mean(np.abs(y - p) / y) * 100

y_test = test["next_day_litres"]
print("\n--- Baselines on test ---")
res = {}
for name in ["base_lastweek", "base_wkmean", "base_avg7"]:
    res[name] = mean_absolute_error(y_test, test[name])
    print(f"{name}: MAE={res[name]:.2f}  MAPE={mape(y_test, test[name]):.1f}%")
best_base = min(res["base_lastweek"], res["base_avg7"])   # the two baselines in the proposal

# ---------- 4. Models ----------
models = {
    "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                          random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                  max_depth=3, random_state=42),
}
print("\n--- Models ---")
fitted, val_mae = {}, {}
for name, m in models.items():
    m.fit(train[features], train["next_day_litres"] - train["wk_mean"])
    fitted[name] = m
    val_mae[name] = mean_absolute_error(val["next_day_litres"], m.predict(val[features]) + val["wk_mean"])
    print(f"{name}: validation MAE={val_mae[name]:.2f}")
best_name = min(val_mae, key=val_mae.get)
model = fitted[best_name]
pred = model.predict(test[features]) + test["wk_mean"].values
mae = mean_absolute_error(y_test, pred)
print(f"\nBest model: {best_name}")
print(f"TEST  MAE={mae:.2f}  MAPE={mape(y_test, pred):.1f}%")
print(f"(Extra 3-week baseline MAE={res['base_wkmean']:.2f} for comparison)")
print(f"Improvement over best proposal baseline: {(best_base - mae) / best_base * 100:.1f}%  (target 15%)")

# ---------- 5. Shortage alert ----------
# Alert if predicted demand > owner's stock * t. Pick t on validation:
# keep recall >= 0.80 and take the best precision.
pv = model.predict(val[features]) + val["wk_mean"].values
yv = (val["next_day_litres"] > val["owner_stock_litres"]).astype(int)
best_t = None
for t in np.arange(0.80, 1.20, 0.01):
    a = (pv > val["owner_stock_litres"] * t).astype(int)
    if a.sum() == 0:
        continue
    r, p = recall_score(yv, a), precision_score(yv, a, zero_division=0)
    if r >= 0.80 and (best_t is None or p > best_t[1]):
        best_t = (t, p, r)
t = best_t[0] if best_t else 0.95
alert = (pred > test["owner_stock_litres"] * t).astype(int)
ytrue = (y_test > test["owner_stock_litres"]).astype(int)
print(f"\nAlert threshold t={t:.2f}")
print(f"Alert precision={precision_score(ytrue, alert, zero_division=0):.2f}  "
      f"recall={recall_score(ytrue, alert):.2f}  (targets 0.70 and 0.80)")

# ---------- 6. Save ----------
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": model, "features": features, "alert_t": t,
             "kmeans": kmeans, "cluster_scaler": scaler_c, "shop_mix": mix},
            ROOT / "models" / "dairycast_model.joblib")
test.assign(prediction=pred, alert=alert).to_csv(ROOT / "data" / "test_predictions.csv", index=False)
print("\nSaved models/dairycast_model.joblib and data/test_predictions.csv")
