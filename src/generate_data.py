"""
DairyCast synthetic data generator.
Makes 24 months of daily records for 3 shops, about 300 customers each.
Run from the project folder:  python src/generate_data.py
Outputs: data/customers.csv and data/daily_shop.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_SHOPS = 3
START = "2024-12-01"
N_DAYS = 730  # about 24 months

# Rough Pakistan dates (Ramadan and Eid change the demand)
RAMADAN = [("2025-03-01", "2025-03-30"), ("2026-02-18", "2026-03-19")]
EID = ["2025-03-31", "2025-06-07", "2026-03-20", "2026-05-27"]
# Average monthly temperature (C) for Islamabad, rough
TEMP = {1: 11, 2: 14, 3: 19, 4: 25, 5: 31, 6: 34,
        7: 32, 8: 31, 9: 29, 10: 24, 11: 17, 12: 12}

rng = np.random.default_rng(SEED)
dates = pd.date_range(START, periods=N_DAYS, freq="D")
weekday = dates.dayofweek.values          # 0 = Monday
month = dates.month.values

is_ramadan = np.zeros(N_DAYS, dtype=bool)
for a, b in RAMADAN:
    is_ramadan |= (dates >= a) & (dates <= b)
is_eid = dates.isin(pd.to_datetime(EID))
is_weekend = weekday >= 5

# Season: summer needs a bit more milk (lassi, tea, curd)
season = np.where(np.isin(month, [5, 6, 7, 8, 9]), 1.08,
          np.where(np.isin(month, [12, 1, 2]), 0.97, 1.0))
temp = np.array([TEMP[m] for m in month], dtype=float)


def simulate_shop(shop_id):
    n = int(rng.integers(280, 321))
    sub_type = rng.choice(["daily", "alternate", "weekdays"], n, p=[0.6, 0.15, 0.25])
    qty = rng.choice([0.5, 1.0, 1.5, 2.0], n, p=[0.35, 0.4, 0.2, 0.05])
    skip_p = rng.beta(2, 25, n)                 # chance to skip a day
    pause_p = rng.uniform(0.001, 0.008, n)      # chance a pause starts
    join_day = np.where(rng.random(n) < 0.25, rng.integers(0, int(N_DAYS * 0.7), n), 0)
    leave_day = np.where(rng.random(n) < 0.12, rng.integers(int(N_DAYS * 0.3), N_DAYS, n), N_DAYS + 1)
    offset = rng.integers(0, 2, n)              # alternate day pattern

    cur_qty = qty.copy()
    pause_left = np.zeros(n, dtype=int)
    daily_total = np.zeros(N_DAYS)
    n_active = np.zeros(N_DAYS, dtype=int)
    n_paused = np.zeros(N_DAYS, dtype=int)
    n_skipped = np.zeros(N_DAYS, dtype=int)
    n_changes = np.zeros(n, dtype=int)
    skip_count = np.zeros(n)
    pause_days = np.zeros(n)
    delivered_days = np.zeros(n)
    litres_sum = np.zeros(n)
    shop_scale = rng.uniform(0.95, 1.05)

    for d in range(N_DAYS):
        # new pauses
        start_pause = (pause_left == 0) & (rng.random(n) < pause_p)
        pause_left[start_pause] = rng.integers(3, 15, start_pause.sum())
        paused = pause_left > 0
        pause_left[paused] -= 1
        # quantity changes
        change = rng.random(n) < 0.003
        if change.any():
            factor = rng.choice([0.5, 0.75, 1.25, 1.5, 2.0], change.sum())
            cur_qty[change] = np.clip(cur_qty[change] * factor, 0.5, 4.0)
            n_changes[change] += 1
        # who is a customer today
        active = (join_day <= d) & (d < leave_day)
        # who is scheduled today
        sched = np.ones(n, dtype=bool)
        sched &= ~((sub_type == "alternate") & (((d + offset) % 2) == 1))
        sched &= ~((sub_type == "weekdays") & is_weekend[d])
        skipped = rng.random(n) < skip_p
        base = active & sched
        deliver = base & ~paused & ~skipped
        litres = np.where(deliver, cur_qty, 0.0)

        mult = season[d] * shop_scale
        if is_ramadan[d]:
            mult *= 1.12
        if is_eid[d]:
            mult *= 0.6
        if is_weekend[d]:
            mult *= 1.05
        day_shock = rng.lognormal(0, 0.04)
        extra = rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rng.uniform(8, 25)])
        total = litres.sum() * mult * day_shock + extra

        daily_total[d] = total
        n_active[d] = active.sum()
        n_paused[d] = (base & paused).sum()
        n_skipped[d] = (base & ~paused & skipped).sum()
        skip_count += (base & ~paused & skipped)
        pause_days += (base & paused)
        delivered_days += deliver
        litres_sum += litres

    customers = pd.DataFrame({
        "shop_id": shop_id,
        "customer_id": [f"S{shop_id}_C{i+1:03d}" for i in range(n)],
        "subscription_type": sub_type,
        "start_qty_litres": qty,
        "avg_qty_litres": np.where(delivered_days > 0, litres_sum / np.maximum(delivered_days, 1), 0).round(2),
        "skip_rate": (skip_count / np.maximum(delivered_days + skip_count, 1)).round(3),
        "pause_days": pause_days.astype(int),
        "qty_changes": n_changes,
        "delivery_days": delivered_days.astype(int),
    })
    daily = pd.DataFrame({
        "date": dates, "shop_id": shop_id,
        "total_litres": daily_total.round(1),
        "active_customers": n_active,
        "paused_customers": n_paused,
        "skipped_customers": n_skipped,
    })
    return customers, daily


all_c, all_d = [], []
for s in range(1, N_SHOPS + 1):
    c, d = simulate_shop(s)
    all_c.append(c)
    all_d.append(d)

customers = pd.concat(all_c, ignore_index=True)
daily = pd.concat(all_d, ignore_index=True)

# Calendar and weather features
daily["weekday"] = daily["date"].dt.dayofweek
daily["month"] = daily["date"].dt.month
daily["is_weekend"] = (daily["weekday"] >= 5).astype(int)
daily["is_ramadan"] = np.tile(is_ramadan.astype(int), N_SHOPS)
daily["is_eid"] = np.tile(is_eid.astype(int), N_SHOPS)
daily["temp_c"] = (np.tile(temp, N_SHOPS) + rng.normal(0, 2, len(daily))).round(1)

# Label: next day milk quantity in litres
daily = daily.sort_values(["shop_id", "date"]).reset_index(drop=True)
daily["next_day_litres"] = daily.groupby("shop_id")["total_litres"].shift(-1)

# Owner's guess (how a shop owner buys stock today for tomorrow)
last_week = daily.groupby("shop_id")["total_litres"].shift(6)   # same weekday as tomorrow
avg7 = daily.groupby("shop_id")["total_litres"].transform(lambda x: x.rolling(7).mean())
guess = 0.5 * last_week + 0.5 * avg7
noise = rng.normal(1.07, 0.05, len(daily))   # owner buys a small safety buffer
daily["owner_stock_litres"] = (guess * noise).round(1)
daily["shortage"] = (daily["next_day_litres"] > daily["owner_stock_litres"]).astype(int)
daily.loc[daily["owner_stock_litres"].isna() | daily["next_day_litres"].isna(), "shortage"] = np.nan

out = Path(__file__).resolve().parent.parent / "data"
out.mkdir(exist_ok=True)
customers.to_csv(out / "customers.csv", index=False)
daily.to_csv(out / "daily_shop.csv", index=False)

print("Saved:", out / "customers.csv", customers.shape)
print("Saved:", out / "daily_shop.csv", daily.shape)
print("\nAverage litres per day per shop:")
print(daily.groupby("shop_id")["total_litres"].describe().round(1))
print("\nShortage rate:", round(daily["shortage"].mean(), 3))
