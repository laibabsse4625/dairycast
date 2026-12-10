"""Helper functions for the DairyCast app (no Streamlit code here)."""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAMADAN = [("2025-03-01", "2025-03-30"), ("2026-02-18", "2026-03-19")]
EID = ["2025-03-31", "2025-06-07", "2026-03-20", "2026-05-27"]


def load_all():
    bundle = joblib.load(ROOT / "models" / "dairycast_model.joblib")
    daily = pd.read_csv(ROOT / "data" / "daily_shop.csv", parse_dates=["date"])
    daily = daily.sort_values(["shop_id", "date"]).reset_index(drop=True)
    return bundle, daily


def calendar_for(day):
    """Calendar info for one date (tomorrow)."""
    day = pd.Timestamp(day)
    ram = any(pd.Timestamp(a) <= day <= pd.Timestamp(b) for a, b in RAMADAN)
    return {
        "tmr_weekday": day.dayofweek,
        "tmr_month": day.month,
        "tmr_is_weekend": int(day.dayofweek >= 5),
        "tmr_is_ramadan": int(ram),
        "tmr_is_eid": int(day in pd.to_datetime(EID)),
    }


def build_row(shop_df, today, bundle, shop_id):
    """Features for predicting tomorrow, using data up to and including 'today'."""
    s = shop_df[shop_df["date"] <= today].reset_index(drop=True)
    if len(s) < 21:
        raise ValueError("Not enough history. At least 21 days are needed.")
    y = s["total_litres"].values
    last = s.iloc[-1]
    row = {
        "lag_1": y[-1], "lag_2": y[-2], "lag_7": y[-7], "lag_14": y[-14],
        "wk2": y[-14], "wk3": y[-21],
        "wk_mean": (y[-7] + y[-14] + y[-21]) / 3,
        "roll7": y[-7:].mean(), "roll14": y[-14:].mean(),
        "active_customers": last["active_customers"],
        "paused_customers": last["paused_customers"],
        "skipped_customers": last["skipped_customers"],
        "temp_c": last["temp_c"],
    }
    # same weekday as tomorrow = 6 days before today (y[-7]), matching training
    row.update(calendar_for(pd.Timestamp(today) + pd.Timedelta(days=1)))
    mix = bundle["shop_mix"]
    mix_row = mix[mix["shop_id"] == shop_id].iloc[0]
    for c in mix.columns:
        if c.endswith("_share"):
            row[c] = mix_row[c]
    return pd.DataFrame([row])[bundle["features"]], row["wk_mean"]


def forecast(shop_df, today, bundle, shop_id):
    X, wk_mean = build_row(shop_df, today, bundle, shop_id)
    pred = float(bundle["model"].predict(X)[0] + wk_mean)
    return pred
