import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_utils import load_all, forecast

st.set_page_config(page_title="DairyCast", page_icon="🥛", layout="centered")
st.title("🥛 DairyCast")
st.write("Forecast tomorrow's milk demand and check if you may run short.")


@st.cache_resource
def get_data():
    return load_all()


try:
    bundle, daily = get_data()
except Exception as e:
    st.error("Could not load the model or data files. Please check the models and data folders.")
    st.caption(str(e))
    st.stop()

# ---------- Inputs ----------
st.sidebar.header("Inputs")
shop_id = st.sidebar.selectbox("Shop", sorted(daily["shop_id"].unique()),
                               format_func=lambda x: f"Shop {x}")
shop_df = daily[daily["shop_id"] == shop_id]
dates = shop_df["date"].dt.date.tolist()
usable = dates[21:]  # need 3 weeks of history
today = st.sidebar.selectbox("Today's date", usable[::-1], index=0)
stock = st.sidebar.number_input("Milk you plan to buy for tomorrow (litres)",
                                min_value=0.0, max_value=2000.0, value=0.0, step=5.0)
st.sidebar.caption("Leave it at 0 to only see the forecast.")

# ---------- Forecast ----------
try:
    pred = forecast(shop_df, pd.Timestamp(today), bundle, shop_id)
except Exception as e:
    st.error("Could not make a forecast for this date. Try another date.")
    st.caption(str(e))
    st.stop()

tomorrow = pd.Timestamp(today) + pd.Timedelta(days=1)
t = bundle["alert_t"]
safe_stock = math.ceil(pred / t)

c1, c2 = st.columns(2)
c1.metric(f"Forecast for {tomorrow.strftime('%a %d %b %Y')}", f"{pred:.0f} L")
c2.metric("Suggested stock to buy", f"{safe_stock} L")

st.subheader("Shortage alert")
if stock <= 0:
    st.info("Enter the litres you plan to buy in the sidebar to check for a shortage risk.")
elif pred > stock * t:
    st.error(f"⚠️ Shortage risk. You plan to buy {stock:.0f} L but demand may be about {pred:.0f} L. "
             f"Consider buying about {safe_stock} L.")
else:
    st.success(f"✅ Looks safe. {stock:.0f} L should cover the forecast of {pred:.0f} L.")

# ---------- Chart ----------
st.subheader("Last 30 days and forecast")
hist = shop_df[shop_df["date"] <= pd.Timestamp(today)].tail(30)
chart = pd.DataFrame({"Actual sales (L)": hist.set_index("date")["total_litres"]})
chart.loc[tomorrow, "Forecast (L)"] = pred
st.line_chart(chart)

st.caption("Note: this app uses synthetic data made for a university project. "
           "Real shop results may differ. The forecast is typically off by about 14 litres a day.")
