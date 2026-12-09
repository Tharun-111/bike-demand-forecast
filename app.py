"""Streamlit entry point: historical backtest and an interactive forecast scenario."""

from datetime import date

import streamlit as st

from bikeforecast.data import load_examples, scenario_features
from bikeforecast.model import RIDGE, evaluate, predict

st.set_page_config(page_title="Bike Rental Demand Forecaster", page_icon="🚲")
st.title("Bike Rental Demand Forecaster")
st.write("Estimate tomorrow's system-wide rental count from recent demand and the calendar.")
st.caption("Capital Bikeshare, Washington, D.C. • Historical portfolio demo, no live data feed.")


@st.cache_resource
def load_study():
    return evaluate(load_examples())


try:
    study = load_study()
except (OSError, ValueError) as error:
    st.error(f"Couldn't load the bundled example data: {error}")
    st.stop()

scenario, backtest = st.tabs(["Try a forecast", "Explore the backtest"])

with scenario:
    sample = study.test.index[-1]
    row = study.test.loc[sample]
    st.subheader("Build a one-day-ahead scenario")
    st.write("Enter totals already known before the date you want to forecast. The defaults use a date in the held-out test period.")
    with st.form("forecast"):
        day = st.date_input("Forecast date", value=sample.date(), min_value=date(2012, 7, 1), max_value=date(2012, 12, 31))
        yesterday = st.number_input("Rentals yesterday", min_value=0, max_value=20000, value=int(row["lag_1"]), step=1)
        week_ago = st.number_input("Rentals on the same weekday last week", min_value=0, max_value=20000, value=int(row["lag_7"]), step=1)
        holiday = st.checkbox("Forecast date is a public holiday", value=bool(row["holiday"]))
        st.form_submit_button("Estimate demand")
    form_features = scenario_features(day, yesterday, week_ago, holiday)
    estimated = float(predict(study.model, form_features)[0])
    st.metric("Estimated rentals", f"{estimated:,.0f}")
    st.caption(f"Simple comparisons: {yesterday:,} yesterday and {week_ago:,} on the same weekday last week.")
    if max(yesterday, week_ago) > study.train[["lag_1", "lag_7"]].max().max():
        st.warning("At least one input exceeds the training range. Treat this estimate as an extrapolation.")

with backtest:
    st.subheader("Held-out performance")
    st.write(
        f"Trained on {study.train.index.min():%d %b %Y}–{study.train.index.max():%d %b %Y}. "
        f"Tested on {study.test.index.min():%d %b %Y}–{study.test.index.max():%d %b %Y}. "
        "Each prediction uses counts available before that day."
    )
    st.dataframe(study.metrics.round(1), width="stretch")
    st.caption("MAE is the average absolute miss in rentals per day. RMSE penalizes large misses more strongly.")
    st.line_chart(study.predictions[["Actual", RIDGE]].rename_axis("Date"), y_label="Rentals")
    st.download_button("Download held-out predictions (CSV)", study.predictions.to_csv(index_label="date"), "bike-demand-backtest.csv", "text/csv")
    st.caption("Weather is omitted. This historical demo has no live data feed. Recorded rentals are not unmet demand.")
