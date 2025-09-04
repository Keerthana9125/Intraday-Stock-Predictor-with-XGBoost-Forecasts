import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import math
import matplotlib.dates as mdates
import pytz   # ✅ Added for timezone handling

# -------------------------
# Configuration & Tickers
# -------------------------
st.set_page_config(page_title="Intraday Stock Forecast", layout="wide")
st.title("📈 Intraday Stock Predictor with XGBoost Forecasts")

TICKERS = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "BAJFINANCE.NS": "Bajaj Finance",
    "ITC.NS": "ITC Limited",
    "LT.NS": "Larsen & Toubro",
    "ASIANPAINT.NS": "Asian Paints",
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet (Google)",
    "AMZN": "Amazon.com",
    "TSLA": "Tesla",
    "META": "Meta Platforms",
    "NVDA": "NVIDIA",
    "JPM": "JPMorgan Chase",
    "V": "Visa",
    "WMT": "Walmart"
}

# -------------------------
# Helpers
# -------------------------
def is_us_ticker(ticker):
    return "." not in ticker  # NSE tickers have ".NS"

def format_price(n, ticker=None):
    """Format price with Indian commas + ₹/$ currency symbol."""
    try:
        n = float(n)
    except (ValueError, TypeError):
        return str(n)

    currency = "$" if is_us_ticker(ticker) else "₹"
    sign = "-" if n < 0 else ""
    n = abs(n)

    int_part = int(math.floor(n))
    dec = int(round((n - int_part) * 100))
    s = str(int_part)

    if len(s) <= 3:
        res = s
    else:
        res = s[-3:]
        s2 = s[:-3]
        parts = []
        while len(s2) > 2:
            parts.append(s2[-2:])
            s2 = s2[:-2]
        if s2:
            parts.append(s2)
        res = ",".join(reversed(parts)) + "," + res

    return f"{sign}{currency}{res}.{dec:02d}"

def apply_time_format(ax, df, ticker):
    """Apply correct timezone & trading hours for US vs Indian tickers."""
    ist = pytz.timezone("Asia/Kolkata")
    df.index = df.index.tz_localize("UTC").tz_convert(ist)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz=ist))

    if is_us_ticker(ticker):
        # ✅ US market in IST: 17:00 – 01:30
        start = df.index[0].replace(hour=18, minute=0, second=0, microsecond=0)
        end = start + timedelta(hours=8, minutes=30)  # until 01:30
    else:
        # India market in IST: 09:15 – 15:30
        start = df.index[0].replace(hour=9, minute=15, second=0, microsecond=0)
        end = df.index[0].replace(hour=15, minute=30, second=0, microsecond=0)

    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return df

# -------------------------
# Data Retrieval Functions
# -------------------------
@st.cache_data(ttl=300)
def fetch_latest_data(ticker, days=1):
    t = yf.Ticker(ticker)
    try:
        df = t.history(period=f"{days}d", interval="1m", actions=False)
        if df is not None and not df.empty:
            if df.index.tz is not None:
                df.index = df.index.tz_convert(None)
            return df
    except Exception as e:
        st.error(f"Failed to fetch data for {ticker}: {str(e)}")
    return None

def fetch_previous_day(ticker):
    return fetch_latest_data(ticker, days=5)

# -------------------------
# Market Status
# -------------------------
def is_market_open(ticker=None):
    now = datetime.now(pytz.timezone("Asia/Kolkata"))  # IST

    if is_us_ticker(ticker):
        # ✅ US market in IST: 17:00 – 01:30
        start = now.replace(hour=18, minute=0, second=0, microsecond=0)
        end = start + timedelta(hours=8, minutes=30)
        if now < start:  # past midnight → adjust to previous day’s session
            start -= timedelta(days=1)
            end -= timedelta(days=1)
        return start <= now <= end
    else:
        # India market: 09:15 – 15:30 Mon–Fri
        if now.weekday() >= 5:
            return False
        market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
        market_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
        return market_open <= now <= market_close

def market_status_message(ticker=None):
    if is_us_ticker(ticker):
        if is_market_open(ticker):
            st.success("✅ Market is OPEN (US Stocks: 7:00 PM – 1:30 AM IST)")
        else:
            st.warning("⚠️ Market is CLOSED (US Stocks: Outside 7:00 PM – 1:30 AM IST)")
    else:
        if is_market_open(ticker):
            st.success("✅ Market is OPEN (India: 9:15 AM – 3:30 PM IST)")
        else:
            st.warning("⚠️ Market is CLOSED (India: Weekends / Holidays / Outside 9:15 AM – 3:30 PM IST)")

# -------------------------
# XGBoost Prediction Function
# -------------------------
def predict_future_prices(df):
    try:
        prices = df[['Close']].dropna()
        for lag in [5, 10, 15]:
            prices[f"lag_{lag}"] = prices['Close'].shift(lag)
        prices = prices.dropna()

        if len(prices) < 20:
            return None, None

        X = prices[['lag_5', 'lag_10', 'lag_15']]
        y = prices['Close']

        X_train, X_test = X[:-1], X[-1:]
        y_train = y[:-1]

        model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=100)
        model.fit(X_train, y_train)

        pred_5 = model.predict([[prices['Close'].iloc[-5], prices['Close'].iloc[-10], prices['Close'].iloc[-15]]])[0]
        pred_15 = model.predict([[prices['Close'].iloc[-15], prices['Close'].iloc[-10], prices['Close'].iloc[-5]]])[0]
        return pred_5, pred_15
    except Exception:
        return None, None

# -------------------------
# Single Ticker UI
# -------------------------
def show_single_ticker():
    refresh_rate = 300
    ticker = st.selectbox(
        "Select Ticker",
        list(TICKERS.keys()),
        format_func=lambda x: f"{x} — {TICKERS[x]}",
        key="single_ticker"
    )

    market_status_message(ticker)
    market_open = is_market_open(ticker)

    # Auto-refresh only when live
    if market_open:
        st.markdown(f"<meta http-equiv='refresh' content='{refresh_rate}'>", unsafe_allow_html=True)
        st.info("🔄 Auto-refresh every 5 min (live data)")
        df = fetch_latest_data(ticker)
    else:
        st.info("📁 Showing latest available data (market closed)")
        df = fetch_previous_day(ticker)

    if df is None or df.empty:
        st.error(f"Could not fetch data for {TICKERS[ticker]} ({ticker})")
        return

    trading_dates = sorted(set(df.index.date))
    last_date = trading_dates[-1] if trading_dates else None

    if last_date:
        daily_data = df[df.index.date == last_date]
        if not daily_data.empty:
            st.subheader(f"{TICKERS[ticker]} ({ticker}) - {last_date.strftime('%A, %b %d, %Y')}")

            open_price = daily_data['Open'].iloc[0]
            close_price = daily_data['Close'].iloc[-1]
            high_price = daily_data['High'].max()
            low_price = daily_data['Low'].min()

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Open", format_price(open_price, ticker))
            with col2:
                st.metric("Close", format_price(close_price, ticker),
                         f"{((close_price-open_price)/open_price*100):.2f}%")
            with col3:
                st.metric("High", format_price(high_price, ticker))
            with col4:
                st.metric("Low", format_price(low_price, ticker))

            # Add XGBoost Predictions
            pred_5, pred_15 = predict_future_prices(daily_data)
            if pred_5 and pred_15:
                st.subheader("🔮 XGBoost Predictions")
                p1, p2 = st.columns(2)
                with p1:
                    st.metric("Next 5-Min Price", format_price(pred_5, ticker))
                with p2:
                    st.metric("Next 15-Min Price", format_price(pred_15, ticker))

            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(daily_data.index, daily_data['Close'], color='steelblue', linewidth=2)
            ax.scatter([daily_data.index[0]], [open_price], color='green', s=100, label='Open')
            ax.scatter([daily_data.index[-1]], [close_price], color='red', s=100, label='Close')

            # ✅ Apply US/India timing
            daily_data = apply_time_format(ax, daily_data, ticker)

            ax.set_title(f"{TICKERS[ticker]} - {last_date.strftime('%b %d, %Y')}")
            ax.set_xlabel("Time")
            ax.set_ylabel(f"Price ({'$' if is_us_ticker(ticker) else '₹'})")
            ax.grid(True, alpha=0.3)
            ax.legend()
            st.pyplot(fig, use_container_width=True)

            st.subheader("Intraday Data")
            display_df = daily_data.copy()
            display_df.index = display_df.index.strftime("%H:%M")
            st.dataframe(display_df[['Open', 'High', 'Low', 'Close', 'Volume']].style.format("{:.2f}"))

# -------------------------
# Multi-Ticker UI
# -------------------------
def show_multi_ticker():
    st.subheader("📊 All Tickers Overview")

    cols = st.columns(3)
    for i, (ticker, name) in enumerate(TICKERS.items()):
        with cols[i % 3]:
            market_status_message(ticker)
            df = fetch_latest_data(ticker)
            if df is None or df.empty:
                st.error(f"No data for {name}")
                continue

            latest_price = df['Close'].iloc[-1]
            open_price = df['Open'].iloc[0]
            change_pct = ((latest_price - open_price) / open_price) * 100

            st.markdown(f"**{name} ({ticker})**")
            st.metric("Price", format_price(latest_price, ticker), f"{change_pct:.2f}%")

            # 🔹 Intraday graph
            fig, ax = plt.subplots(figsize=(4, 2))
            ax.plot(df.index, df['Close'], color='steelblue', linewidth=1.5)

            # ✅ Apply US/India timing
            df = apply_time_format(ax, df, ticker)

            ax.set_title("")
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.grid(True, alpha=0.2)
            st.pyplot(fig, use_container_width=True)

            # Add XGBoost Predictions per ticker
            pred_5, pred_15 = predict_future_prices(df)
            if pred_5 and pred_15:
                st.caption(f"🔮 5m: {format_price(pred_5, ticker)} | 15m: {format_price(pred_15, ticker)}")

# -------------------------
# Main App
# -------------------------
mode = st.radio(
    "View Mode",
    ["Single Ticker", "All Tickers Overview"],
    horizontal=True,
)

if mode == "Single Ticker":
    show_single_ticker()
else:
    show_multi_ticker()

st.markdown("---")
st.caption(
    "💹 Data from Yahoo Finance • Auto-refresh every 5 minutes (only when live) • Includes XGBoost intraday forecasting"
)
