import streamlit as st
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIG ---
DAYS_TO_SIMULATE = 252
NUM_SIMULATIONS = 5000

# 1. Web App Title and Description
st.title("Monte Carlo Stock Risk Simulator")
st.write(
    f"Simulate {NUM_SIMULATIONS:,} possible price paths for the next trading year "
    "and estimate portfolio risk under a Geometric Brownian Motion Model."
)
st.caption(
    "This models a *range of outcomes* under a simplified statistical model — it does not "
    "forecast where the stock will actually go. Historical average returns are a weak predictor "
    "of future returns, and this model doesn't capture fat tails, volatility clustering, or market "
    "shocks."
)

# 2. User Inputs
col_input1, col_input2 = st.columns(2)
ticker = col_input1.text_input("Enter Stock Ticker:", value="AAPL")
investment_amount = col_input2.number_input("Initial Investment ($):", min_value=10, value=10000, step=100)


# 3. Cached data-fetch helper (avoids re-downloading on every click)
@st.cache_data(ttl=3600)
def fetch_price_history(symbol: str):
    return yf.Ticker(symbol).history(period="5y")["Close"]


# 4. The "Run" Button
if st.button("Run Simulation"):

    with st.spinner(f"Pulling 5-year historical data for {ticker}..."):
        try:
            stock_data = fetch_price_history(ticker)
        except Exception as e:
            st.error(f"Couldn't fetch data for '{ticker}': {e}")
            st.stop()

        if stock_data.empty:
            st.error("Could not find data for that ticker. Please check the symbol and try again.")
            st.stop()

        # --- THE MATH ---
        log_returns = np.log(stock_data / stock_data.shift(1)).dropna()

        mean_daily_return = float(log_returns.mean())
        daily_volatility = float(log_returns.std())

        last_price = float(stock_data.iloc[-1])

        price_paths = np.zeros((DAYS_TO_SIMULATE, NUM_SIMULATIONS))
        price_paths[0] = last_price
        daily_drift = mean_daily_return - (0.5 * daily_volatility ** 2)

        for t in range(1, DAYS_TO_SIMULATE):
            random_shock = daily_volatility * np.random.normal(0, 1, NUM_SIMULATIONS)
            price_paths[t] = price_paths[t - 1] * np.exp(daily_drift + random_shock)

        # --- PORTFOLIO RISK ANALYSIS ---
        final_prices = price_paths[-1]
        var_95_price = np.percentile(final_prices, 5)

        shares_owned = investment_amount / last_price
        percentile_5_portfolio_value = shares_owned * var_95_price
        max_expected_loss = investment_amount - percentile_5_portfolio_value

        # --- THE DASHBOARD UI ---
        st.success(f"Simulation complete for {ticker}!")

        # Quick Stock Overview Metrics
        st.subheader(f"Overview for {ticker}")
        col_a, col_b = st.columns(2)
        col_a.metric("Current Stock Price", f"${last_price:,.2f}")
        col_b.metric("Annualized Volatility", f"{daily_volatility * np.sqrt(252) * 100:.2f}%")

        # Portfolio Risk Metrics
        st.subheader("Your Portfolio Risk (95% Confidence)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Initial Investment", f"${investment_amount:,.2f}")
        col2.metric("5th-Percentile Value", f"${percentile_5_portfolio_value:,.2f}")
        col3.metric("Max Expected Loss (VaR 95%)", f"${max_expected_loss:,.2f}")
        st.caption(
            "The 5th-percentile value is the level your simulated portfolio value fell below in "
            "5% of scenarios — it's not an absolute worst case, and it likely understates true "
            "tail risk since the model assumes no market shocks or fat-tailed returns."
        )

        # Draw the Fan Chart
        st.subheader(f"{NUM_SIMULATIONS:,} Simulated Future Paths for {ticker}")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(price_paths, color='blue', alpha=0.05)
        ax.set_xlabel("Days into the Future")
        ax.set_ylabel("Stock Price (USD)")
        ax.grid(True)
        st.pyplot(fig)