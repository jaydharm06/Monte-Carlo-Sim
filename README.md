# Monte Carlo Stock Risk Simulator

## Overview
A web-based quantitative risk dashboard that performs Monte Carlo simulations to project 5,000+ randomised future price paths for equities over a 1-year horizon. The model calculates potential portfolio downside and max expected loss using 95% Value at Risk (VaR) under a Geometric Brownian Motion model.

## Tech Stack
* **Language:** Python
* **Frontend:** Streamlit
* **Data & Math:** NumPy, yfinance (Yahoo Finance API)
* **Visualisation:** Matplotlib

## How to Run Locally
1. Clone this repository.
2. Ensure you have the required libraries installed:
`pip install streamlit numpy yfinance matplotlib`
3. Launch the app from your terminal:
`streamlit run app.py`
