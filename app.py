import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="TCS Stock Analytics",
    page_icon="📈",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}
[data-testid="stMetricLabel"] {
    color: #94a3b8;
}
h1, h2, h3 {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# Load data and models
data = pd.read_csv("Dataset/model_ready_stock_data.csv")
rf_model = joblib.load("models/best_random_forest.pkl")
gb_model = joblib.load("models/best_gradient_boosting.pkl")

features = [
    "Open", "High", "Low", "Close", "Volume",
    "Lag_1", "Lag_2", "Lag_5", "Lag_10",
    "MA_5", "MA_20", "MA_50",
    "Daily_Return", "Volatility", "RSI"
]

# Sidebar
st.sidebar.title("📊 TCS Analytics")
model_choice = st.sidebar.selectbox(
    "Select ML Model",
    ["Random Forest", "Gradient Boosting"]
)

model = rf_model if model_choice == "Random Forest" else gb_model

# Prediction
latest_data = data.iloc[-1]
input_data = pd.DataFrame(
    [latest_data[features].values],
    columns=features
)
prediction = model.predict(input_data)[0]

latest_close = latest_data["Close"]
change = prediction - latest_close
change_percent = (change / latest_close) * 100

# Header
st.title("📈 TCS STOCK MARKET ANALYTICS")
st.caption("Historical Analysis | Machine Learning | Price Forecasting")
st.divider()

# KPI cards
c1, c2, c3 = st.columns(3)

c1.metric("Latest Closing Price", f"₹{latest_close:,.2f}")
c2.metric("Predicted Next Closing Price", f"₹{prediction:,.2f}")
c3.metric(
    "Predicted Price Change",
    f"₹{change:,.2f}",
    f"{change_percent:.2f}%"
)

st.divider()

# Historical price chart
st.subheader("📉 Historical Stock Price")

chart_data = data.copy()

if "Date" in chart_data.columns:
    chart_data["Date"] = pd.to_datetime(chart_data["Date"])
    chart_data = chart_data.sort_values("Date").set_index("Date")

st.line_chart(chart_data["Close"], use_container_width=True)

# Moving averages
st.subheader("📊 Moving Average Analysis")

ma_columns = ["Close", "MA_5", "MA_20", "MA_50"]
st.line_chart(chart_data[ma_columns], use_container_width=True)

# Recent records
st.subheader("📋 Recent Stock Records")
st.dataframe(
    data.tail(10),
    use_container_width=True,
    hide_index=True
)

st.divider()
st.caption(
    "TCS Stock Market Analysis & Forecasting | "
    "Academic Data Science Project | "
    "Predictions are estimates, not investment advice."
)

# MODEL PERFORMANCE ANALYSIS
st.divider()
st.header("📊 Machine Learning Model Performance")

performance = pd.read_csv("Dataset/model_performance.csv")

st.subheader("Model Performance Table")
st.dataframe(performance, use_container_width=True, hide_index=True)

st.subheader("MAE Comparison")
st.bar_chart(performance.set_index("Model")[["MAE"]])

st.subheader("RMSE Comparison")
st.bar_chart(performance.set_index("Model")[["RMSE"]])

st.subheader("R² Score Comparison")
st.bar_chart(performance.set_index("Model")[["R2 Score"]])

st.subheader("Key Findings")

st.write("""
- Linear Regression achieved the lowest MAE and RMSE.
- Linear Regression achieved the highest R² score.
- Random Forest and Gradient Boosting had negative R² scores.
- Linear Regression was the best-performing model in this experiment.
""")

# FEATURE IMPORTANCE ANALYSIS
st.divider()
st.header("🔍 Feature Importance Analysis")

importance = pd.read_csv("Dataset/feature_importance.csv")

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

st.subheader("Top 10 Important Features")

st.bar_chart(
    importance.head(10).set_index("Feature")[["Importance"]]
)

st.subheader("Feature Importance Details")

st.dataframe(
    importance.head(10),
    use_container_width=True,
    hide_index=True
)

st.info(
    "High and Close are the two most influential features "
    "in the Random Forest model according to its feature "
    "importance scores. These scores do not establish causation."
)

# ACTUAL VS PREDICTED ANALYSIS
st.divider()
st.header("📈 Actual vs Predicted Stock Prices")

predictions = pd.read_csv("Dataset/predictions.csv")

st.subheader("Prediction Comparison")

comparison = predictions[
    ["Actual", "Linear_Regression",
     "Random_Forest", "Gradient_Boosting"]
]

st.line_chart(comparison, use_container_width=True)

st.subheader("Prediction Records")

st.dataframe(
    predictions.tail(10),
    use_container_width=True,
    hide_index=True
)

# DOWNLOAD SECTION
st.divider()
st.header("📥 Download Project Data")

col1, col2 = st.columns(2)

with col1:
    stock_csv = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Stock Dataset",
        data=stock_csv,
        file_name="TCS_Stock_Data.csv",
        mime="text/csv"
    )

with col2:
    prediction_csv = predictions.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Prediction Results",
        data=prediction_csv,
        file_name="TCS_Predictions.csv",
        mime="text/csv"
    )
