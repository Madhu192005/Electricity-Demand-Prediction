!pip install streamlit -qq
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
@st.cache_data
def load_data():
    df = pd.read_csv("DUQ_hourly.csv") # Changed from DUQ_hourly.csv to PJME_hourly.csv
    df.rename(columns={"Datetime": "datetime","DUQ_MW": "demand" # Changed from "DUQ_MW" to "PJME_MW"}, inplace=True)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime")
    df = df.dropna()
    return df
df = load_data()
df["hour"] = df["datetime"].dt.hour
df["day"] = df["datetime"].dt.dayofweek
df["month"] = df["datetime"].dt.month
df["is_weekend"] = df["day"].apply(lambda x: 1 if x >= 5 else 0)
df["prev_demand"] = df["demand"].shift(1)
df["rolling_avg"] = df["demand"].rolling(window=3).mean()

df = df.dropna()
@st.cache_resource
def train_model(df):
    X = df[["hour", "day", "month","is_weekend", "prev_demand", "rolling_avg"]]
    y = df["demand"]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    return model, mae
model, mae = train_model(df)
st.set_page_config(page_title="Electricity Demand Forecast", layout="centered")
st.title("⚡ Electricity Demand Forecasting System")
st.subheader("📊 Model Performance")
st.write(f"MAE: {mae:.2f}")
st.subheader("🧠 Enter Input")
hour = st.slider("Hour", 0, 23)
day = st.slider("Day (0=Mon)", 0, 6)
month = st.slider("Month", 1, 12)
prev_demand = st.number_input("Previous Demand (MW)", value=40000)
rolling_avg = st.number_input("Rolling Avg Demand", value=42000)
is_weekend = 1 if day >= 5 else 0
if st.button("Predict Demand"):
    input_data = np.array([[hour, day, month, is_weekend, prev_demand, rolling_avg]])
    prediction = model.predict(input_data)[0]
    st.success(f"⚡ Predicted Demand: {prediction:.2f} MW")
    if prediction > 50000:
        st.warning("⚠️ Peak Demand Expected!")
    else:
        st.info("✅ Demand is Normal")
    st.subheader("⚡ Power Distribution")
    if 6 <= hour <= 18:
        solar = prediction * 0.5
        wind = prediction * 0.2
        thermal = prediction * 0.3
    else:
        solar = 0
        wind = prediction * 0.3
        thermal = prediction * 0.7
    st.write(f"☀️ Solar: {solar:.2f} MW")
    st.write(f"🌬️ Wind: {wind:.2f} MW")
    st.write(f"🔥 Thermal: {thermal:.2f} MW")
    solar_cost = 2
    wind_cost = 3
    thermal_cost = 6
    total_cost = (solar * solar_cost +wind * wind_cost +thermal * thermal_cost)
    st.subheader("💰 Cost Estimation")
    st.write(f"Estimated Cost: ₹{total_cost:.2f}")
    st.subheader("📈 Demand Trend (Sample)")
sample_df = df.tail(100)
fig, ax = plt.subplots()
ax.plot(sample_df["datetime"], sample_df["demand"])
ax.set_xlabel("Time")
ax.set_ylabel("Demand (MW)")
ax.set_title("Electricity Demand Trend")
st.pyplot(fig)





%%writefile app.py
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

@st.cache_data
def load_data():
    df = pd.read_csv("DUQ_hourly.csv")
    df.rename(columns={"Datetime": "datetime", "DUQ_MW": "demand"}, inplace=True)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").dropna()
    return df

df = load_data()
df["hour"] = df["datetime"].dt.hour
df["day"] = df["datetime"].dt.dayofweek
df["month"] = df["datetime"].dt.month
df["is_weekend"] = df["day"].apply(lambda x: 1 if x >= 5 else 0)
df["prev_demand"] = df["demand"].shift(1)
df["rolling_avg"] = df["demand"].rolling(3).mean()
df = df.dropna()

@st.cache_resource
def train_model(df):
    X = df[["hour", "day", "month", "is_weekend", "prev_demand", "rolling_avg"]]
    y = df["demand"]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, mean_absolute_error(y, model.predict(X))

model, mae = train_model(df)

st.title("⚡ Electricity Demand Forecast")
st.write(f"**Model MAE:** {mae:.2f}")

hour = st.slider("Hour", 0, 23)
day = st.slider("Day (0=Mon)", 0, 6)
month = st.slider("Month", 1, 12)
prev_demand = st.number_input("Previous Demand (MW)", value=1500)
rolling_avg = st.number_input("Rolling Avg Demand", value=1500)

if st.button("Predict Demand"):
    input_data = np.array([[hour, day, month, (1 if day >= 5 else 0), prev_demand, rolling_avg]])
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Demand: {prediction:.2f} MW")

st.subheader("📈 Recent Trend")
st.line_chart(df.tail(100).set_index("datetime")["demand"])
!streamlit run app.py &
!npx localtunnel --port 8501
