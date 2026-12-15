"""Food Delivery Time Predictor (Streamlit)

Dataset: Food Delivery Dataset by Gaurav Malik (Kaggle), train.csv
https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset

Put train.csv in the same folder as this file. If it is missing, the app
asks you to upload it.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Food Delivery Time Predictor", layout="wide")
sns.set_theme(style="whitegrid")

DATA_FILE = "train.csv"
TARGET = "Time_taken(min)"
NUM_FEATURES = [
    "distance_km",
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Vehicle_condition",
    "multiple_deliveries",
    "order_hour",
]
CAT_FEATURES = [
    "Weatherconditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
]
FEATURES = NUM_FEATURES + CAT_FEATURES


def haversine(lat1, lon1, lat2, lon2):
    """Distance in km between two lat/lon points."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


@st.cache_data(show_spinner="Cleaning data...")
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = df.columns.str.strip()

    # The raw file has padded strings and "NaN " text values
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().replace({"NaN": np.nan, "nan": np.nan})

    # Target looks like "(min) 24"
    df[TARGET] = pd.to_numeric(df[TARGET].astype(str).str.extract(r"(\d+)")[0], errors="coerce")

    # Weather looks like "conditions Sunny"
    df["Weatherconditions"] = df["Weatherconditions"].str.replace("conditions ", "", regex=False)

    for col in ["Delivery_person_Age", "Delivery_person_Ratings", "Vehicle_condition", "multiple_deliveries"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Some coordinates are negative or zero, so use absolute values and drop zeros
    for col in ["Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").abs()
    coords = df[["Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"]]
    df = df[(coords > 1).all(axis=1)].copy()

    df["distance_km"] = haversine(
        df["Restaurant_latitude"], df["Restaurant_longitude"],
        df["Delivery_location_latitude"], df["Delivery_location_longitude"],
    )
    df = df[df["distance_km"] < 50]

    df["order_hour"] = pd.to_datetime(df["Time_Orderd"], format="%H:%M:%S", errors="coerce").dt.hour
    df["order_day"] = pd.to_datetime(df["Order_Date"], dayfirst=True, errors="coerce").dt.day_name()

    df = df.dropna(subset=FEATURES + [TARGET])
    df = df.drop(columns=[c for c in ["ID", "Delivery_person_ID"] if c in df.columns])
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner="Training model...")
def train_model(df: pd.DataFrame):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)],
        remainder="passthrough",
    )
    model = Pipeline([
        ("prep", pre),
        ("rf", RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, mean_absolute_error(y_test, pred), r2_score(y_test, pred)


def load_raw():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    st.warning(f"`{DATA_FILE}` not found next to app.py. Upload it below.")
    up = st.file_uploader("Upload train.csv from the Kaggle Food Delivery Dataset", type="csv")
    return pd.read_csv(up) if up else None


# ---------------------------------------------------------------- page
st.title("Food Delivery Time Predictor")
st.caption("Explore real delivery orders, then predict how long a delivery will take.")

raw = load_raw()
if raw is None:
    st.stop()

df = clean(raw)
if df.empty:
    st.error("No usable rows after cleaning. Check that the file is the Kaggle train.csv.")
    st.stop()

# Sidebar filters (apply to Explorer and Charts tabs)
st.sidebar.header("Data filters")
cities = st.sidebar.multiselect("City type", sorted(df["City"].unique()), default=sorted(df["City"].unique()))
traffic = st.sidebar.multiselect("Traffic", sorted(df["Road_traffic_density"].unique()), default=sorted(df["Road_traffic_density"].unique()))
max_dist = st.sidebar.slider("Max distance (km)", 1.0, float(np.ceil(df["distance_km"].max())), float(np.ceil(df["distance_km"].max())))

fdf = df[df["City"].isin(cities) & df["Road_traffic_density"].isin(traffic) & (df["distance_km"] <= max_dist)]

tab_data, tab_charts, tab_predict = st.tabs(["Data explorer", "Charts", "Predict delivery time"])

# ---------------------------------------------------------------- explorer
with tab_data:
    if fdf.empty:
        st.info("No orders match these filters. Widen them in the sidebar.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Orders", f"{len(fdf):,}")
        c2.metric("Avg delivery time", f"{fdf[TARGET].mean():.1f} min")
        c3.metric("Avg distance", f"{fdf['distance_km'].mean():.1f} km")
        c4.metric("Avg rider rating", f"{fdf['Delivery_person_Ratings'].mean():.2f}")
        st.dataframe(fdf.head(200))
        st.caption(f"Showing first 200 of {len(fdf):,} filtered orders.")

# ---------------------------------------------------------------- charts
with tab_charts:
    if fdf.empty:
        st.info("No orders match these filters. Widen them in the sidebar.")
    else:
        left, right = st.columns(2)

        with left:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            sns.histplot(fdf[TARGET], bins=25, kde=True, ax=ax)
            ax.set_title("How long deliveries take")
            ax.set_xlabel("Minutes")
            st.pyplot(fig)

        with right:
            order = ["Low", "Medium", "High", "Jam"]
            order = [o for o in order if o in fdf["Road_traffic_density"].unique()]
            fig, ax = plt.subplots(figsize=(6, 3.6))
            sns.boxplot(data=fdf, x="Road_traffic_density", y=TARGET, order=order, ax=ax)
            ax.set_title("Delivery time by traffic")
            ax.set_xlabel("Traffic")
            ax.set_ylabel("Minutes")
            st.pyplot(fig)

        left, right = st.columns(2)

        with left:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            sns.barplot(data=fdf, x="Weatherconditions", y=TARGET, ax=ax)
            ax.set_title("Average delivery time by weather")
            ax.set_xlabel("Weather")
            ax.set_ylabel("Minutes")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            st.pyplot(fig)

        with right:
            sample = fdf.sample(min(len(fdf), 3000), random_state=1)
            fig, ax = plt.subplots(figsize=(6, 3.6))
            sns.scatterplot(data=sample, x="distance_km", y=TARGET, alpha=0.3, ax=ax)
            ax.set_title("Distance vs delivery time")
            ax.set_xlabel("Distance (km)")
            ax.set_ylabel("Minutes")
            st.pyplot(fig)

        pivot = fdf.pivot_table(index="Road_traffic_density", columns="Weatherconditions",
                                values=TARGET, aggfunc="mean")
        fig, ax = plt.subplots(figsize=(8, 3.4))
        sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
        ax.set_title("Average minutes: traffic x weather")
        ax.set_xlabel("Weather")
        ax.set_ylabel("Traffic")
        st.pyplot(fig)

# ---------------------------------------------------------------- predict
with tab_predict:
    model, mae, r2 = train_model(df)
    st.write("Change the inputs and the prediction updates. The model is a random forest trained on the full cleaned dataset.")

    c1, c2, c3 = st.columns(3)
    with c1:
        distance = st.slider("Distance (km)", 0.5, float(np.ceil(df["distance_km"].max())), 5.0, 0.5)
        hour = st.slider("Order hour (24h)", 0, 23, 19)
        multi = st.slider("Deliveries in the same trip", 0, int(df["multiple_deliveries"].max()), 1)
    with c2:
        weather = st.selectbox("Weather", sorted(df["Weatherconditions"].unique()))
        traffic_in = st.selectbox("Traffic", sorted(df["Road_traffic_density"].unique()))
        city_in = st.selectbox("City type", sorted(df["City"].unique()))
    with c3:
        vehicle = st.selectbox("Vehicle", sorted(df["Type_of_vehicle"].unique()))
        order_type = st.selectbox("Order type", sorted(df["Type_of_order"].unique()))
        festival = st.radio("Festival day?", sorted(df["Festival"].unique()), horizontal=True)

    c1, c2, c3 = st.columns(3)
    age = c1.slider("Rider age", int(df["Delivery_person_Age"].min()), int(df["Delivery_person_Age"].max()), 30)
    rating = c2.slider("Rider rating", float(df["Delivery_person_Ratings"].min()),
                       float(df["Delivery_person_Ratings"].max()), 4.6, 0.1)
    veh_cond = c3.slider("Vehicle condition (0 worst, 3 best)", int(df["Vehicle_condition"].min()),
                         int(df["Vehicle_condition"].max()), 2)

    row = pd.DataFrame([{
        "distance_km": distance, "Delivery_person_Age": age, "Delivery_person_Ratings": rating,
        "Vehicle_condition": veh_cond, "multiple_deliveries": multi, "order_hour": hour,
        "Weatherconditions": weather, "Road_traffic_density": traffic_in, "Type_of_order": order_type,
        "Type_of_vehicle": vehicle, "Festival": festival, "City": city_in,
    }])[FEATURES]
    minutes = float(model.predict(row)[0])

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted delivery time", f"{minutes:.0f} min")
    m2.metric("Model average error (MAE)", f"{mae:.1f} min")
    m3.metric("Model R²", f"{r2:.2f}")

    # What-if curve: change distance, keep everything else as selected
    grid = np.linspace(0.5, float(np.ceil(df["distance_km"].max())), 40)
    curve = pd.concat([row] * len(grid), ignore_index=True)
    curve["distance_km"] = grid
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(grid, model.predict(curve))
    ax.axvline(distance, linestyle="--", color="gray")
    ax.set_title("Predicted time as distance changes (other inputs fixed)")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Minutes")
    st.pyplot(fig)
