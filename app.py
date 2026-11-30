import os

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")
st.title("🏠 House Price Prediction")

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Housing.csv")
DATASET_LINK = "https://www.kaggle.com/datasets/yasserh/housing-prices-dataset"

st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload a CSV file", type="csv")
st.sidebar.markdown(f"[Download sample dataset]({DATASET_LINK})")

if uploaded is not None:
    df = pd.read_csv(uploaded)
elif os.path.exists(DEFAULT_FILE):
    df = pd.read_csv(DEFAULT_FILE)
    st.sidebar.info("Using Housing.csv from the repository.")
else:
    st.info("Upload a CSV file in the sidebar to begin.")
    st.stop()

known = ["price", "saleprice", "sale_price", "house_price", "median_house_value"]
columns = list(df.columns)
default = next((i for i, c in enumerate(columns) if c.strip().lower() in known), len(columns) - 1)
target = st.sidebar.selectbox("Price column", columns, index=default)


@st.cache_resource(show_spinner="Training model...")
def train(df, target):
    df = df.drop_duplicates().copy()
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=[target])
    if len(df) < 20:
        return None

    X = df.drop(columns=[target])
    drop = [c for c in X.columns if c.lower() == "id"
            or (not pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 50)
            or X[c].isnull().all()]
    X = X.drop(columns=drop)
    if X.shape[1] == 0:
        return None

    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    X[cat_cols] = X[cat_cols].astype(object)

    model = Pipeline([
        ("prep", ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                              ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ])),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, df[target], test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, X, num_cols, r2_score(y_test, pred), mean_absolute_error(y_test, pred)


result = train(df, target)
if result is None:
    st.error("Need at least 20 rows with a numeric price and one usable feature column. "
             "Check the 'Price column' setting.")
    st.stop()
model, X, num_cols, r2, mae = result

left, right = st.columns(2)
left.metric("R² score (test data)", f"{r2:.2f}")
right.metric("Average error (MAE)", f"{mae:,.0f}")

with st.expander("View dataset"):
    st.dataframe(df.head(50))

st.subheader("Enter house details")
with st.form("house"):
    values = {}
    cols = st.columns(2)
    for i, name in enumerate(X.columns):
        box = cols[i % 2]
        series = X[name].dropna()
        if name in num_cols:
            whole = bool((series % 1 == 0).all())
            middle = series.median()
            values[name] = box.number_input(
                name,
                value=int(round(middle)) if whole else float(middle),
                step=1 if whole else 0.1,
                key=f"{target}_{name}",
            )
        else:
            values[name] = box.selectbox(name, sorted(series.unique(), key=str), key=f"{target}_{name}")
    submitted = st.form_submit_button("Predict price")

if submitted:
    price = model.predict(pd.DataFrame([values]))[0]
    st.success(f"Estimated price: {price:,.0f}")
