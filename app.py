import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Penguin Species Predictor", page_icon="🐧", layout="centered")
st.title("🐧 Penguin Species Predictor")
st.write("Enter the penguin's measurements and the model will predict its species.")

NUM = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CAT = ["island", "sex"]
COLUMNS = ["island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "sex"]


@st.cache_resource
def train_model():
    df = pd.read_csv("penguins.csv").dropna(subset=NUM)
    X = df[COLUMNS]
    y = df["species"]
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUM),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT),
    ])
    model = Pipeline([
        ("prep", prep),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    model.fit(X, y)
    return model


model = train_model()

col1, col2 = st.columns(2)

with col1:
    island = st.selectbox("Island", ["Biscoe", "Dream", "Torgersen"])
    sex = st.selectbox("Sex", ["MALE", "FEMALE"])
    bill_length = st.slider("Bill Length (mm)", 30.0, 60.0, 44.0, 0.1)

with col2:
    bill_depth = st.slider("Bill Depth (mm)", 13.0, 22.0, 17.0, 0.1)
    flipper = st.slider("Flipper Length (mm)", 170, 232, 197)
    mass = st.slider("Body Mass (g)", 2600, 6400, 4200, 50)

if st.button("Predict"):
    data = pd.DataFrame(
        [[island, bill_length, bill_depth, flipper, mass, sex]],
        columns=COLUMNS,
    )
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0]

    st.success(f"🐧 Species: **{prediction}** "
               f"({probability.max() * 100:.1f}% confident)")
    st.bar_chart(pd.DataFrame({"Probability": probability},
                              index=model.classes_))

st.caption("This is a practice project.")
