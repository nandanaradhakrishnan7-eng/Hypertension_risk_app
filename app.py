import json
import joblib
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Hypertension Risk & Air Quality", page_icon="🫀", layout="wide")

NAMES = {
    "v012": "Age", "v025": "Urban/Rural", "v133": "Education (years)", "v190": "Wealth index",
    "bmi": "BMI", "wh_ratio": "Waist-hip ratio", "s728a": "Diabetes", "s728c": "Respiratory disease",
    "s728d": "Thyroid disorder", "s728e": "Heart disease", "v201": "Children born",
    "v213": "Pregnant", "tobacco_user": "Tobacco use", "alcohol_user": "Alcohol use",
    "sh31": "Disability", "sh71": "Health insurance", "sh52": "Cooking fuel",
    "pm10": "PM10", "pm25": "PM2.5", "no2": "NO2", "so2": "SO2", "composite_aqi": "Overall AQI",
}
POLLUTION = ["pm10", "pm25", "no2", "so2", "composite_aqi"]


@st.cache_resource
def load_files():
    model = joblib.load("model_files/xgb_model.joblib")
    with open("model_files/config.json") as f:
        config = json.load(f)
    districts = pd.read_csv("model_files/district_table.csv")
    explainer = shap.TreeExplainer(model)
    return model, config, districts, explainer


model, config, districts, explainer = load_files()
districts["dhs_district"] = districts["dhs_district"].str.title()

def get_score(person, pollution):
    row = pd.DataFrame([{**person, **pollution}])[config["feature_columns"]]
    return float(model.predict_proba(row)[0, 1]), row


# ---------------- Sidebar: user inputs ----------------
st.sidebar.header("About you")
district_name = st.sidebar.selectbox("District", sorted(districts["dhs_district"].dropna().unique()))
age = st.sidebar.slider("Age", 15, 49, 30)
area = st.sidebar.radio("Area", ["Urban", "Rural"], horizontal=True)
education = st.sidebar.slider("Years of education", 0, 25, 10)
wealth = st.sidebar.selectbox("Wealth quintile", ["Poorest", "Poorer", "Middle", "Richer", "Richest"], index=2)
bmi = st.sidebar.number_input("BMI", 12.0, 60.0, 23.0, step=0.5)
whr = st.sidebar.number_input("Waist-hip ratio", 0.5, 1.5, 0.85, step=0.01)
children = st.sidebar.slider("Children ever born", 0, 15, 2)
fuel = st.sidebar.selectbox("Cooking fuel type", ["Stove", "Chullah", "Open fire", "Other"])

st.sidebar.subheader("Health & habits")
pregnant = st.sidebar.checkbox("Currently pregnant")
diabetes = st.sidebar.checkbox("Diabetes")
respiratory = st.sidebar.checkbox("Chronic respiratory disease / asthma")
thyroid = st.sidebar.checkbox("Thyroid disorder")
heart = st.sidebar.checkbox("Heart disease")
tobacco = st.sidebar.checkbox("Uses tobacco")
alcohol = st.sidebar.checkbox("Drinks alcohol")
disability = st.sidebar.checkbox("Has a disability in household")
insurance = st.sidebar.checkbox("Has health insurance")

person = {
    "v012": age,
    "v025": 1 if area == "Urban" else 2,
    "v133": education,
    "v190": ["Poorest", "Poorer", "Middle", "Richer", "Richest"].index(wealth) + 1,
    "bmi": bmi,
    "wh_ratio": whr,
    "s728a": int(diabetes), "s728c": int(respiratory), "s728d": int(thyroid), "s728e": int(heart),
    "v201": children,
    "v213": int(pregnant),
    "tobacco_user": int(tobacco),
    "alcohol_user": int(alcohol),
    "sh31": int(disability),
    "sh71": int(insurance),
    "sh52": {"Stove": 1, "Chullah": 2, "Open fire": 3, "Other": 6}[fuel],
}

district_row = districts[districts["dhs_district"] == district_name].iloc[0]
pollution = {c: float(district_row[c]) for c in POLLUTION}
score, row = get_score(person, pollution)
threshold = config["threshold"]

# ---------------- Main page ----------------
st.title("🫀 Hypertension Risk and Air Quality")
st.caption("Built on NFHS-5 (women 15-49) and district air-quality data. "
           )

tab1, tab2, tab3, tab4 = st.tabs(["My risk", "Does my district matter?", "What-if", "District view"])

# ---- Tab 1: risk + SHAP ----
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Model risk score", f"{score * 100:.0f}%")
        st.progress(min(score, 1.0))
        if score >= threshold:
            st.error("Flagged as HIGH risk by the model. Consider getting your blood pressure checked.")
        else:
            st.success("Not flagged as high risk by the model.")
        st.caption(f"Model threshold: {threshold * 100:.0f}%. This is a screening score, "
                   "not an exact probability.")
    with c2:
        st.subheader("Why this score?")
        values = explainer.shap_values(row)[0]
        shap_df = pd.DataFrame({"feature": [NAMES[f] for f in config["feature_columns"]], "effect": values})
        shap_df = shap_df.reindex(shap_df["effect"].abs().sort_values(ascending=False).index).head(8)
        shap_df = shap_df.iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(shap_df["feature"], shap_df["effect"],
                color=["#d62728" if v > 0 else "#2ca02c" for v in shap_df["effect"]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Red pushes risk up, green pushes risk down")
        st.pyplot(fig)

# ---- Tab 2: clean-air comparison ----
with tab2:
    st.subheader("Same person, different air")
    complete = districts.dropna(subset=POLLUTION)
    clean_row = complete.loc[complete["composite_aqi"].idxmin()]
    clean_pollution = {c: float(clean_row[c]) for c in POLLUTION}
    clean_score, _ = get_score(person, clean_pollution)

    a, b, c = st.columns(3)
    a.metric(f"In {district_name}", f"{score * 100:.1f}%")
    b.metric(f"In {clean_row['dhs_district']} (cleanest air)", f"{clean_score * 100:.1f}%")
    c.metric("Difference", f"{(score - clean_score) * 100:+.1f} points")

    compare = pd.DataFrame({
        "Pollutant": [NAMES[p] for p in POLLUTION],
        district_name: [pollution[p] for p in POLLUTION],
        clean_row["dhs_district"]: [clean_pollution[p] for p in POLLUTION],
    }).set_index("Pollutant")
    st.dataframe(compare.round(1))
    #st.caption("Only the five air-quality values change; everything else about you stays the same. "
               

# ---- Tab 3: what-if ----
with tab3:
    st.subheader("Move the sliders and watch the score")
    new_bmi = st.slider("BMI", 14.0, 45.0, float(bmi), step=0.5)
    new_whr = st.slider("Waist-hip ratio", 0.60, 1.20, float(whr), step=0.01)
    air_pct = st.slider("Air pollution level (% of your district's current level)", 25, 200, 100)

    new_person = {**person, "bmi": new_bmi, "wh_ratio": new_whr}
    new_pollution = {c: pollution[c] * air_pct / 100 for c in POLLUTION}
    new_score, _ = get_score(new_person, new_pollution)

    st.metric("New risk score", f"{new_score * 100:.1f}%", delta=f"{(new_score - score) * 100:+.1f} points vs now",
              delta_color="inverse")
    st.progress(min(new_score, 1.0))

# ---- Tab 4: district view ----
with tab4:
    st.subheader("Average predicted risk by district")
    view = districts.copy()
    view["avg_risk_%"] = view["avg_risk"] * 100
    st.write(f"{district_name}: average model risk {district_row['avg_risk'] * 100:.1f}%, "
             f"overall AQI {district_row['composite_aqi']:.0f}")

    left, right = st.columns(2)
    with left:
        st.caption("15 highest-risk districts")
        top = view.nlargest(15, "avg_risk_%").set_index("dhs_district")["avg_risk_%"]
        st.bar_chart(top)
    with right:
        st.caption("Air quality vs average risk (each dot is a district)")
        st.scatter_chart(view, x="composite_aqi", y="avg_risk_%")

    st.dataframe(view[["dhs_district", "avg_risk_%", "composite_aqi", "pm25", "pm10"]]
                 .sort_values("avg_risk_%", ascending=False).round(1), hide_index=True)
