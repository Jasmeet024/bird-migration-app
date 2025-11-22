import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(page_title="Bird Migration App", layout="wide")
sns.set(style="whitegrid")

# ---------------------- HELPER: STAY CATEGORY ----------------------
def create_stay_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a stay-duration label from Rest_Stops:
      0–3  -> Short
      4–8  -> Medium
      9+   -> Long
    """
    def label(row):
        if row["Rest_Stops"] <= 3:
            return "Short"
        elif row["Rest_Stops"] <= 8:
            return "Medium"
        else:
            return "Long"

    df = df.copy()
    df["Stay_Category"] = df.apply(label, axis=1)
    return df

# ---------------------- DATA LOADING ----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("bird_migration_data.csv")
    df = create_stay_category(df)
    return df

# ---------------------- MODEL TRAINING (MIGRATION_SUCCESS) ----------------------
@st.cache_resource
def train_model(df):
    target_col = "Migration_Success"

    le = LabelEncoder()
    df_ml = df.copy()
    df_ml[target_col] = le.fit_transform(df_ml[target_col])

    # Features that match the sliders in Tab 2
    feature_cols = [
        "Flight_Distance_km",
        "Flight_Duration_hours",
        "Average_Speed_kmph",
        "Max_Altitude_m",
        "Min_Altitude_m",
        "Wind_Speed_kmph",
        "Humidity_%",
        "Rest_Stops",
        "Predator_Sightings",
        "Flock_Size",
        "Tag_Weight_g",
        "Observation_Counts",
    ]

    X = df_ml[feature_cols]
    y = df_ml[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)

    return model, le, feature_cols, acc

# ---------------------- MAIN APP ----------------------
df = load_data()
model, le, feature_cols, accuracy = train_model(df)

st.title("Bird Migration App")

tab1, tab2 = st.tabs(["Stay Duration Explorer", "Migration Outcome Predictor"])

# ======================================================================
# TAB 1: STAY DURATION EXPLORER (DESCRIPTIVE)
# ======================================================================
with tab1:
    st.subheader("Short / Medium / Long Stay Patterns")

    st.sidebar.header("Filters (Stay Duration Explorer)")
    species_options = ["All"] + sorted(df["Species"].unique().tolist())
    region_options = ["All"] + sorted(df["Region"].unique().tolist())
    weather_options = ["All"] + sorted(df["Weather_Condition"].unique().tolist())

    species_filter = st.sidebar.selectbox("Species", species_options, key="stay_species")
    region_filter = st.sidebar.selectbox("Region", region_options, key="stay_region")
    weather_filter = st.sidebar.selectbox("Weather", weather_options, key="stay_weather")

    filtered = df.copy()
    if species_filter != "All":
        filtered = filtered[filtered["Species"] == species_filter]
    if region_filter != "All":
        filtered = filtered[filtered["Region"] == region_filter]
    if weather_filter != "All":
        filtered = filtered[filtered["Weather_Condition"] == weather_filter]

    st.write(f"Showing **{len(filtered)}** birds after filters.")

    cols_to_show = [
        "Bird_ID",
        "Species",
        "Region",
        "Weather_Condition",
        "Rest_Stops",
        "Flight_Duration_hours",
        "Flight_Distance_km",
        "Stay_Category",
    ]
    st.dataframe(filtered[cols_to_show].head(50))

    # Plot 1: Distribution of Stay_Category
    st.markdown("#### Distribution of Stay Categories")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.countplot(data=filtered, x="Stay_Category",
                  order=["Short", "Medium", "Long"], ax=ax1)
    ax1.set_xlabel("Stay Category (proxy)")
    ax1.set_ylabel("Number of birds")
    st.pyplot(fig1)

    # Plot 2: Rest_Stops by Stay_Category
    st.markdown("#### Rest Stops by Stay Category")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=filtered, x="Stay_Category", y="Rest_Stops",
                order=["Short", "Medium", "Long"], ax=ax2)
    st.pyplot(fig2)

    # Plot 3: Stay_Category by top 5 species
    st.markdown("#### Stay Categories by Species (top 5 species)")
    top_species = filtered["Species"].value_counts().head(5).index.tolist()
    small = filtered[filtered["Species"].isin(top_species)]

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    sns.countplot(
        data=small,
        x="Species",
        hue="Stay_Category",
        order=top_species,
        hue_order=["Short", "Medium", "Long"],
        ax=ax3,
    )
    ax3.set_ylabel("Count")
    st.pyplot(fig3)

    st.info(
        "`Stay_Category` is a **proxy** for stay duration created from `Rest_Stops` "
        "(0–3 = Short, 4–8 = Medium, 9+ = Long). "
        "This mirrors our real BBO goal of classifying owls as resident, migrant, or vagrant "
        "based on how long they remain near the station."
    )

# ======================================================================
# TAB 2: MIGRATION OUTCOME PREDICTOR (SLIDERS)
# ======================================================================
with tab2:
    st.subheader("Model: Predict Migration Success (Successful vs Failed)")
    st.write(f"Test Accuracy on public dataset: **{accuracy:.2f}**")

    st.markdown("### Try a hypothetical bird (sliders)")

    col1, col2 = st.columns(2)

    # ---------- LEFT COLUMN ----------
    with col1:
        flight_distance = st.number_input(
            "Flight Distance (km)", 500.0, 4500.0, 2500.0, step=50.0
        )
        flight_duration = st.number_input(
            "Flight Duration (hours)", 10.0, 100.0, 50.0, step=5.0
        )
        avg_speed = st.number_input(
            "Average Speed (km/h)", 30.0, 70.0, 50.0, step=1.0
        )
        max_alt = st.number_input(
            "Max Altitude (m)", 1000, 10000, 5500, step=250
        )
        min_alt = st.number_input(
            "Min Altitude (m)", 100, 900, 500, step=50
        )

    # ---------- RIGHT COLUMN ----------
    with col2:
        wind_speed = st.number_input(
            "Wind Speed (km/h)", 0.0, 80.0, 20.0, step=2.0
        )
        humidity = st.slider("Humidity (%)", 0, 100, 60, step=5)
        rest_stops = st.slider("Rest Stops", 0, 14, 7, step=1)
        predators = st.slider("Predator Sightings", 0, 9, 3, step=1)
        flock_size = st.slider("Flock Size", 1, 500, 200, step=10)
        tag_weight = st.number_input(
            "Tag Weight (g)", 5.0, 30.0, 15.0, step=0.5
        )
        obs_counts = st.slider("Observation Counts", 1, 100, 50, step=5)

    if st.button("Predict Migration Outcome"):
        # Build input row in same order as feature_cols
        user_df = pd.DataFrame(
            [[
                flight_distance,
                flight_duration,
                avg_speed,
                max_alt,
                min_alt,
                wind_speed,
                humidity,
                rest_stops,
                predators,
                flock_size,
                tag_weight,
                obs_counts,
            ]],
            columns=feature_cols,
        )

        # Predict
        pred = model.predict(user_df)[0]
        proba_vec = model.predict_proba(user_df)[0]
        classes_encoded = model.classes_
        classes_decoded = le.inverse_transform(classes_encoded)

        pred_label = le.inverse_transform([pred])[0]
        pred_conf = proba_vec[classes_encoded.tolist().index(pred)]

        st.success(f"Predicted Migration Outcome: **{pred_label}**")
        st.write(f"Model confidence for this class: **{pred_conf:.2f}**")

        # Class probabilities table
        st.markdown("#### Class Probabilities")
        proba_df = pd.DataFrame({
            "Outcome": classes_decoded,
            "Probability": proba_vec
        })
        st.table(proba_df)

        # One-row summary
        st.markdown("#### Details of this hypothetical bird")
        result_row = user_df.copy()
        result_row["Predicted_Outcome"] = pred_label
        result_row["Confidence"] = pred_conf
        st.dataframe(result_row)
