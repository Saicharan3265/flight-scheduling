import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# NLP
import spacy
from sentence_transformers import SentenceTransformer, util

# ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(page_title="Flight Ops: Delays, Slots, NLP & What-If", layout="wide")

# -------------------------------------------------
# Load data
# -------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("/Users/apple/Desktop/jinx/Cleaned_Flight_Data_final.csv")

    # Parse datetimes robustly
    for col in ["scheduled_dep", "actual_dep", "scheduled_arr", "actual_arr", "date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Derive features for modeling/analysis
    if "scheduled_dep" in df.columns:
        df["hour"] = df["scheduled_dep"].dt.hour
    else:
        df["hour"] = np.nan

    if "date" in df.columns:
        df["dayofweek"] = df["date"].dt.dayofweek
    else:
        df["dayofweek"] = np.nan

    # Ensure delay columns exist
    for c in ["departure_delay_min", "arrival_delay_min"]:
        if c not in df.columns:
            df[c] = np.nan

    # 🟡 CHANGED: Make category-safe string copies for plotting/grouping to avoid TypeErrors
    if "scheduled_dep" in df.columns:
        df["scheduled_dep_str"] = df["scheduled_dep"].dt.strftime("%H:%M").fillna("Unknown")
    else:
        df["scheduled_dep_str"] = "Unknown"

    if "time_window" in df.columns:
        df["time_window_str"] = df["time_window"].astype(str)
    else:
        df["time_window_str"] = "Unknown"

    return df

flights = load_data()

# Base frame for delay analysis
delays_base = flights[[
    "flight_number","origin","destination","aircraft","hour","dayofweek",
    "departure_delay_min","arrival_delay_min","time_window_str","scheduled_dep_str"
]].copy()

delays = delays_base.dropna(subset=["hour","departure_delay_min"]).copy()
delays["hour"] = delays["hour"].astype(int)

# Pre-compute global aggregates (also recomputed per-airport later)
best_slots_global = (delays.groupby("hour")["departure_delay_min"]
                     .mean().reset_index().rename(columns={"hour":"slot","departure_delay_min":"avg_delay_min"}))

busy_slots_global = (delays.groupby("hour").size()
                     .reset_index(name="flight_count").rename(columns={"hour":"slot"}))

cascading_global = (flights.groupby("flight_number")["departure_delay_min"]
                    .sum(min_count=1).nlargest(5).reset_index().dropna())

# -------------------------------------------------
# NLP setup (open-source)
# -------------------------------------------------
@st.cache_resource
def load_nlp_models():
    nlp_ = spacy.load("en_core_web_sm")
    st_model = SentenceTransformer("all-MiniLM-L6-v2")
    return nlp_, st_model

nlp, st_embed = load_nlp_models()

query_map = {
    "best slots": "best",
    "busiest slots": "busy",
    "delay analysis": "delay",
    "cascading delays": "cascading"
}
query_embeds = {k: st_embed.encode(k, convert_to_tensor=True) for k in query_map.keys()}

# -------------------------------------------------
# ML model for schedule tuning (trained on full dataset)
# -------------------------------------------------
@st.cache_resource
def train_delay_model(df: pd.DataFrame):
    data = df.dropna(subset=["departure_delay_min","hour"]).copy()
    if data.empty:
        return None

    feat_cols = [c for c in ["origin","destination","aircraft","time_window_str","hour","dayofweek"] if c in data.columns]
    if not feat_cols:
        return None

    X = data[feat_cols]
    y = data["departure_delay_min"].clip(lower=0)

    cat_cols = [c for c in feat_cols if X[c].dtype == "object"]
    num_cols = [c for c in feat_cols if c not in cat_cols]

    # Simple imputation consistent with training pipeline
    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        X[c] = X[c].fillna("UNKNOWN")

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols)
        ]
    )

    model = Pipeline(steps=[
        ("pre", pre),
        ("rf", RandomForestRegressor(n_estimators=250, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    return model, feat_cols, cat_cols, num_cols

ml_artifacts = train_delay_model(flights)

def predict_delay_for_slot(base_features: dict, hour: int) -> float:
    if ml_artifacts is None:
        return np.nan
    model, feat_cols, _, _ = ml_artifacts
    f = base_features.copy()
    f["hour"] = hour
    for c in feat_cols:
        if c not in f:
            f[c] = np.nan
    X = pd.DataFrame([f])[feat_cols]
    for c in X.select_dtypes(include=[np.number]).columns:
        X[c] = X[c].fillna(X[c].median())
    for c in X.select_dtypes(include=['object']).columns:
        X[c] = X[c].fillna("UNKNOWN")
    return float(model.predict(X)[0])

# -------------------------------------------------
# Sidebar: navigation + airport filter
# -------------------------------------------------
st.sidebar.title("Navigation")
tab = st.sidebar.radio("Go to", ["Overview", "Analysis Plots", "Schedule Tuning (What-If)", "Ask with NLP"])

# 🟡 CHANGED: Airport selector with “All Airports” option
all_airports = sorted(set(flights.get("origin", pd.Series([])).dropna().unique())
                      .union(set(flights.get("destination", pd.Series([])).dropna().unique())))
selected_airport = st.sidebar.selectbox("Airport scope", ["All Airports"] + all_airports)

# 🟡 CHANGED: Filtered views by airport selection
if selected_airport == "All Airports":
    f_df = flights.copy()
    d_df = delays.copy()
else:
    mask = (flights["origin"] == selected_airport) | (flights["destination"] == selected_airport)
    f_df = flights[mask].copy()
    d_df = delays[(delays["origin"] == selected_airport) | (delays["destination"] == selected_airport)].copy()

# Recompute per-airport aggregates
best_slots = (d_df.groupby("hour")["departure_delay_min"].mean()
              .reset_index().rename(columns={"hour":"slot","departure_delay_min":"avg_delay_min"}))
busy_slots = (d_df.groupby("hour").size().reset_index(name="flight_count").rename(columns={"hour":"slot"}))
cascading = (f_df.groupby("flight_number")["departure_delay_min"]
             .sum(min_count=1).nlargest(5).reset_index().dropna())

# -------------------------------------------------
# OVERVIEW
# -------------------------------------------------
if tab == "Overview":
    scope = selected_airport if selected_airport != "All Airports" else "Overall"
    st.title(f"✈️ Flight Operations Dashboard — {scope}")

    st.markdown("""
**Covers your objectives:**
1) Open-source AI (spaCy + SentenceTransformers) for NLP queries.  
2) Best time to takeoff/landing (delays by scheduled hour).  
3) Busiest time slots to avoid (flight counts by hour).  
4) What-If schedule tuning model (scikit-learn RF).  
5) Biggest cascading impact flights (proxy via accumulated delays).  
""")

    st.subheader("Dataset Overview")

    # 🟡 CHANGED: Safe preview — convert to strings & limit rows to avoid TypeErrors/render load
    df_display = f_df.copy()
    for col in df_display.columns:
        df_display[col] = df_display[col].astype(str)
    st.dataframe(df_display.head(50), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows (scope)", len(f_df))
    with col2:
        st.metric("Avg Dep Delay (min)", f"{np.nanmean(f_df['departure_delay_min']):.1f}")
    with col3:
        st.metric("Unique Flights", f_df["flight_number"].nunique())

# -------------------------------------------------
# ANALYSIS PLOTS
# -------------------------------------------------
elif tab == "Analysis Plots":
    scope = selected_airport if selected_airport != "All Airports" else "Overall"
    st.title(f"📊 Analysis & Insights — {scope}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Best Takeoff/Landing Slots (Lowest Avg Delay)")
        if not best_slots.empty:
            fig1 = px.bar(best_slots, x="slot", y="avg_delay_min", title="Average Delay by Hour Slot")
            st.plotly_chart(fig1, use_container_width=True)
            top3 = best_slots.sort_values("avg_delay_min").head(3)
            st.markdown(f"✅ Best slots: **{', '.join(map(str, top3['slot'].tolist()))}** "
                        f"(avg delay ~ **{top3['avg_delay_min'].mean():.1f} min**)")
        else:
            st.info("Not enough data to compute best slots.")

    with c2:
        st.subheader("Busiest Slots (Flights per Hour)")
        if not busy_slots.empty:
            fig2 = px.bar(busy_slots, x="slot", y="flight_count", title="Flights per Hour Slot")
            st.plotly_chart(fig2, use_container_width=True)
            busiest = busy_slots.sort_values("flight_count", ascending=False).head(3)
            st.markdown(f"⚠️ Busiest slots: **{', '.join(map(str, busiest['slot'].tolist()))}** "
                        f"(~ **{int(busiest['flight_count'].sum())} flights** total)")
        else:
            st.info("Not enough data to compute busiest slots.")

    st.subheader("Average Departure Delay by Hour")
    if not d_df.empty:
        hourly = d_df.groupby("hour")["departure_delay_min"].mean().reset_index()
        fig3 = px.line(hourly, x="hour", y="departure_delay_min", markers=True, title="Avg Delay per Hour")
        st.plotly_chart(fig3, use_container_width=True)
        worst = hourly.sort_values("departure_delay_min", ascending=False).iloc[0]
        st.markdown(f"⏰ Worst hour ≈ **{int(worst['hour'])}:00** "
                    f"(avg delay **{worst['departure_delay_min']:.1f} min**)")
    else:
        st.info("Delay data unavailable for hourly analysis.")

    st.subheader("Top Flights by Accumulated Departure Delay (Cascading Proxy)")
    if not cascading.empty:
        fig4 = px.bar(cascading, x="flight_number", y="departure_delay_min",
                      title="Flights with Highest Total Dep Delay")
        st.plotly_chart(fig4, use_container_width=True)
    else:
        st.info("Not enough data to compute cascading proxy.")

# -------------------------------------------------
# SCHEDULE TUNING (WHAT-IF)
# -------------------------------------------------
elif tab == "Schedule Tuning (What-If)":
    scope = selected_airport if selected_airport != "All Airports" else "Overall"
    st.title(f"🛠️ Schedule Tuning — {scope}")

    if ml_artifacts is None:
        st.warning("Not enough data to train the prediction model. Ensure 'hour' and 'departure_delay_min' exist.")
    else:
        # Choose flight within scope that has an hour
        selectable = f_df.dropna(subset=["hour"]).copy()
        if selectable.empty:
            st.info("No flights with valid 'hour' in this scope.")
        else:
            selectable["label"] = selectable["flight_number"].astype(str) + " | " + \
                                  selectable["origin"].astype(str) + " → " + selectable["destination"].astype(str) + \
                                  " | " + selectable["scheduled_dep_str"].astype(str)

            chosen = st.selectbox("Select a flight", selectable.index, format_func=lambda i: selectable.loc[i, "label"])
            base = selectable.loc[chosen]

            colA, colB, colC = st.columns(3)
            with colA:
                st.write(f"**Flight:** {base.get('flight_number')}")
                st.write(f"**Route:** {base.get('origin')} → {base.get('destination')}")
            with colB:
                st.write(f"**Scheduled:** {base.get('scheduled_dep')}")
                st.write(f"**Observed dep delay:** {base.get('departure_delay_min'):.1f} min")
            with colC:
                st.write(f"**Hour:** {int(base.get('hour')) if pd.notna(base.get('hour')) else 'NA'}")
                st.write(f"**DayOfWeek:** {int(base.get('dayofweek')) if pd.notna(base.get('dayofweek')) else 'NA'}")

            # Build feature dict for prediction
            feat = {}
            for k in ["origin","destination","aircraft","time_window_str","dayofweek"]:
                if k in flights.columns:
                    feat[k] = base.get(k)

            new_hour = st.slider("Choose a new scheduled HOUR (0–23)", 0, 23, int(base["hour"]))

            # Predict across the day
            pred_curve = [{"hour": h, "predicted_delay": predict_delay_for_slot(feat, h)} for h in range(24)]
            curve_df = pd.DataFrame(pred_curve).dropna()

            current_pred = predict_delay_for_slot(feat, int(base["hour"]))
            new_pred = predict_delay_for_slot(feat, new_hour)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Predicted delay @ current hour", f"{current_pred:.1f} min" if pd.notna(current_pred) else "NA")
            with c2:
                st.metric("Predicted delay @ new hour", f"{new_pred:.1f} min" if pd.notna(new_pred) else "NA")
            with c3:
                delta = (new_pred - current_pred) if (pd.notna(new_pred) and pd.notna(current_pred)) else np.nan
                sign = "+" if pd.notna(delta) and delta >= 0 else ""
                st.metric("Δ Delay (new - current)", f"{sign}{delta:.1f} min" if pd.notna(delta) else "NA")

            st.subheader("Predicted Delay vs Hour (What-If Curve)")
            if not curve_df.empty:
                figp = px.line(curve_df, x="hour", y="predicted_delay", markers=True,
                               title="Predicted Delay Across the Day")
                st.plotly_chart(figp, use_container_width=True)

            # Congestion proxy at origin
            if "origin" in flights.columns:
                origin = base.get("origin")
                cong_current = len(f_df[(f_df["origin"] == origin) & (f_df["hour"] == base["hour"])])
                cong_new = len(f_df[(f_df["origin"] == origin) & (f_df["hour"] == new_hour)])
                st.subheader("Congestion Check (Origin Airport Volume)")
                st.write(f"Flights @ **{origin}** during **{int(base['hour'])}:00** → **{cong_current}**")
                st.write(f"Flights @ **{origin}** during **{new_hour}:00** → **{cong_new}**")
                st.caption("Note: Simple volume proxy; detailed capacity modeling may include runway/ATC constraints.")

# -------------------------------------------------
# ASK WITH NLP
# -------------------------------------------------
elif tab == "Ask with NLP":
    scope = selected_airport if selected_airport != "All Airports" else "Overall"
    st.title(f"🤖 Ask with NLP — {scope}")

    user_query = st.text_input("Ask (e.g., 'What are the busiest slots?' or 'Best time to depart?')")
    if user_query:
        qv = st_embed.encode(user_query, convert_to_tensor=True)
        scores = {k: float(util.cos_sim(qv, v)) for k, v in query_embeds.items()}
        best_key = max(scores, key=scores.get)
        st.write(f"🔍 Interpreted as: **{best_key}**")

        if query_map[best_key] == "best":
            st.subheader("📌 Best Takeoff/Landing Slots")
            if not best_slots.empty:
                summary = best_slots.sort_values("avg_delay_min").head(3)
                best_times = ", ".join(summary["slot"].astype(str).tolist())
                avg_delay = round(summary["avg_delay_min"].mean(), 2)
                st.markdown(f"✅ Best slots: **{best_times}** (avg delay **{avg_delay} min**).")
                fig = px.bar(best_slots, x="slot", y="avg_delay_min", title="Best Time Slots (Lowest Delay)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough data to compute best slots.")

        elif query_map[best_key] == "busy":
            st.subheader("📌 Busiest Slots")
            if not busy_slots.empty:
                busiest = busy_slots.sort_values("flight_count", ascending=False).head(3)
                times = ", ".join(busiest["slot"].astype(str).tolist())
                count = int(busiest["flight_count"].sum())
                st.markdown(f"⚠️ Busiest slots: **{times}** (~ **{count} flights** total).")
                fig = px.bar(busy_slots, x="slot", y="flight_count", title="Busiest Time Slots")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough data to compute busiest slots.")

        elif query_map[best_key] == "delay":
            st.subheader("📌 Delay Insights")
            if not d_df.empty:
                hourly = d_df.groupby("hour")["departure_delay_min"].mean().reset_index()
                worst = hourly.sort_values("departure_delay_min", ascending=False).iloc[0]
                st.markdown(f"⏰ Worst hour ≈ **{int(worst['hour'])}:00** "
                            f"(avg delay **{worst['departure_delay_min']:.1f} min**).")
                fig = px.line(hourly, x="hour", y="departure_delay_min", markers=True,
                              title="Average Delay per Hour")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Delay data unavailable for hourly analysis.")

        elif query_map[best_key] == "cascading":
            st.subheader("📌 Cascading Delay Flights")
            if not cascading.empty:
                top_flights = ", ".join(cascading["flight_number"].astype(str).tolist())
                st.markdown(f"🔗 Flights with biggest cascading impact (proxy): **{top_flights}**.")
                fig = px.bar(cascading, x="flight_number", y="departure_delay_min",
                             title="Top Cascading Delay Flights")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough data to compute cascading proxy.")
