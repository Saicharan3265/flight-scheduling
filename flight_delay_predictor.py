# flight_delay_predictor.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ---------------------------
# STEP 1: Load and Explore Data
# ---------------------------
def load_data(filepath):
    df = pd.read_csv(filepath)
    print("✅ Data loaded. Shape:", df.shape)
    print("📌 Columns:", df.columns.tolist())
    return df

# ---------------------------
# STEP 1B: Regression Model
# ---------------------------
def regression_model(df):
    # Encode time_window (categorical → numeric)
    le = LabelEncoder()
    df["time_window_encoded"] = le.fit_transform(df["time_window"].astype(str))

    features = ["time_window_encoded"]
    target = "departure_delay_min"

    df = df.dropna(subset=[target])   # drop rows where target is NaN
    X = df[features]
    y = df[target]

    model = LinearRegression()
    model.fit(X, y)

    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)

    print(f"✅ Regression Model Trained. MAE = {mae:.2f} minutes")
    return model, le

# ---------------------------
# STEP 2: Clustering
# ---------------------------
def cluster_flights(df, n_clusters=4):
    features = ["departure_delay_min", "arrival_delay_min", "time_window_encoded"]
    cluster_df = df[features].copy()

    cluster_df = cluster_df.fillna(cluster_df.mean())   # handle NaNs

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_df)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # Visualize clusters
    plt.figure(figsize=(8,6))
    plt.scatter(
        df["departure_delay_min"],
        df["arrival_delay_min"],
        c=df["cluster"], cmap="viridis", alpha=0.6
    )
    plt.xlabel("Departure Delay (min)")
    plt.ylabel("Arrival Delay (min)")
    plt.title("Flight Clusters (Delay Patterns)")
    plt.colorbar(label="Cluster")
    plt.show()

    return df, kmeans

# ---------------------------
# STEP 3: Find busiest time slots
# ---------------------------
def busiest_time_slots(df, save_csv=True):
    slot_stats = df.groupby("time_window").agg(
        total_flights=("flight_number", "count"),
        avg_dep_delay=("departure_delay_min", "mean"),
        avg_arr_delay=("arrival_delay_min", "mean")
    ).reset_index().sort_values("total_flights", ascending=False)

    print("\n📊 Busiest Time Slots at the Airport:")
    print(slot_stats)

    # Save to CSV
    if save_csv:
        slot_stats.to_csv("optimised_schedule_peak.csv", index=False)
        print("💾 Saved results to optimised_schedule_peak.csv")

    return slot_stats

# ---------------------------
# STEP 4: Find best schedule time
# ---------------------------
def best_schedule_time(df):
    slot_stats = df.groupby("time_window").agg(
        avg_dep_delay=("departure_delay_min", "mean")
    ).reset_index()

    best_slot = slot_stats.loc[slot_stats["avg_dep_delay"].idxmin()]
    print(f"\n✅ Best time to schedule flights: {best_slot['time_window']} "
          f"(Avg Departure Delay = {best_slot['avg_dep_delay']:.2f} mins)")
    return best_slot

# ---------------------------
# STEP 5: Plot busiest vs best slots
# ---------------------------
def plot_slots(slot_stats, best_slot):
    plt.figure(figsize=(10,6))
    plt.bar(slot_stats["time_window"], slot_stats["total_flights"], color="skyblue", alpha=0.7, label="Total Flights")
    plt.ylabel("Number of Flights")
    plt.xlabel("Time Window")
    plt.title("Busiest vs Best Time Slots")

    # Highlight best slot
    plt.bar(best_slot["time_window"], best_slot["avg_dep_delay"]*5, color="orange", label="Best Slot (Lowest Delay)")

    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ---------------------------
# MAIN EXECUTION
# ---------------------------
if __name__ == "__main__":
    df = load_data("/Users/apple/Desktop/jinx/Cleaned_Flight_Data_final.csv")

    # Step 1: Regression
    reg_model, le = regression_model(df)

    # Step 2: Clustering
    clustered_df, model = cluster_flights(df, n_clusters=4)

    print(clustered_df[["flight_number", "departure_delay_min", "arrival_delay_min", "time_window", "cluster"]].head())

    # Step 3: Busiest Time Slots + Save CSV
    slot_stats = busiest_time_slots(df, save_csv=True)

    # Step 4: Best Schedule Time
    best_slot = best_schedule_time(df)

    # Step 5: Plot
    plot_slots(slot_stats, best_slot)
