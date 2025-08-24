"""
Flight Delay Analysis
---------------------
This script analyzes flight schedules to:
1. Find best/worst time slots for departures/arrivals
2. Identify busiest hours
3. Generate plots and reports
"""

import pandas as pd
import matplotlib.pyplot as plt


# -------------------------
# Data Loading & Preprocessing
# -------------------------

def load_and_prepare(file_path):
    """Load cleaned flight dataset and prepare features."""
    df = pd.read_csv(file_path)

    # Parse datetime columns safely
    datetime_cols = ["scheduled_dep", "actual_dep", "scheduled_arr", "actual_arr", "date"]
    for col in datetime_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Extract departure hour (0–23) from scheduled_dep
    if "scheduled_dep" in df.columns:
        df["dep_hour"] = df["scheduled_dep"].dt.hour
    else:
        raise ValueError("❌ 'scheduled_dep' column missing in dataset!")

    return df


# -------------------------
# Analysis Functions
# -------------------------

def analyze_delays(df):
    """Summarize delays and congestion by time window and departure hour."""
    summary = (
        df.groupby(["time_window", "dep_hour"])
        .agg(
            avg_dep_delay=("departure_delay_min", "mean"),
            avg_arr_delay=("arrival_delay_min", "mean"),
            total_flights=("departure_delay_min", "count"),  # count flights by rows
            pct_delayed=("departure_delay_min", lambda x: (x > 15).mean() * 100),
        )
        .reset_index()
    )
    return summary


def find_best_and_worst(summary, output_path="BestWorst_Report.csv"):
    """Find best and worst slots based on average delay and save as CSV."""
    best = summary.sort_values("avg_dep_delay").head(3)   # Top 3 best slots
    worst = summary.sort_values("avg_dep_delay", ascending=False).head(3)  # Top 3 worst slots
    result = pd.concat([best, worst])
    result.to_csv(output_path, index=False)
    print("✅ Best/Worst time slots saved to:", output_path)
    return result


def plot_busiest(summary, output_path="Busiest_Hours.png"):
    """Plot busiest hours based on number of flights."""
    plt.figure(figsize=(10, 5))

    busiest = summary.groupby("dep_hour")["total_flights"].sum()

    if busiest.empty:
        print("⚠️ No data available for busiest hours (check datetime parsing).")
        return

    busiest.plot(kind="bar", color="skyblue", edgecolor="black")
    plt.xlabel("Scheduled Departure Hour")
    plt.ylabel("Number of Flights")
    plt.title("Busiest Hours of the Day (All Windows)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print("✅ Busiest hours plot saved to:", output_path)


# -------------------------
# Main Workflow
# -------------------------

def main():
    file_path = "/Users/apple/Desktop/jinx/Cleaned_Flight_Data_final.csv"  # <-- make sure this file exists

    print("📂 Loading dataset...")
    df = load_and_prepare(file_path)

    print("📊 Analyzing delays...")
    summary = analyze_delays(df)

    print("📝 Generating Best/Worst report...")
    best_worst = find_best_and_worst(summary)

    print("📈 Plotting busiest hours...")
    plot_busiest(summary)

    print("\n🎯 Analysis Completed!")
    print(best_worst)


if __name__ == "__main__":
    main()
