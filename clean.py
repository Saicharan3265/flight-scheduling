import pandas as pd

# ========== STEP 1: Load dataset ==========
file_path = "/Users/apple/Desktop/jinx/Cleaned_Flight_Data.csv"   # your input dataset
df = pd.read_csv(file_path)

# ========== STEP 2: Drop empty rows ==========
df.dropna(how="all", inplace=True)

# ========== STEP 3: Drop rows missing key flight info ==========
required_columns = ["origin", "destination", "scheduled_dep", "actual_dep"]
df.dropna(subset=required_columns, inplace=True)

# ========== STEP 4: Convert numeric columns ==========
numeric_cols = ["flight_time", "departure_delay_min", "arrival_delay_min"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# ========== STEP 5: Convert datetime columns ==========
datetime_cols = ["scheduled_dep", "actual_dep", "scheduled_arr", "actual_arr", "date"]
for col in datetime_cols:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# ========== STEP 6: Fill missing actual_dep using scheduled_dep + departure_delay ==========
df["actual_dep"] = df.apply(
    lambda row: row["scheduled_dep"] + pd.to_timedelta(row["departure_delay_min"], unit="m") 
    if pd.isna(row["actual_dep"]) and pd.notna(row["scheduled_dep"]) else row["actual_dep"],
    axis=1
)

# ========== STEP 7: Fill missing actual_arr using scheduled_arr + arrival_delay ==========
df["actual_arr"] = df.apply(
    lambda row: row["scheduled_arr"] + pd.to_timedelta(row["arrival_delay_min"], unit="m") 
    if pd.isna(row["actual_arr"]) and pd.notna(row["scheduled_arr"]) else row["actual_arr"],
    axis=1
)

# ========== STEP 8: Save final cleaned dataset ==========
output_path = "/Users/apple/Desktop/jinx/Cleaned_Flight_Data_final.csv"
df.to_csv(output_path, index=False)

print(f"✅ Data cleaning completed. Final dataset saved at: {output_path}")
