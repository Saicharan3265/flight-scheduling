import pandas as pd
import numpy as np
import re

def clean_flight_sheet(df, time_window):
    """
    Cleans a single sheet of flight data, handling missing/embedded dates.
    """
    # Drop extra unnamed columns
    df = df.loc[:, ~df.columns.str.contains("Unnamed")]
    
    # Rename columns if present
    rename_map = {
        "Flight Number": "flight_number",
        "Date": "date",
        "From": "origin",
        "To": "destination",
        "Aircraft": "aircraft",
        "Flight time": "flight_time",
        "STD": "scheduled_dep",
        "ATD": "actual_dep",
        "STA": "scheduled_arr",
        "ATA": "actual_arr",
    }
    df = df.rename(columns={c: rename_map.get(c, c) for c in df.columns})
    
    # Remove empty rows
    if "flight_number" in df.columns:
        df = df.dropna(subset=["flight_number"], how="all")
    
    # Handle date column (some sheets may not have explicit column)
    if "date" not in df.columns:
        # Try to detect dates in any column
        possible_dates = df.apply(
            lambda row: pd.to_datetime(str(row.values), errors="coerce"), axis=1
        )
        df["date"] = possible_dates.ffill()
    
    # Strip whitespace
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan})
    
    # Ensure date is datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    
    # Extract actual arrival time (remove "Landed ...")
    if "actual_arr" in df.columns:
        df["actual_arr"] = df["actual_arr"].apply(
            lambda x: re.search(r"(\d{1,2}:\d{2}\s?[AP]M)", str(x)).group(1)
            if pd.notna(x) and re.search(r"(\d{1,2}:\d{2}\s?[AP]M)", str(x))
            else np.nan
        )
    
    # Convert time columns to datetime
    for col in ["scheduled_dep", "actual_dep", "scheduled_arr", "actual_arr"]:
        if col in df.columns:
            df[col] = pd.to_datetime(
                df["date"].astype(str) + " " + df[col].astype(str),
                errors="coerce"
            )
    
    # Compute delays in minutes
    if "scheduled_dep" in df.columns and "actual_dep" in df.columns:
        df["departure_delay_min"] = (
            (df["actual_dep"] - df["scheduled_dep"]).dt.total_seconds() / 60
        )
    if "scheduled_arr" in df.columns and "actual_arr" in df.columns:
        df["arrival_delay_min"] = (
            (df["actual_arr"] - df["scheduled_arr"]).dt.total_seconds() / 60
        )
    
    # Add time window info
    df["time_window"] = time_window
    
    return df


# ------------------- MAIN SCRIPT -------------------

# Load Excel file
file_path = "/Users/apple/Desktop/jinx/429e6e3f-281d-4e4c-b00a-92fb020cb2fcFlight_Data.xlsx"   # <-- change path if needed
xls = pd.ExcelFile(file_path)

all_cleaned = []

# Process each sheet
for sheet in xls.sheet_names:
    df_raw = pd.read_excel(file_path, sheet_name=sheet)
    df_clean = clean_flight_sheet(df_raw, sheet)
    all_cleaned.append(df_clean)

# Combine all sheets
df_all = pd.concat(all_cleaned, ignore_index=True)

# Save to CSV
df_all.to_csv("Cleaned_Flight_Data.csv", index=False)

print("✅ Cleaning complete. File saved as Cleaned_Flight_Data.csv")
print(df_all.head())
