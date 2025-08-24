import pandas as pd

# ----------------------------
# 1️⃣ Load optimized schedule
# ----------------------------
schedule = pd.read_csv('optimized_schedule_peak.csv')

# Convert assigned slot to minutes for easier calculations
slot_interval = 15
schedule['scheduled_minutes'] = schedule['assigned_slot'] * slot_interval

# ----------------------------
# 2️⃣ Function to simulate delay adjustment
# ----------------------------
def simulate_delay(flight_number, delay_change):
    """
    Adjust the scheduled departure for a flight and see cascading impact on same-origin flights.
    delay_change: minutes to add/subtract to scheduled departure
    """
    df = schedule.copy()
    
    # Find the target flight
    idx = df[df['flight_number']==flight_number].index
    if idx.empty:
        return f"Flight {flight_number} not found."
    idx = idx[0]
    
    # Adjust scheduled time
    df.at[idx, 'scheduled_minutes'] += delay_change
    
    # Simulate cascading delays: simple rule -> next flights at same airport get delayed proportionally
    origin = df.at[idx, 'origin']
    affected = df[df['origin']==origin].sort_values('scheduled_minutes').copy()
    delay_cascade = 0
    new_delays = []
    
    for i, row in affected.iterrows():
        if i == idx:
            row_delay = row['estimated_delay'] + delay_change
        else:
            # If previous flight delayed beyond original scheduled time, add proportionally
            prev_idx = affected.index.get_loc(i)-1
            prev_new = affected.iloc[prev_idx]['scheduled_minutes'] + delay_cascade if prev_idx >= 0 else 0
            row_delay = row['estimated_delay']
            if prev_new > row['scheduled_minutes']:
                row_delay += (prev_new - row['scheduled_minutes'])
        delay_cascade = row_delay - row['estimated_delay']
        new_delays.append(row_delay)
    
    affected['new_estimated_delay'] = new_delays
    return affected[['flight_number','origin','destination','slot_time','estimated_delay','new_estimated_delay']]

# ----------------------------
# 3️⃣ Function to calculate cascading impact score for all flights
# ----------------------------
def cascading_impact_scores():
    """
    Compute an impact score for each flight based on how much its delay affects subsequent flights.
    """
    df = schedule.copy()
    df['impact_score'] = 0
    
    for idx, row in df.iterrows():
        origin = row['origin']
        scheduled = row['scheduled_minutes']
        subsequent = df[(df['origin']==origin) & (df['scheduled_minutes']>scheduled)]
        impact = subsequent['estimated_delay'].sum()  # total delay caused downstream
        df.at[idx, 'impact_score'] = impact
    
    return df[['flight_number','origin','destination','estimated_delay','impact_score']].sort_values('impact_score', ascending=False)

# ----------------------------
# 4️⃣ Examples with safety checks
# ----------------------------
flight_to_simulate = 'AI101'  # Replace with a valid flight number from your CSV

sim_result = simulate_delay(flight_to_simulate, 15)
if isinstance(sim_result, pd.DataFrame):
    print("Simulation of 15-min delay adjustment:")
    print(sim_result.head(10))
else:
    print(sim_result)  # Flight not found

print("\nTop 10 flights with highest cascading delay impact:")
impact_df = cascading_impact_scores()
print(impact_df.head(10))
