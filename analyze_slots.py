# Step: Identify best and busiest slots per airport
import pandas as pd

# ----------------------------
# 1️⃣ Load optimized schedule
# ----------------------------
schedule = pd.read_csv('optimized_schedule_peak.csv')

# ----------------------------
# 2️⃣ Define slots in human-readable time (optional)
# ----------------------------
slot_interval = 15  # minutes
def slot_to_time(slot):
    h = (slot * slot_interval) // 60
    m = (slot * slot_interval) % 60
    return f"{h:02d}:{m:02d}"
schedule['slot_time'] = schedule['assigned_slot'].apply(slot_to_time)

# ----------------------------
# 3️⃣ Best takeoff/landing slots per airport
# ----------------------------
best_slots = schedule.groupby(['origin','assigned_slot'])['estimated_delay'].mean().reset_index()
best_slots.rename(columns={'estimated_delay':'avg_delay'}, inplace=True)
# Lowest average delays
best_slots_sorted = best_slots.sort_values(['origin','avg_delay'])

# Get top 3 best slots per airport
best_slots_top3 = best_slots_sorted.groupby('origin').head(3)
best_slots_top3['slot_time'] = best_slots_top3['assigned_slot'].apply(slot_to_time)
print("Best Slots (Lowest Delays) per Airport:")
print(best_slots_top3[['origin','assigned_slot','slot_time','avg_delay']])

# ----------------------------
# 4️⃣ Busiest slots per airport
# ----------------------------
busiest_slots = schedule.groupby(['origin','assigned_slot']).size().reset_index(name='num_flights')
# Sort by number of flights descending
busiest_slots_sorted = busiest_slots.sort_values(['origin','num_flights'], ascending=[True, False])

# Get top 3 busiest slots per airport
busiest_slots_top3 = busiest_slots_sorted.groupby('origin').head(3)
busiest_slots_top3['slot_time'] = busiest_slots_top3['assigned_slot'].apply(slot_to_time)
print("\nBusiest Slots (Most Flights) per Airport:")
print(busiest_slots_top3[['origin','assigned_slot','slot_time','num_flights']])

# ----------------------------
# 5️⃣ Save results
# ----------------------------
best_slots_top3.to_csv('best_takeoff_landing_slots.csv', index=False)
busiest_slots_top3.to_csv('busiest_slots.csv', index=False)
print("\nResults saved as 'best_takeoff_landing_slots.csv' and 'busiest_slots.csv'.")
