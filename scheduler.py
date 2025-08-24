import pandas as pd
from ortools.sat.python import cp_model

# ----------------------------
# 1️⃣ Load dataset
# ----------------------------
flight_data = pd.read_csv('/Users/apple/Desktop/jinx/Cleaned_Flight_Data.csv')

# ----------------------------
# 2️⃣ Assign correct columns
# ----------------------------
flight_id_col = 'flight_number'
origin_col = 'origin'
destination_col = 'destination'
dep_col = 'scheduled_dep'
delay_col = 'departure_delay_min'

flight_data[delay_col] = flight_data[delay_col].fillna(0)

# ----------------------------
# 3️⃣ Convert departure times into slots
# ----------------------------
slot_interval = 15  # minutes
total_slots = 24 * 60 // slot_interval

def time_to_slot(time_str):
    try:
        h, m = map(int, str(time_str).split(':'))
        return (h * 60 + m) // slot_interval
    except:
        return 0

flight_data['departure_slot'] = flight_data[dep_col].apply(time_to_slot)

# ----------------------------
# 4️⃣ Define peak-hour slots
# ----------------------------
# Example: 7–10 AM (7*60 to 10*60), 5–8 PM (17*60 to 20*60)
peak_hours = list(range(7*60//slot_interval, 10*60//slot_interval)) + \
             list(range(17*60//slot_interval, 20*60//slot_interval))

# Penalty for assigning flight to peak-hour slot
peak_penalty = 5  # adjustable weight

# ----------------------------
# 5️⃣ Initialize OR-Tools model
# ----------------------------
model = cp_model.CpModel()
flights = flight_data.index.tolist()
slots = range(total_slots)

x = {}
for f in flights:
    for s in slots:
        x[f, s] = model.NewBoolVar(f'flight_{f}_slot_{s}')

# ----------------------------
# 6️⃣ Constraints
# ----------------------------
for f in flights:
    model.Add(sum(x[f, s] for s in slots) == 1)

airport_capacity = 10
airports = flight_data[origin_col].unique()
for s in slots:
    for airport in airports:
        model.Add(sum(x[f, s] for f in flights if flight_data.loc[f, origin_col] == airport) <= airport_capacity)

# ----------------------------
# 7️⃣ Objective: minimize delays + peak-hour penalties
# ----------------------------
objective_terms = []

for f in flights:
    for s in slots:
        term = flight_data.loc[f, delay_col]  # estimated delay
        if s in peak_hours:
            term += peak_penalty  # add penalty for peak hour
        objective_terms.append(x[f, s] * term)

model.Minimize(sum(objective_terms))

# ----------------------------
# 8️⃣ Solve model
# ----------------------------
solver = cp_model.CpSolver()
status = solver.Solve(model)

if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
    schedule = []
    for f in flights:
        for s in slots:
            if solver.Value(x[f, s]):
                schedule.append({
                    'flight_number': flight_data.loc[f, flight_id_col],
                    'origin': flight_data.loc[f, origin_col],
                    'destination': flight_data.loc[f, destination_col],
                    'original_slot': flight_data.loc[f, 'departure_slot'],
                    'assigned_slot': s,
                    'estimated_delay': flight_data.loc[f, delay_col]
                })
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('optimized_schedule_peak.csv', index=False)
    print("Optimized schedule with peak-hour congestion saved as 'optimized_schedule_peak.csv'.")
else:
    print("No feasible schedule found!")
