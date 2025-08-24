import pandas as pd
import spacy

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Load all relevant data
flights = pd.read_csv('flight_delay_insights.csv')
best_slots = pd.read_csv('best_takeoff_landing_slots.csv')
busiest_slots = pd.read_csv('busiest_slots.csv')
schedule = pd.read_csv('optimized_schedule_peak.csv')

# ----------------------------
# NLP Query Function
# ----------------------------
def nlp_query(query):
    doc = nlp(query.lower())
    
    # Extract airport or flight number if mentioned
    airport = None
    flight_number = None
    for token in doc:
        if token.ent_type_ == 'GPE':  # airport/city
            airport = token.text.title()
        if token.like_num:  # maybe flight number
            flight_number = token.text.upper()
    
    # Determine intent
    if "best time" in query or "take off" in query:
        if airport:
            best = best_slots[best_slots['origin'].str.upper()==airport.upper()]
            if not best.empty:
                slot = best.iloc[0]['slot_time']
                avg_delay = best.iloc[0]['avg_delay']
                return f"Best takeoff slot at {airport} is {slot} with average delay {avg_delay:.2f} min."
            else:
                return f"No best slot info found for {airport}."
    
    elif "busiest slot" in query or "avoid" in query:
        if airport:
            busy = busiest_slots[busiest_slots['origin'].str.upper()==airport.upper()]
            if not busy.empty:
                slot = busy.iloc[0]['slot_time']
                num_flights = busy.iloc[0]['num_flights']
                return f"Busiest slot at {airport} is {slot} with {num_flights} flights."
            else:
                return f"No busiest slot info found for {airport}."
    
    elif "flight" in query and flight_number:
        f = flights[flights['flight_number'].str.upper()==flight_number.upper()]
        if not f.empty:
            row = f.iloc[0]
            return f"Flight {flight_number}: {row['origin']} → {row['destination']}, slot {row['slot_time']}, delay {row['estimated_delay']} min, category {row['delay_category']}, peak hour: {row['peak_hour']}."
        else:
            return f"No info found for flight {flight_number}."
    
    elif "biggest delays" in query or "peak hour" in query:
        top_flights = flights.sort_values('estimated_delay', ascending=False).head(5)
        return top_flights[['flight_number','origin','destination','slot_time','estimated_delay','peak_hour']].to_string(index=False)
    
    else:
        return "Query not recognized. Try asking about best time, busiest slot, flight info, or biggest delays."

# ----------------------------
# Example Queries
# ----------------------------
print(nlp_query("What is the best time to take off from Mumbai?"))
print(nlp_query("Which is the busiest slot at Delhi to avoid?"))
print(nlp_query("Flight AI101 details"))
print(nlp_query("List flights with biggest delays in peak hours"))
