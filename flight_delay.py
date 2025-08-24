import pandas as pd

# Load your optimized schedule
schedule = pd.read_csv('optimized_schedule_peak.csv')

# Categorize delays
def categorize_delay(delay):
    if delay == 0:
        return 'On-time'
    elif delay <= 15:
        return 'Minor'
    elif delay <= 45:
        return 'Technical/Operational'
    elif delay <= 90:
        return 'ATC Congestion'
    else:
        return 'Weather/Other'

schedule['delay_category'] = schedule['estimated_delay'].apply(categorize_delay)

# Identify peak-hour flights
peak_slots = list(range(28,41)) + list(range(68,81))
schedule['peak_hour'] = schedule['assigned_slot'].apply(lambda x: 'Yes' if x in peak_slots else 'No')

# Convert slot to readable time
slot_interval = 15
schedule['slot_time'] = schedule['assigned_slot'].apply(lambda x: f"{(x*slot_interval)//60:02d}:{(x*slot_interval)%60:02d}")

# Save insights
schedule[['flight_number','origin','destination','assigned_slot','slot_time',
          'estimated_delay','delay_category','peak_hour']].to_csv('flight_delay_insights.csv', index=False)
print("flight_delay_insights.csv generated successfully!")
