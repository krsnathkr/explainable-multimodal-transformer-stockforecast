import pandas as pd
import os

# 1. Setup: Put all your BigQuery CSVs in one folder
folder_path = '/Users/krishna/Developer/projects/explainable-multimodal-transformer-stockforecast/data/geldt_data' 
all_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]

# 2. Combine all years into one DataFrame
df_list = []
for filename in all_files:
    df = pd.read_csv(os.path.join(folder_path, filename))
    df_list.append(df)

master_df = pd.concat(df_list, ignore_index=True)

# 3. Ensure dates are sorted
master_df['event_date'] = pd.to_datetime(master_df['event_date'])
master_df.sort_values(by='event_date', inplace=True)

# 4. The Magic: Split by Ticker and Save
tickers = ['BRKB', 'GS', 'JPM', 'MU', 'MSFT']

for ticker in tickers:
    # Filter data for this specific company
    company_df = master_df[master_df['ticker'] == ticker]
    
    # Save to a clean CSV
    output_filename = f"{ticker}_sentiment_2020_2025.csv"
    company_df.to_csv(output_filename, index=False)
    print(f"✅ Saved {output_filename} with {len(company_df)} rows.")