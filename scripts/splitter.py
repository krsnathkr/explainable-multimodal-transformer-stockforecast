import pandas as pd
import os

folder_path = "/Users/krishna/Developer/projects/explainable-multimodal-transformer-stockforecast/data/geldt_data"
all_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]


df_list = []
for filename in all_files:
    df = pd.read_csv(os.path.join(folder_path, filename))
    df_list.append(df)

master_df = pd.concat(df_list, ignore_index=True)


master_df["event_date"] = pd.to_datetime(master_df["event_date"])
master_df.sort_values(by="event_date", inplace=True)


tickers = ["BRKB", "GS", "JPM", "MU", "MSFT"]

for ticker in tickers:

    company_df = master_df[master_df["ticker"] == ticker]

    output_filename = f"{ticker}_sentiment_2020_2025.csv"
    company_df.to_csv(output_filename, index=False)
    print(f"✅ Saved {output_filename} with {len(company_df)} rows.")
