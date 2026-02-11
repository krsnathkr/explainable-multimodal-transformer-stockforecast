import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

DATA_DIR = Path("data")
STOCKS_DIR = DATA_DIR / "stocks" / "data"
SENTIMENT_DIR = DATA_DIR / "stocks" / "sentiment"
ETFS_DIR = DATA_DIR / "etfs" / "vantage_data"
PROCESSED_DIR = DATA_DIR / "processed"


TARGET_TICKERS = ["BRKB", "GS", "JPM", "MSFT", "MU"]

TICKER_MAP = {
    "BRK.B": "BRKB",
    "BRKB": "BRKB",
    "GS": "GS",
    "JPM": "JPM",
    "MSFT": "MSFT",
    "MU": "MU",
}


START_DATE = "2020-10-01"
END_DATE = "2025-10-01"


RSI_WINDOW = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
SENTIMENT_WINDOW = 7


def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_macd(data, fast=12, slow=26, signal=9):
    exp1 = data.ewm(span=fast, adjust=False).mean()
    exp2 = data.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line


def load_stock_data(ticker):

    possible_names = [
        f"{ticker}_daily_prices.csv",
        f"{ticker.replace('BRKB', 'BRK.B')}_daily_prices.csv",
    ]
    file_path = None
    for name in possible_names:
        if (STOCKS_DIR / name).exists():
            file_path = STOCKS_DIR / name
            break

    if not file_path:
        print(f"⚠️ Stock data not found for {ticker}")
        return None

    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)]
    return df


def load_sentiment_data(ticker):

    possible_names = [
        f"{ticker}_sentiment_2020_2025.csv",
        f"{ticker.replace('BRK.B', 'BRKB')}_sentiment_2020_2025.csv",
    ]
    file_path = None
    for name in possible_names:
        if (SENTIMENT_DIR / name).exists():
            file_path = SENTIMENT_DIR / name
            break

    if not file_path:
        print(f"⚠️ Sentiment data not found for {ticker}")
        return None

    df = pd.read_csv(file_path)

    date_col = "time_published" if "time_published" in df.columns else "date"
    if date_col not in df.columns:

        if "event_date" in df.columns:
            date_col = "event_date"
        else:
            print(f"⚠️ Date column missing in sentiment for {ticker}")
            return None

    df["date"] = pd.to_datetime(df[date_col])

    if "avg_sentiment" in df.columns:

        daily_sentiment = (
            df.groupby(df["date"].dt.date)
            .agg({"avg_sentiment": "mean", "article_volume": "sum"})
            .reset_index()
        )
        daily_sentiment.rename(
            columns={
                "avg_sentiment": "sentiment_score",
                "article_volume": "news_volume",
            },
            inplace=True,
        )
    elif "ticker_sentiment_score" in df.columns:

        daily_sentiment = (
            df.groupby(df["date"].dt.date)
            .agg({"ticker_sentiment_score": "mean", "title": "count"})
            .reset_index()
        )
        daily_sentiment.rename(
            columns={
                "ticker_sentiment_score": "sentiment_score",
                "title": "news_volume",
            },
            inplace=True,
        )
    else:
        print(f"⚠️ Sentiment columns missing for {ticker}")
        return None

    daily_sentiment["date"] = pd.to_datetime(daily_sentiment["date"])
    return daily_sentiment


def process_ticker(ticker):
    print(f"Processing {ticker}...")

    df_price = load_stock_data(ticker)
    if df_price is None:
        return None

    df_sent = load_sentiment_data(ticker)

    df = pd.merge(df_price, df_sent, on="date", how="left")

    df["sentiment_score"] = df["sentiment_score"].ffill().fillna(0)
    df["news_volume"] = df["news_volume"].fillna(0)

    df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    df["price_range"] = (df["high"] - df["low"]) / df["close"]

    df["price_change"] = (df["close"] - df["open"]) / df["open"]

    df["RSI"] = calculate_rsi(df["close"], RSI_WINDOW)
    df["MACD"], df["MACD_signal"] = calculate_macd(df["close"])

    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    df["sentiment_ma_7"] = df["sentiment_score"].rolling(window=7).mean().fillna(0)

    df["target_return"] = df["close"].shift(-1) / df["close"] - 1
    df["target_direction"] = (df["target_return"] > 0).astype(int)

    df["ticker"] = ticker

    df = df.dropna()

    return df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_data = []

    for ticker in TARGET_TICKERS:
        df = process_ticker(ticker)
        if df is not None:
            all_data.append(df)

    if not all_data:
        print("❌ No data processed.")
        return

    full_df = pd.concat(all_data, ignore_index=True)

    scaler = MinMaxScaler()

    cols_to_scale = [
        "log_return",
        "price_range",
        "price_change",
        "volume",
        "sentiment_score",
        "news_volume",
        "RSI",
        "MACD_hist",
        "sentiment_ma_7",
    ]

    train_mask = full_df["date"] < "2024-01-01"

    if train_mask.sum() > 0:
        scaler.fit(full_df.loc[train_mask, cols_to_scale])
        full_df[cols_to_scale] = scaler.transform(full_df[cols_to_scale])
    else:
        print(
            "⚠️ Warning: No training data found for scaling. Scaling on full dataset."
        )
        full_df[cols_to_scale] = scaler.fit_transform(full_df[cols_to_scale])

    train_df = full_df[full_df["date"] < "2024-01-01"]
    val_df = full_df[
        (full_df["date"] >= "2024-01-01") & (full_df["date"] < "2025-01-01")
    ]
    test_df = full_df[full_df["date"] >= "2025-01-01"]

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"\n✅ Processing Complete!")
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Saved to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
