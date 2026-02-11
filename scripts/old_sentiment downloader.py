"""
Alpha Vantage Stock & ETF Data Downloader
Downloads news/sentiment for stocks and price data for ETFs
Organizes data in sector-based folders with clean file naming
"""

import requests
import pandas as pd
import json
import time
from pathlib import Path
from datetime import datetime, timedelta
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

API_KEY = "J2TJM8I9MTMS6MVM"  # Replace with your Alpha Vantage API key
BASE_URL = "https://www.alphavantage.co/query"

# Stocks grouped by sector
STOCKS = {
    "Technology": ["MSFT", "AAPL", "ACN", "IBM", "ORCL", "CSCO", "ADBE", "CRM", "TXN", "ADP"],
    "Healthcare": ["JNJ", "UNH", "PFE", "MRK", "ABT", "LLY", "ABBV", "MDT", "TMO", "CVS"],
    "Consumer_Staples": ["PG", "KO", "PEP", "WMT", "COST", "CL", "MDLZ", "KMB", "GIS", "KHC"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "PEG", "XEL", "ED"],
    "Financial": ["JPM", "BRK.B", "BAC", "V", "MA", "WFC", "GS", "AXP", "USB", "CB"]
}

# ETFs grouped by sector
ETFS = {
    "Technology": ["XLK", "VGT", "FTEC", "IGM", "QTEC"],
    "Healthcare": ["XLV", "VHT", "IYH", "FHLC", "IHF"],
    "Consumer_Staples": ["XLP", "VDC", "FSTA", "IYK", "KXI"],
    "Utilities": ["XLU", "VPU", "IDU", "FUTY", "RYU"],
    "Financial": ["XLF", "VFH", "IYF", "FNCL", "KBE"]
}

# Output directory structure
OUTPUT_DIR = Path("alpha_vantage_data")

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_directory_structure():
    """Create organized folder structure for data"""
    for sector in STOCKS.keys():
        # Stocks: news and sentiment folders
        (OUTPUT_DIR / "stocks" / sector / "news_sentiment").mkdir(parents=True, exist_ok=True)
        
        # ETFs: price data folder
        (OUTPUT_DIR / "etfs" / sector / "price_data").mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Directory structure created at: {OUTPUT_DIR.absolute()}")

def rate_limit_wait(seconds=12):
    """Alpha Vantage free tier: 5 calls/minute, 500 calls/day"""
    print(f"  ⏳ Waiting {seconds}s to respect rate limits...")
    time.sleep(seconds)

def safe_api_call(params, retry_count=3):
    """Make API call with error handling and retries"""
    for attempt in range(retry_count):
        try:
            response = requests.get(BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # Check for API errors
            if "Error Message" in data:
                print(f"  ❌ API Error: {data['Error Message']}")
                return None
            if "Note" in data:
                print(f"  ⚠️  Rate limit hit. Waiting 60s...")
                time.sleep(60)
                continue
            
            return data
        
        except requests.exceptions.RequestException as e:
            print(f"  ⚠️  Attempt {attempt + 1} failed: {str(e)}")
            if attempt < retry_count - 1:
                time.sleep(10)
    
    return None

# ============================================================================
# STOCK NEWS & SENTIMENT DOWNLOAD
# ============================================================================

def download_stock_news_sentiment(ticker, sector):
    """Download news and sentiment data for a stock"""
    print(f"\n📰 Downloading news & sentiment for {ticker} ({sector})...")
    
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": ticker,
        "apikey": API_KEY,
        "limit": 1000,  # Maximum allowed
        "sort": "LATEST"
    }
    
    data = safe_api_call(params)
    
    if not data or "feed" not in data:
        print(f"  ❌ Failed to download data for {ticker}")
        return False
    
    # Process and save news feed
    news_items = data["feed"]
    
    if not news_items:
        print(f"  ⚠️  No news items found for {ticker}")
        return False
    
    # Convert to DataFrame
    processed_data = []
    for item in news_items:
        # Extract ticker-specific sentiment
        ticker_sentiment = None
        if "ticker_sentiment" in item:
            for ts in item["ticker_sentiment"]:
                if ts.get("ticker") == ticker:
                    ticker_sentiment = ts
                    break
        
        # Safely convert sentiment scores to float
        try:
            overall_sentiment_score = float(item.get("overall_sentiment_score", 0))
        except (ValueError, TypeError):
            overall_sentiment_score = 0.0
        
        try:
            ticker_sentiment_score = float(ticker_sentiment.get("ticker_sentiment_score", 0)) if ticker_sentiment else 0.0
        except (ValueError, TypeError):
            ticker_sentiment_score = 0.0
        
        try:
            ticker_relevance_score = float(ticker_sentiment.get("relevance_score", 0)) if ticker_sentiment else 0.0
        except (ValueError, TypeError):
            ticker_relevance_score = 0.0
        
        processed_item = {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "time_published": item.get("time_published", ""),
            "authors": ", ".join(item.get("authors", [])),
            "summary": item.get("summary", ""),
            "source": item.get("source", ""),
            "category_within_source": item.get("category_within_source", ""),
            "overall_sentiment_score": overall_sentiment_score,
            "overall_sentiment_label": item.get("overall_sentiment_label", ""),
            "ticker_sentiment_score": ticker_sentiment_score,
            "ticker_sentiment_label": ticker_sentiment.get("ticker_sentiment_label", "") if ticker_sentiment else "",
            "ticker_relevance_score": ticker_relevance_score
        }
        processed_data.append(processed_item)
    
    df = pd.DataFrame(processed_data)
    
    # Convert time_published to datetime
    df["time_published"] = pd.to_datetime(df["time_published"], format="%Y%m%dT%H%M%S", errors="coerce")
    
    # Filter last 5 years
    five_years_ago = datetime.now() - timedelta(days=5*365)
    df = df[df["time_published"] >= five_years_ago]
    
    # Sort by date
    df = df.sort_values("time_published", ascending=False)
    
    # Save to CSV
    output_path = OUTPUT_DIR / "stocks" / sector / "news_sentiment" / f"{ticker}_news_sentiment.csv"
    df.to_csv(output_path, index=False)
    
    print(f"  ✓ Saved {len(df)} news items to {output_path}")
    
    # Also save summary statistics
    summary = {
        "ticker": ticker,
        "sector": sector,
        "total_articles": len(df),
        "date_range": {
            "start": df["time_published"].min().strftime("%Y-%m-%d") if not df.empty else None,
            "end": df["time_published"].max().strftime("%Y-%m-%d") if not df.empty else None
        },
        "sentiment_distribution": df["ticker_sentiment_label"].value_counts().to_dict(),
        "avg_sentiment_score": float(df["ticker_sentiment_score"].mean()),
        "avg_relevance_score": float(df["ticker_relevance_score"].mean())
    }
    
    summary_path = OUTPUT_DIR / "stocks" / sector / "news_sentiment" / f"{ticker}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    return True

# ============================================================================
# ETF DAILY PRICE DOWNLOAD
# ============================================================================

def download_etf_daily_prices(ticker, sector):
    """Download daily price data for an ETF"""
    print(f"\n📊 Downloading daily prices for {ticker} ({sector})...")
    
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": ticker,
        "apikey": API_KEY,
        "outputsize": "full",  # Get full historical data
        "datatype": "json"
    }
    
    data = safe_api_call(params)
    
    if not data or "Time Series (Daily)" not in data:
        print(f"  ❌ Failed to download data for {ticker}")
        return False
    
    # Convert to DataFrame
    time_series = data["Time Series (Daily)"]
    
    df_data = []
    for date, values in time_series.items():
        df_data.append({
            "date": date,
            "open": float(values["1. open"]),
            "high": float(values["2. high"]),
            "low": float(values["3. low"]),
            "close": float(values["4. close"]),
            "volume": int(values["5. volume"])
        })
    
    df = pd.DataFrame(df_data)
    df["date"] = pd.to_datetime(df["date"])
    
    # Filter last 5 years
    five_years_ago = datetime.now() - timedelta(days=5*365)
    df = df[df["date"] >= five_years_ago]
    
    # Sort by date
    df = df.sort_values("date", ascending=True)
    
    # Calculate additional metrics
    df["daily_return"] = df["close"].pct_change()
    df["price_range"] = df["high"] - df["low"]
    df["price_change"] = df["close"] - df["open"]
    
    # Save to CSV
    output_path = OUTPUT_DIR / "etfs" / sector / "price_data" / f"{ticker}_daily_prices.csv"
    df.to_csv(output_path, index=False)
    
    print(f"  ✓ Saved {len(df)} days of price data to {output_path}")
    
    # Save summary statistics
    summary = {
        "ticker": ticker,
        "sector": sector,
        "total_days": len(df),
        "date_range": {
            "start": df["date"].min().strftime("%Y-%m-%d"),
            "end": df["date"].max().strftime("%Y-%m-%d")
        },
        "price_stats": {
            "min_close": float(df["close"].min()),
            "max_close": float(df["close"].max()),
            "avg_close": float(df["close"].mean()),
            "current_close": float(df["close"].iloc[-1])
        },
        "volume_stats": {
            "avg_volume": float(df["volume"].mean()),
            "max_volume": int(df["volume"].max())
        },
        "return_stats": {
            "total_return_pct": float(((df["close"].iloc[-1] / df["close"].iloc[0]) - 1) * 100),
            "avg_daily_return_pct": float(df["daily_return"].mean() * 100),
            "volatility_std": float(df["daily_return"].std() * 100)
        }
    }
    
    summary_path = OUTPUT_DIR / "etfs" / sector / "price_data" / f"{ticker}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    return True

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("=" * 70)
    print("Alpha Vantage Data Downloader")
    print("=" * 70)
    
    # Validate API key
    if API_KEY == "YOUR_API_KEY_HERE":
        print("\n❌ ERROR: Please replace 'YOUR_API_KEY_HERE' with your actual API key")
        return
    
    # Create directory structure
    create_directory_structure()
    
    # Download stock news & sentiment
    print("\n" + "=" * 70)
    print("DOWNLOADING STOCK NEWS & SENTIMENT DATA")
    print("=" * 70)
    
    stock_success = 0
    stock_total = sum(len(tickers) for tickers in STOCKS.values())
    
    for sector, tickers in STOCKS.items():
        print(f"\n{'=' * 70}")
        print(f"Sector: {sector}")
        print(f"{'=' * 70}")
        
        for ticker in tickers:
            if download_stock_news_sentiment(ticker, sector):
                stock_success += 1
            rate_limit_wait(12)  # 5 calls/minute = 12s between calls
    
    # Download ETF daily prices
    print("\n" + "=" * 70)
    print("DOWNLOADING ETF DAILY PRICE DATA")
    print("=" * 70)
    
    etf_success = 0
    etf_total = sum(len(tickers) for tickers in ETFS.values())
    
    for sector, tickers in ETFS.items():
        print(f"\n{'=' * 70}")
        print(f"Sector: {sector}")
        print(f"{'=' * 70}")
        
        for ticker in tickers:
            if download_etf_daily_prices(ticker, sector):
                etf_success += 1
            rate_limit_wait(12)
    
    # Final summary
    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE")
    print("=" * 70)
    print(f"\n✓ Stocks (news/sentiment): {stock_success}/{stock_total} successful")
    print(f"✓ ETFs (daily prices): {etf_success}/{etf_total} successful")
    print(f"\n📁 Data saved to: {OUTPUT_DIR.absolute()}")
    print("\nFolder structure:")
    print("  alpha_vantage_data/")
    print("  ├── stocks/")
    print("  │   └── [sector]/")
    print("  │       └── news_sentiment/")
    print("  │           ├── [TICKER]_news_sentiment.csv")
    print("  │           └── [TICKER]_summary.json")
    print("  └── etfs/")
    print("      └── [sector]/")
    print("          └── price_data/")
    print("              ├── [TICKER]_daily_prices.csv")
    print("              └── [TICKER]_summary.json")

if __name__ == "__main__":
    main()