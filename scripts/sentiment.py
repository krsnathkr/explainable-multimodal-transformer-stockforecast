"""
Alpha Vantage Stock & ETF Data Downloader
Downloads daily price data for stocks and ETFs
Date Range: October 1, 2020 - October 1, 2025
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

# Date range configuration
START_DATE = datetime(2020, 10, 1)
END_DATE = datetime(2025, 10, 1)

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
OUTPUT_DIR = Path("data")

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_directory_structure():
    """Create organized folder structure for data"""
    # Simple structure: stocks and etfs folders only
    (OUTPUT_DIR / "stocks" / "data").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "etfs" / "data").mkdir(parents=True, exist_ok=True)
    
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
# STOCK DAILY PRICE DOWNLOAD
# ============================================================================

def download_stock_daily_prices(ticker, sector):
    """Download daily price data for a stock"""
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
    
    # Filter to exact date range: Oct 1, 2020 to Oct 1, 2025
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)]
    
    # Sort by date
    df = df.sort_values("date", ascending=True)
    
    # Calculate additional metrics
    df["daily_return"] = df["close"].pct_change()
    df["price_range"] = df["high"] - df["low"]
    df["price_change"] = df["close"] - df["open"]
    
    # Save to CSV
    output_path = OUTPUT_DIR / "stocks" / "data" / f"{ticker}_daily_prices.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
    df.to_csv(output_path, index=False)
    
    print(f"  ✓ Saved {len(df)} days of price data to {output_path}")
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
    
    # Filter to exact date range: Oct 1, 2020 to Oct 1, 2025
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)]
    
    # Sort by date
    df = df.sort_values("date", ascending=True)
    
    # Calculate additional metrics
    df["daily_return"] = df["close"].pct_change()
    df["price_range"] = df["high"] - df["low"]
    df["price_change"] = df["close"] - df["open"]
    
    # Save to CSV
    output_path = OUTPUT_DIR / "etfs" / "data" / f"{ticker}_daily_prices.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
    df.to_csv(output_path, index=False)
    
    print(f"  ✓ Saved {len(df)} days of price data to {output_path}")
    return True

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("=" * 70)
    print("Alpha Vantage Data Downloader")
    print(f"Date Range: {START_DATE.strftime('%Y-%m-%d')} to {END_DATE.strftime('%Y-%m-%d')}")
    print("=" * 70)
    
    # Validate API key
    if API_KEY == "YOUR_API_KEY_HERE":
        print("\n❌ ERROR: Please replace 'YOUR_API_KEY_HERE' with your actual API key")
        return
    
    # Create directory structure
    create_directory_structure()
    
    # Download stock daily prices
    print("\n" + "=" * 70)
    print("DOWNLOADING STOCK DAILY PRICE DATA")
    print("=" * 70)
    
    stock_success = 0
    stock_total = sum(len(tickers) for tickers in STOCKS.values())
    
    for sector, tickers in STOCKS.items():
        print(f"\n{'=' * 70}")
        print(f"Sector: {sector}")
        print(f"{'=' * 70}")
        
        for ticker in tickers:
            if download_stock_daily_prices(ticker, sector):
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
    print(f"\n✓ Stocks (daily prices): {stock_success}/{stock_total} successful")
    print(f"✓ ETFs (daily prices): {etf_success}/{etf_total} successful")
    print(f"\n📁 Data saved to: {OUTPUT_DIR.absolute()}")
    print("\nFolder structure:")
    print("  data/")
    print("  ├── stocks/")
    print("  │   └── data/")
    print("  │       └── [TICKER]_daily_prices.csv")
    print("  └── etfs/")
    print("      └── data/")
    print("          └── [TICKER]_daily_prices.csv")

if __name__ == "__main__":
    main()