# Multi-Modal Transformer for Stock Forecasting with Explainability

## 1\. Description of the Approach

We aim to predict stock price movements for five major companies (**BRKB, GS, JPM, MU, MSFT**) by combining two distinct data modalities over a 5-year period (2020–2025):

1.  **Financial Time-Series Data:** Traditional market data (OHLCV: Open, High, Low, Close, Volume) from Yahoo Finance.
2.  **Global Media Sentiment Data:** Large-scale news signals extracted from the **GDELT Project (Global Database of Events, Language, and Tone)**.

Instead of computationally expensive local NLP processing (like FinBERT), we utilize GDELT’s pre-computed **Global Knowledge Graph (GKG)** to extract "Average Tone" and "Article Volume." We fuse these sentiment signals with market data inside a **Temporal Fusion Transformer (TFT)**.

An **Explainability Module** (SHAP, Attention Maps) is integrated to decode *why* the model makes specific predictions, bridging the gap between black-box AI and financial decision-making.

## 2\. Why This is Beneficial

  * **✅ Scalability & Speed:** By utilizing GDELT (BigQuery), we eliminate the need to scrape and process millions of articles manually. This allows us to analyze a massive 5-year dataset instantly without requiring a cluster of GPUs for NLP.
  * **✅ Global Context:** GDELT monitors news globally in over 100 languages. This captures a "worldview" of the stock's sentiment that is broader than just English-language tweets or headlines.
  * **✅ Trust & Transparency:** The model provides interpretable outputs. We can explicitly quantify how much "News Volume" (Market Attention) vs. "News Tone" (Market Sentiment) impacts the price, alongside technical indicators.
  * **✅ Noise Reduction:** By filtering GDELT for `ECON_STOCKMARKET` themes, we isolate high-signal financial news from general celebrity/company noise.

## 3\. Workflow of the System

### A. Data Collection

  * **Market Data:** Daily OHLCV data for 5 tickers (BRKB, GS, JPM, MU, MSFT) via `yfinance`.
  * **Sentiment Data:** SQL queries via **Google BigQuery** on the `gdelt-bq.gdeltv2.gkg_partitioned` table.
      * *Filters:* Date (2020-2025), Entity (Ticker Mapping), Theme (`ECON_STOCKMARKET`).
      * *Extracted Features:* `AvgTone` (Sentiment), `ArticleCount` (Volume/Attention).

### B. Preprocessing

  * **Alignment:** Merging the GDELT CSVs with Yahoo Finance CSVs on the `Date` index. Handling weekends/holidays (filling missing sentiment with neutral values or previous day's data).
  * **Feature Engineering:**
      * *Technical Indicators:* RSI, MACD, Moving Averages.
      * *Sentiment Engineering:* Calculating "Sentiment Momentum" (e.g., 7-day moving average of GDELT Tone).
  * **Normalization:** Scaling all inputs (Price and Sentiment scores) to a 0-1 range for the Transformer.

### C. Modeling (The Hybrid Transformer)

  * **Input Layer:** Accepts a multi-variate vector: `[Price, Volume, RSI, GDELT_Tone, GDELT_Volume]`.
  * **TFT (Temporal Fusion Transformer):**
      * Uses **Attention Mechanisms** to learn which time steps (past days) are significant.
      * Uses **Variable Selection Networks** to weigh the importance of Price vs. Sentiment for *each specific prediction*.
  * **Output:** Forecasts next-day Price Direction (Up/Down) or Return.

### D. Explainability

  * **SHAP (Shapley Additive Explanations):** Quantifies the contribution of "GDELT Tone" vs "RSI" for a specific prediction.
  * **Attention Weights:** Visualizes the "Lookback Window"—identifying if the model is reacting to news from yesterday or a trend from last week.

## 4\. Architecture Diagram

```text
                ┌─────────────────────────────┐
                │  1. Yahoo Finance Data      │
                │  (OHLCV + Indicators)       │
                └──────────────┬──────────────┘
                               │
                               ▼
                ┌─────────────────────────────┐
                │  2. GDELT BigQuery Data     │
                │  (Avg Tone + News Volume)   │
                └──────────────┬──────────────┘
                               │
                               ▼
                     ┌───────────────────┐
                     │  Data Alignment   │
                     │  & Normalization  │
                     └─────────┬─────────┘
                               │
                               ▼
              ┌─────────────────────────────────┐
              │   Temporal Fusion Transformer   │
              │             (TFT)               │
              │                                 │
              │  ┌───────────────────────────┐  │
              │  │ Variable Selection Network│  │ <--- Decides: "Is News or Price 
              │  └─────────────┬─────────────┘  │      more important today?"
              │                │                │
              │  ┌─────────────▼─────────────┐  │
              │  │   Temporal Attention      │  │ <--- Decides: "Which past day 
              │  └─────────────┬─────────────┘  │      matters most?"
              │                │                │
              └────────────────┬────────────────┘
                               │
                               ▼
                      ┌─────────────────┐
                      │   Prediction    │
                      │ (Price/Return)  │
                      └────────┬────────┘
                               │
                               ▼
                    ┌───────────────────────┐
                    │ Explainability Module │
                    │ (SHAP + Attention)    │
                    └───────────────────────┘
```

## 5\. Example of Explainability (Updated)

**Scenario:** The model predicts **Micron (MU)** will drop significantly tomorrow.

**The Explainability Module provides the "Why":**

1.  **SHAP Analysis:**
      * "**GDELT Tone (-0.8)** contributed **60%** to the negative forecast (News sentiment turned very negative)."
      * "**Article Volume (+300%)** contributed **20%** (Spike in media attention confirms high impact)."
      * "**RSI (70)** contributed **10%** (Stock was already overbought)."
2.  **Temporal Attention:**
      * "The model focused heavily (Attention Weight 0.8) on **yesterday's data**, ignoring trends from last week."

**Conclusion:** The model didn't just see the price was high; it saw a massive spike in negative news coverage yesterday and predicted a crash.

## 6\. Potential Extensions

  * **Macro-Integration:** Query GDELT for general "Inflation" or "Recession" anxiety scores and feed them as global context variables.
  * **Competitor Analysis:** When predicting MSFT, feed in the GDELT sentiment for AAPL (Apple) or GOOGL (Google) to see if sector-wide sentiment impacts the stock.
  * **Real-Time Dashboard:** Connect the BigQuery pipeline to a Streamlit dashboard for live daily forecasting.

You have moved from **"Reading the news"** (which is slow and hard) to **"Checking the global mood score"** (which is fast and data-rich).

  * **The Brain:** Temporal Fusion Transformer (TFT).
  * **The Eyes:** GDELT Project (Watching 5 years of global media).
  * **The Mouth:** SHAP/Attention (Explaining the prediction).