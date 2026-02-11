# Explainable Multimodal Transformer for Stock Forecasting

This project aims to forecast stock prices using a multimodal Transformer model. It leverages both quantitative financial data (historical stock prices) and qualitative data (news sentiment) to make predictions. The "explainable" aspect of the project focuses on interpreting the model's decisions, providing insights into what factors are driving the forecasts.

## Data

The project uses financial data sourced from [Alpha Vantage](https://www.alphavantage.co/). The data is categorized into two main types:

*   **Stock Data**: Includes historical news and sentiment scores for a curated list of stocks across various sectors.
*   **ETF Data**: Includes historical daily price data for a selection of Exchange Traded Funds (ETFs), also categorized by sector.

The data is downloaded and organized using the scripts provided in the `scripts/` directory.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/explainable-multimodal-transformer-stockforecast.git
    cd explainable-multimodal-transformer-stockforecast
    ```

2.  **Create a virtual environment:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install dependencies:**

    Create a `requirements.txt` file with the following content:
    ```
    pandas
    requests
    ```

    Then, install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure API Key:**

    The data download scripts require an API key from Alpha Vantage. It is recommended to store your API key as an environment variable rather than hardcoding it in the scripts.

    In `scripts/sentiment.py` and `scripts/old_sentiment_downloader.py`, modify the API key line to read from an environment variable:

    ```python
    import os
    API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
    ```

    Then, you can set the environment variable in your shell:
    ```bash
    export ALPHA_VANTAGE_API_KEY="YOUR_API_KEY_HERE"
    ```

## Usage

The `scripts/` directory contains Python scripts for downloading the data.

*   `scripts/sentiment.py`: This script downloads daily averaged sentiment scores for stocks and daily price data for ETFs for a specific date range (October 2020 - October 2025). This is the recommended script for getting the data needed for the model.

    To run this script:
    ```bash
    python scripts/sentiment.py
    ```

*   `scripts/old_sentiment_downloader.py`: This script downloads more detailed news and sentiment data, including individual articles. It provides a richer dataset but may be more than is needed for initial model training.

    To run this script:
    ```bash
    python scripts/old_sentiment_downloader.py
    ```

## Project Structure

```
.
├── alpha_vantage_data/ # Downloaded data from Alpha Vantage
│   ├── etfs/
│   └── stocks/
├── scripts/
│   ├── old_sentiment downloader.py # Downloads detailed news and sentiment
│   └── sentiment.py              # Downloads daily averaged sentiment and prices
├── .gitignore
└── README.md
```

## Contributing

Contributions are welcome! Please feel free to submit a pull request.

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.