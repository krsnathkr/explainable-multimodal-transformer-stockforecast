import os
import torch
import pandas as pd
import numpy as np
import lightning.pytorch as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate():

    train_path = "data/processed/train.csv"
    test_path = "data/processed/test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    test_df["date"] = pd.to_datetime(test_df["date"])
    train_df["date"] = pd.to_datetime(train_df["date"])

    full_df = (
        pd.concat([train_df, test_df])
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    full_df["time_idx"] = full_df.groupby("ticker").cumcount()

    max_prediction_length = 5
    max_encoder_length = 30

    print("Creating Test DataSet...")

    training_cutoff = train_df.shape[0]

    training_data = TimeSeriesDataSet(
        train_df.assign(time_idx=lambda x: x.groupby("ticker").cumcount()),
        time_idx="time_idx",
        target="target_return",
        group_ids=["ticker"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["ticker"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=[
            "open",
            "high",
            "low",
            "close",
            "volume",
            "daily_return",
            "price_range",
            "price_change",
            "sentiment_score",
            "news_volume",
            "RSI",
            "MACD",
            "MACD_signal",
            "MACD_hist",
            "sentiment_ma_7",
        ],
        target_normalizer=GroupNormalizer(groups=["ticker"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    test_data = TimeSeriesDataSet.from_dataset(
        training_data, full_df, predict=True, stop_randomization=True
    )

    test_dataloader = test_data.to_dataloader(train=False, batch_size=64, num_workers=0)

    checkpoint_path = "lightning_logs/version_1/checkpoints/epoch=7-step=400.ckpt"
    if not os.path.exists(checkpoint_path):
        print("Checkpoint not found, looking for others...")

        return

    print(f"Loading model from {checkpoint_path}")
    tft = TemporalFusionTransformer.load_from_checkpoint(
        checkpoint_path, weights_only=False
    )

    print("Predicting...")

    predictions = tft.predict(test_dataloader, mode="prediction")

    actuals = torch.cat([y[0] for x, y in iter(test_dataloader)])

    predictions_np = predictions.cpu().numpy().flatten()
    actuals_np = actuals.cpu().numpy().flatten()

    mae = mean_absolute_error(actuals_np, predictions_np)
    rmse = np.sqrt(mean_squared_error(actuals_np, predictions_np))

    print("=" * 50)
    print(f"EVALUATION RESULTS (Test Set)")
    print("=" * 50)
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print("=" * 50)

    results_df = pd.DataFrame({"actual": actuals_np, "predicted": predictions_np})
    results_df.to_csv("data/processed/evaluation_results.csv", index=False)
    print("Detailed results saved to data/processed/evaluation_results.csv")


if __name__ == "__main__":
    evaluate()
