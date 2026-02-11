import os
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from torch.utils.data import DataLoader

from model import create_tft_model


def train():

    data_path = "data/processed/train.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Processed data not found at {data_path}")

    data = pd.read_csv(data_path)

    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values(["ticker", "date"]).reset_index(drop=True)
    data["time_idx"] = data.groupby("ticker").cumcount()

    max_prediction_length = 5
    max_encoder_length = 30
    training_cutoff = data["time_idx"].max() - max_prediction_length

    print("Defining TimeSeriesDataSet...")

    training_data = TimeSeriesDataSet(
        data[lambda x: x.time_idx <= training_cutoff],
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

    val_path = "data/processed/val.csv"
    if os.path.exists(val_path):
        print(f"Loading validation data from {val_path}")
        val_df = pd.read_csv(val_path)
        val_df["date"] = pd.to_datetime(val_df["date"])

        train_df = data
        val_df = val_df.sort_values(["ticker", "date"])

        validation = TimeSeriesDataSet.from_dataset(
            training_data, data, predict=True, stop_randomization=True
        )
    else:
        print("Validation data not found, using last part of training data.")
        validation = TimeSeriesDataSet.from_dataset(
            training_data,
            data,
            min_prediction_idx=training_cutoff + 1,
            stop_randomization=True,
        )

    batch_size = 64
    train_dataloader = training_data.to_dataloader(
        train=True, batch_size=batch_size, num_workers=0
    )
    val_dataloader = validation.to_dataloader(
        train=False, batch_size=batch_size * 10, num_workers=0
    )

    print("Initializing Model...")
    tft = create_tft_model(training_data)

    early_stop_callback = EarlyStopping(
        monitor="val_loss", min_delta=1e-4, patience=5, verbose=False, mode="min"
    )
    lr_logger = LearningRateMonitor()

    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="auto",
        gradient_clip_val=0.1,
        callbacks=[lr_logger, early_stop_callback],
        enable_model_summary=True,
    )

    print("Starting training...")
    trainer.fit(
        tft,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )

    print("Training complete.")


if __name__ == "__main__":
    train()
