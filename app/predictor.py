"""Lightweight Linear Regression and Moving Average stock prediction engine."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.schemas import (
    BacktestComparison,
    ForecastPoint,
    HistoricalPoint,
    ModelMetrics,
    PredictionResponse,
    PredictionSummary,
)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ModelMetrics:
    """Calculate MAE, RMSE, MAPE, and R² for a backtest prediction series."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    safe_true = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_true)) * 100.0)
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0
    return ModelMetrics(
        mae=round(mae, 2),
        rmse=round(rmse, 2),
        mape=round(mape, 2),
        r2=round(r2, 4),
    )


def _rolling_sma_backtest(closes: np.ndarray, split_idx: int, window: int) -> np.ndarray:
    """Compute one-step-ahead Moving Average predictions across the test slice."""
    preds = []
    for idx in range(split_idx, len(closes)):
        start = max(0, idx - window)
        preds.append(float(np.mean(closes[start:idx])))
    return np.array(preds, dtype=float)


def _recursive_sma_forecast(closes: np.ndarray, horizon: int, window: int) -> np.ndarray:
    """Forecast future prices step-by-step using a recursive Simple Moving Average."""
    history = list(map(float, closes))
    effective_window = min(window, len(history))
    forecasts = []
    for _ in range(horizon):
        next_val = float(np.mean(history[-effective_window:]))
        forecasts.append(next_val)
        history.append(next_val)
    return np.array(forecasts, dtype=float)


def _determine_trend_signal(
    closes: np.ndarray,
    sma_short_series: pd.Series,
    sma_long_series: pd.Series,
    lr_slope: float,
) -> Literal["Bullish", "Bearish", "Neutral"]:
    """Combine moving average position and linear regression slope into a readable signal."""
    latest_close = float(closes[-1])
    sma_short = sma_short_series.iloc[-1]
    sma_long = sma_long_series.iloc[-1]

    score = 0
    if pd.notna(sma_short) and pd.notna(sma_long):
        if sma_short > sma_long:
            score += 1
        elif sma_short < sma_long:
            score -= 1
    elif pd.notna(sma_short):
        if latest_close > float(sma_short):
            score += 1
        elif latest_close < float(sma_short):
            score -= 1

    # Slope relative to price (> 0.05% per trading day considered meaningful trend)
    rel_slope = lr_slope / max(latest_close, 1e-9)
    if rel_slope > 0.0005:
        score += 1
    elif rel_slope < -0.0005:
        score -= 1

    if score >= 1:
        return "Bullish"
    if score <= -1:
        return "Bearish"
    return "Neutral"


def build_prediction(
    df: pd.DataFrame,
    symbol: str,
    name: str,
    exchange: str,
    period: str,
    horizon: int,
    data_source: Literal["yfinance", "sample_fallback", "sample"],
    warning: str | None = None,
    sma_short_window: int = 20,
    sma_long_window: int = 50,
    ma_forecast_window: int = 10,
) -> PredictionResponse:
    """Run Moving Average & Linear Regression backtesting and multi-day forecasting."""
    if len(df) < 30:
        raise ValueError(f"At least 30 trading days are required for prediction; got {len(df)}.")
    if horizon < 1 or horizon > 60:
        raise ValueError("Forecast horizon must be between 1 and 60 trading days.")

    work = df.copy().reset_index(drop=True)
    closes = work["Close"].to_numpy(dtype=float)
    n_total = len(closes)

    # Chronological 80/20 split for honest out-of-sample evaluation
    test_size = max(5, int(round(n_total * 0.2)))
    split_idx = n_total - test_size
    if split_idx < 20:
        split_idx = 20
        test_size = n_total - split_idx

    train_x = np.arange(split_idx, dtype=float).reshape(-1, 1)
    train_y = closes[:split_idx]
    test_x = np.arange(split_idx, n_total, dtype=float).reshape(-1, 1)
    test_y = closes[split_idx:]

    bt_lr_model = LinearRegression()
    bt_lr_model.fit(train_x, train_y)
    bt_lr_preds = bt_lr_model.predict(test_x)
    bt_ma_preds = _rolling_sma_backtest(closes, split_idx=split_idx, window=ma_forecast_window)

    metrics = BacktestComparison(
        linear_regression=_compute_metrics(test_y, bt_lr_preds),
        moving_average=_compute_metrics(test_y, bt_ma_preds),
        test_size=test_size,
    )

    # Fit Linear Regression on the recent trend window for future forecasting
    lr_window = min(n_total, 90)
    recent_y = closes[-lr_window:]
    recent_x = np.arange(lr_window, dtype=float).reshape(-1, 1)
    future_lr_model = LinearRegression()
    future_lr_model.fit(recent_x, recent_y)

    future_x = np.arange(lr_window, lr_window + horizon, dtype=float).reshape(-1, 1)
    lr_forecast = np.maximum(1.0, future_lr_model.predict(future_x))
    ma_forecast = np.maximum(1.0, _recursive_sma_forecast(closes, horizon=horizon, window=ma_forecast_window))

    last_date = datetime.strptime(str(work["Date"].iloc[-1]), "%Y-%m-%d")
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=horizon)

    sma_short_series = work["Close"].rolling(window=sma_short_window, min_periods=sma_short_window).mean()
    sma_long_series = work["Close"].rolling(window=sma_long_window, min_periods=sma_long_window).mean()

    historical_points: list[HistoricalPoint] = []
    for idx, row in work.iterrows():
        sma_s = sma_short_series.iloc[idx]
        sma_l = sma_long_series.iloc[idx]
        historical_points.append(
            HistoricalPoint(
                date=str(row["Date"]),
                open=round(float(row["Open"]), 2),
                high=round(float(row["High"]), 2),
                low=round(float(row["Low"]), 2),
                close=round(float(row["Close"]), 2),
                volume=int(row["Volume"]),
                sma_short=round(float(sma_s), 2) if pd.notna(sma_s) else None,
                sma_long=round(float(sma_l), 2) if pd.notna(sma_l) else None,
            )
        )

    forecast_points = [
        ForecastPoint(
            date=d.strftime("%Y-%m-%d"),
            linear_regression=round(float(lr_val), 2),
            moving_average=round(float(ma_val), 2),
        )
        for d, lr_val, ma_val in zip(future_dates, lr_forecast, ma_forecast)
    ]

    latest_close = float(closes[-1])
    predicted_end_lr = float(forecast_points[-1].linear_regression)
    predicted_end_ma = float(forecast_points[-1].moving_average)
    lr_slope = float(future_lr_model.coef_[0])

    summary = PredictionSummary(
        latest_close=round(latest_close, 2),
        latest_date=str(work["Date"].iloc[-1]),
        predicted_end_lr=round(predicted_end_lr, 2),
        predicted_end_ma=round(predicted_end_ma, 2),
        lr_change_pct=round(((predicted_end_lr - latest_close) / latest_close) * 100.0, 2),
        ma_change_pct=round(((predicted_end_ma - latest_close) / latest_close) * 100.0, 2),
        lr_slope_per_day=round(lr_slope, 2),
        trend_signal=_determine_trend_signal(closes, sma_short_series, sma_long_series, lr_slope),
        sma_short_window=sma_short_window,
        sma_long_window=sma_long_window,
        ma_forecast_window=ma_forecast_window,
    )

    return PredictionResponse(
        symbol=symbol,
        name=name,
        exchange=exchange,
        currency="INR",
        period=period,
        horizon=horizon,
        data_source=data_source,
        warning=warning,
        historical=historical_points,
        forecast=forecast_points,
        metrics=metrics,
        summary=summary,
    )
