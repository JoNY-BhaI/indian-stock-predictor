"""Pydantic schemas for the Indian Stock Market Prediction API."""

from typing import Literal
from pydantic import BaseModel, Field


class StockOption(BaseModel):
    symbol: str
    name: str
    exchange: str
    sector: str


class HistoricalPoint(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    sma_short: float | None = None
    sma_long: float | None = None


class ForecastPoint(BaseModel):
    date: str
    linear_regression: float
    moving_average: float


class ModelMetrics(BaseModel):
    mae: float = Field(..., description="Mean Absolute Error (INR)")
    rmse: float = Field(..., description="Root Mean Squared Error (INR)")
    mape: float = Field(..., description="Mean Absolute Percentage Error (%)")
    r2: float = Field(..., description="Coefficient of Determination (R²)")


class BacktestComparison(BaseModel):
    linear_regression: ModelMetrics
    moving_average: ModelMetrics
    test_size: int


class PredictionSummary(BaseModel):
    latest_close: float
    latest_date: str
    predicted_end_lr: float
    predicted_end_ma: float
    lr_change_pct: float
    ma_change_pct: float
    lr_slope_per_day: float
    trend_signal: Literal["Bullish", "Bearish", "Neutral"]
    sma_short_window: int
    sma_long_window: int
    ma_forecast_window: int


class PredictionResponse(BaseModel):
    symbol: str
    name: str
    exchange: str
    currency: str = "INR"
    period: str
    horizon: int
    data_source: Literal["yfinance", "sample_fallback", "sample"]
    warning: str | None = None
    historical: list[HistoricalPoint]
    forecast: list[ForecastPoint]
    metrics: BacktestComparison
    summary: PredictionSummary
