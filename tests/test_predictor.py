"""Unit tests for symbol normalization, sample data, and prediction models."""

import numpy as np
import pandas as pd
import pytest

from app.market_data import generate_sample_stock_df, normalize_indian_symbol
from app.predictor import build_prediction


def test_normalize_indian_symbol_variants():
    assert normalize_indian_symbol("reliance") == "RELIANCE.NS"
    assert normalize_indian_symbol(" tcs.ns ") == "TCS.NS"
    assert normalize_indian_symbol("infy.bo") == "INFY.BO"
    assert normalize_indian_symbol("^nsei") == "^NSEI"
    assert normalize_indian_symbol("^BSESN") == "^BSESN"


def test_normalize_indian_symbol_rejects_non_indian():
    with pytest.raises(ValueError, match="Unsupported exchange"):
        normalize_indian_symbol("AAPL.US")

    with pytest.raises(ValueError, match="cannot be empty"):
        normalize_indian_symbol("   ")


def test_build_prediction_linear_uptrend():
    dates = pd.bdate_range("2026-01-01", periods=80)
    closes = np.linspace(1000.0, 1158.0, 80)  # Exact +2.0 INR/day uptrend
    df = pd.DataFrame(
        {
            "Date": [d.strftime("%Y-%m-%d") for d in dates],
            "Open": closes - 2.0,
            "High": closes + 5.0,
            "Low": closes - 5.0,
            "Close": closes,
            "Volume": [1_000_000] * 80,
        }
    )

    result = build_prediction(
        df=df,
        symbol="TCS.NS",
        name="Tata Consultancy Services Ltd.",
        exchange="NSE",
        period="6mo",
        horizon=10,
        data_source="sample",
    )

    assert len(result.historical) == 80
    assert len(result.forecast) == 10
    assert result.summary.trend_signal == "Bullish"
    assert result.summary.lr_slope_per_day == pytest.approx(2.0, abs=0.05)
    assert result.forecast[-1].linear_regression == pytest.approx(1178.0, abs=0.2)
    assert result.metrics.linear_regression.r2 == pytest.approx(1.0, abs=1e-4)


def test_generate_sample_df_is_deterministic_and_sufficient():
    df1 = generate_sample_stock_df("RELIANCE.NS", period="6mo")
    df2 = generate_sample_stock_df("RELIANCE.NS", period="6mo")

    assert len(df1) >= 100
    assert df1.equals(df2)
    assert list(df1.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]
