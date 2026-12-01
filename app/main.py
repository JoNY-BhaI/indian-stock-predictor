"""FastAPI application for the Indian Stock Market Prediction dashboard."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.market_data import (
    INDIAN_STOCKS,
    SUPPORTED_PERIODS,
    fetch_indian_stock_history,
    get_stock_metadata,
    normalize_indian_symbol,
)
from app.predictor import build_prediction
from app.schemas import PredictionResponse, StockOption

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Indian Stock Market Predictor",
    description="Localhost FastAPI + Chart.js dashboard predicting NSE/BSE stocks with Linear Regression and Moving Average baselines.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the interactive web dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/stocks", response_model=list[StockOption])
def list_indian_stocks() -> list[StockOption]:
    """Return curated popular Indian NSE/BSE stocks and indices."""
    return INDIAN_STOCKS


@app.get("/api/predict", response_model=PredictionResponse)
def predict_stock(
    symbol: str = Query(default="RELIANCE.NS", description="Indian stock ticker (e.g., RELIANCE.NS, TCS.NS, INFY.NS)"),
    period: str = Query(default="6mo", description="Historical lookback period: 3mo, 6mo, 1y, or 2y"),
    horizon: int = Query(default=14, ge=1, le=60, description="Number of future trading days to forecast"),
    ma_window: int = Query(default=10, ge=3, le=30, description="Moving average forecast window in trading days"),
    use_sample: bool = Query(default=False, description="Force deterministic offline sample data"),
) -> PredictionResponse:
    """Fetch Indian stock history and return Moving Average + Linear Regression forecasts."""
    if period not in SUPPORTED_PERIODS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported period '{period}'. Choose from {', '.join(SUPPORTED_PERIODS)}.",
        )

    try:
        normalized_symbol = normalize_indian_symbol(symbol)
        df, data_source, warning = fetch_indian_stock_history(
            symbol=normalized_symbol,
            period=period,
            use_sample=use_sample,
        )
        name, exchange = get_stock_metadata(normalized_symbol)
        return build_prediction(
            df=df,
            symbol=normalized_symbol,
            name=name,
            exchange=exchange,
            period=period,
            horizon=horizon,
            data_source=data_source,
            warning=warning,
            ma_forecast_window=ma_window,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
