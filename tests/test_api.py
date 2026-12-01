"""Integration tests for FastAPI endpoints."""

import asyncio

import httpx

from app.main import app


def _get(path: str) -> httpx.Response:
    async def _request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get(path)

    return asyncio.run(_request())


def test_health_and_dashboard():
    health = _get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    home = _get("/")
    assert home.status_code == 200
    assert "Indian Stock Market Predictor" in home.text


def test_list_indian_stocks():
    res = _get("/api/stocks")
    assert res.status_code == 200
    stocks = res.json()
    symbols = {item["symbol"] for item in stocks}
    assert {"RELIANCE.NS", "TCS.NS", "INFY.NS", "^NSEI"}.issubset(symbols)


def test_predict_endpoint_sample_mode():
    res = _get("/api/predict?symbol=INFY&period=6mo&horizon=7&ma_window=10&use_sample=true")
    assert res.status_code == 200
    body = res.json()
    assert body["symbol"] == "INFY.NS"
    assert body["exchange"] == "NSE"
    assert body["currency"] == "INR"
    assert body["data_source"] == "sample"
    assert len(body["forecast"]) == 7
    assert body["metrics"]["test_size"] >= 5


def test_predict_endpoint_rejects_invalid_period_and_exchange():
    bad_period = _get("/api/predict?symbol=TCS.NS&period=10y&use_sample=true")
    assert bad_period.status_code == 400

    bad_exchange = _get("/api/predict?symbol=MSFT.US&period=6mo&use_sample=true")
    assert bad_exchange.status_code == 400
