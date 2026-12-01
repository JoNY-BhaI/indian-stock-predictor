"""Indian NSE/BSE stock catalog, Yahoo Finance loader, and offline fallback generator."""

from __future__ import annotations

import re
import zlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from app.schemas import StockOption

SUPPORTED_PERIODS = ("3mo", "6mo", "1y", "2y")

INDIAN_STOCKS: list[StockOption] = [
    StockOption(symbol="RELIANCE.NS", name="Reliance Industries Ltd.", exchange="NSE", sector="Energy & Telecom"),
    StockOption(symbol="TCS.NS", name="Tata Consultancy Services Ltd.", exchange="NSE", sector="IT Services"),
    StockOption(symbol="INFY.NS", name="Infosys Ltd.", exchange="NSE", sector="IT Services"),
    StockOption(symbol="HDFCBANK.NS", name="HDFC Bank Ltd.", exchange="NSE", sector="Banking"),
    StockOption(symbol="ICICIBANK.NS", name="ICICI Bank Ltd.", exchange="NSE", sector="Banking"),
    StockOption(symbol="SBIN.NS", name="State Bank of India", exchange="NSE", sector="Banking"),
    StockOption(symbol="BHARTIARTL.NS", name="Bharti Airtel Ltd.", exchange="NSE", sector="Telecom"),
    StockOption(symbol="ITC.NS", name="ITC Ltd.", exchange="NSE", sector="FMCG"),
    StockOption(symbol="LT.NS", name="Larsen & Toubro Ltd.", exchange="NSE", sector="Infrastructure"),
    StockOption(symbol="WIPRO.NS", name="Wipro Ltd.", exchange="NSE", sector="IT Services"),
    StockOption(symbol="MARUTI.NS", name="Maruti Suzuki India Ltd.", exchange="NSE", sector="Automobile"),
    StockOption(symbol="SUNPHARMA.NS", name="Sun Pharmaceutical Industries Ltd.", exchange="NSE", sector="Healthcare"),
    StockOption(symbol="^NSEI", name="NIFTY 50 Index", exchange="NSE", sector="Index"),
    StockOption(symbol="^BSESN", name="S&P BSE SENSEX Index", exchange="BSE", sector="Index"),
]

_STOCK_LOOKUP = {item.symbol: item for item in INDIAN_STOCKS}

_SAMPLE_BASE_PRICES: dict[str, tuple[float, float]] = {
    "RELIANCE.NS": (1285.0, 0.0005),
    "TCS.NS": (4120.0, 0.0004),
    "INFY.NS": (1860.0, 0.0006),
    "HDFCBANK.NS": (1735.0, 0.0004),
    "ICICIBANK.NS": (1290.0, 0.0005),
    "SBIN.NS": (835.0, 0.0004),
    "BHARTIARTL.NS": (1610.0, 0.0006),
    "ITC.NS": (475.0, 0.0003),
    "LT.NS": (3590.0, 0.0005),
    "WIPRO.NS": (565.0, 0.0003),
    "MARUTI.NS": (11850.0, 0.0003),
    "SUNPHARMA.NS": (1815.0, 0.0005),
    "^NSEI": (24150.0, 0.0004),
    "^BSESN": (79600.0, 0.0004),
}

_PERIOD_DAYS = {
    "3mo": 66,
    "6mo": 130,
    "1y": 252,
    "2y": 504,
}


def normalize_indian_symbol(raw_symbol: str) -> str:
    """Normalize and validate an Indian NSE/BSE stock or index symbol."""
    symbol = raw_symbol.strip().upper()
    if not symbol:
        raise ValueError("Stock symbol cannot be empty.")

    if symbol in {"^NSEI", "^BSESN"}:
        return symbol

    if "." in symbol:
        base, suffix = symbol.rsplit(".", 1)
        if suffix not in {"NS", "BO"}:
            raise ValueError(
                f"Unsupported exchange '.{suffix}'. Only Indian NSE (.NS), BSE (.BO), "
                "or ^NSEI / ^BSESN symbols are supported."
            )
        if not re.fullmatch(r"[A-Z0-9&-]{1,20}", base):
            raise ValueError(f"Invalid Indian stock symbol: '{raw_symbol}'.")
        return f"{base}.{suffix}"

    if not re.fullmatch(r"[A-Z0-9&-]{1,20}", symbol):
        raise ValueError(f"Invalid Indian stock symbol: '{raw_symbol}'.")

    # Default plain tickers (e.g., RELIANCE -> RELIANCE.NS) to NSE
    return f"{symbol}.NS"


def get_stock_metadata(symbol: str) -> tuple[str, str]:
    """Return (display_name, exchange) for a normalized Indian symbol."""
    if symbol in _STOCK_LOOKUP:
        entry = _STOCK_LOOKUP[symbol]
        return entry.name, entry.exchange

    if symbol.endswith(".BO"):
        return symbol[:-3], "BSE"
    if symbol.endswith(".NS"):
        return symbol[:-3], "NSE"
    return symbol, "NSE"


def generate_sample_stock_df(symbol: str, period: str = "6mo") -> pd.DataFrame:
    """Generate deterministic realistic Indian stock OHLCV data for offline fallback/testing."""
    n_days = _PERIOD_DAYS.get(period, 130)
    seed = zlib.crc32(f"{symbol}:{period}".encode("utf-8"))
    rng = np.random.default_rng(seed)

    base_price, drift = _SAMPLE_BASE_PRICES.get(symbol, (1500.0, 0.0004))
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=int(n_days * 1.6) + 10)
    dates = pd.bdate_range(start=start_date, end=end_date)[-n_days:]

    daily_returns = rng.normal(loc=drift, scale=0.013, size=len(dates))
    prices = np.empty(len(dates), dtype=float)
    prices[0] = base_price
    for i in range(1, len(dates)):
        prices[i] = max(10.0, prices[i - 1] * (1.0 + daily_returns[i]))

    spreads = rng.uniform(0.004, 0.016, size=len(dates))
    opens = prices * (1.0 + rng.normal(0.0, 0.004, size=len(dates)))
    highs = np.maximum(opens, prices) * (1.0 + spreads)
    lows = np.minimum(opens, prices) * (1.0 - spreads)
    volumes = rng.integers(850_000, 9_500_000, size=len(dates))

    return pd.DataFrame(
        {
            "Date": [d.strftime("%Y-%m-%d") for d in dates],
            "Open": np.round(opens, 2),
            "High": np.round(highs, 2),
            "Low": np.round(lows, 2),
            "Close": np.round(prices, 2),
            "Volume": volumes.astype(int),
        }
    )


def _clean_yfinance_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output into Date, Open, High, Low, Close, Volume columns."""
    if df is None or df.empty:
        return pd.DataFrame()

    frame = df.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)

    frame = frame.reset_index()
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    frame["Date"] = pd.to_datetime(frame[date_col]).dt.strftime("%Y-%m-%d")

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if not all(col in frame.columns for col in required):
        return pd.DataFrame()

    frame = frame[required].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    frame["Volume"] = frame["Volume"].fillna(0).astype(int)
    for col in ("Open", "High", "Low", "Close"):
        frame[col] = frame[col].astype(float).round(2)

    return frame.reset_index(drop=True)


def fetch_indian_stock_history(
    symbol: str,
    period: str = "6mo",
    use_sample: bool = False,
) -> tuple[pd.DataFrame, str, str | None]:
    """Fetch Indian stock OHLCV history from Yahoo Finance, with deterministic sample fallback."""
    if period not in SUPPORTED_PERIODS:
        raise ValueError(f"Unsupported period '{period}'. Choose from {', '.join(SUPPORTED_PERIODS)}.")

    normalized = normalize_indian_symbol(symbol)

    if use_sample:
        return generate_sample_stock_df(normalized, period), "sample", None

    try:
        ticker = yf.Ticker(normalized)
        raw_df = ticker.history(period=period, interval="1d", auto_adjust=True)
        cleaned = _clean_yfinance_df(raw_df)
        if len(cleaned) >= 30:
            return cleaned, "yfinance", None
        warning = (
            f"Live Yahoo Finance returned insufficient rows ({len(cleaned)}) for {normalized}; "
            "showing deterministic sample data instead."
        )
    except Exception as exc:
        warning = (
            f"Could not reach Yahoo Finance for {normalized} ({type(exc).__name__}); "
            "showing deterministic sample data instead."
        )

    return generate_sample_stock_df(normalized, period), "sample_fallback", warning
