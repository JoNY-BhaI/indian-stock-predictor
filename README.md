# Indian Stock Market Predictor (NSE & BSE)

A lightweight, GitHub-ready **Stock Market Prediction** web application built with **FastAPI**, **scikit-learn**, **yfinance**, and **Chart.js** that runs locally on `http://127.0.0.1:8000`.

It focuses on **Indian equities and indices** (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `^NSEI`, `^BSESN`, etc.) and compares two interpretable baseline forecasting models:
- **Linear Regression** (recent trend projection + chronological backtest)
- **Moving Average (SMA)** (recursive rolling Simple Moving Average baseline + 20-day / 50-day SMA indicators)

> **Disclaimer:** This project is for educational and analytical exploration only and is **not** financial or investment advice.

---

## Features

- **Indian Market Focus:** Supports NSE (`.NS`), BSE (`.BO`), and major Indian indices (`^NSEI`, `^BSESN`). Plain symbols like `RELIANCE` automatically normalize to `RELIANCE.NS`.
- **Interactive Localhost Dashboard:** Dark-themed responsive UI with Chart.js visualizations, INR (`₹`) formatting, forecast horizon slider (`5–30` trading days), and day-by-day forecast table.
- **Model Evaluation:** Chronological 80/20 train-test split reporting **MAE**, **RMSE**, **MAPE (%)**, and **R²** for both Linear Regression and Moving Average.
- **Offline-Resilient:** Uses live Yahoo Finance data via `yfinance` with an automatic deterministic sample data fallback if offline or rate-limited (plus an explicit **Offline Sample Mode** toggle).
- **GitHub Ready:** Includes `.gitignore`, `LICENSE`, `requirements.txt`, `pytest` unit/API tests, and a GitHub Actions CI workflow (`.github/workflows/ci.yml`).

---

## Project Structure

```text
indian-stock-predictor/
├── .github/workflows/ci.yml   # GitHub Actions CI test pipeline
├── app/
│   ├── main.py                # FastAPI server & API routes
│   ├── market_data.py         # NSE/BSE ticker catalog, yfinance loader & fallback
│   ├── predictor.py           # Linear Regression & Moving Average engine
│   └── schemas.py             # Pydantic response models
├── static/
│   ├── index.html             # Web dashboard UI
│   ├── styles.css             # Styling
│   └── app.js                 # API client & Chart.js rendering
├── tests/
│   ├── test_predictor.py      # Model & symbol normalization tests
│   └── test_api.py            # FastAPI integration tests
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Run Locally on `localhost`

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the FastAPI server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser to:
- **Dashboard:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Swagger API Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Run Tests

```bash
pytest -v
```

---

## Push / Deploy to Your GitHub Repository

1. Create an empty repository on GitHub (e.g., `indian-stock-predictor`).
2. Link your local folder to GitHub and push:

```bash
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

Once pushed, GitHub Actions will automatically run `pytest` on every push and pull request to `main`.
