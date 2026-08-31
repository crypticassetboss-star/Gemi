import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

from tradingagents.dataflows.errors import (
    NoMarketDataError,
    VendorNotConfiguredError,
    VendorRateLimitError,
)

INDICATOR_DESCRIPTIONS = {
    "close_50_sma": "50 SMA: A medium-term trend indicator.",
    "close_200_sma": "200 SMA: A long-term trend benchmark.",
    "close_10_ema": "10 EMA: A responsive short-term average.",
    "macd": "MACD: Computes momentum via differences of EMAs.",
    "macds": "MACD Signal: An EMA smoothing of the MACD line.",
    "macdh": "MACD Histogram: Shows the gap between the MACD line and its signal.",
    "rsi": "RSI: Measures momentum to flag overbought/oversold conditions.",
    "boll": "Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands.",
    "boll_ub": "Bollinger Upper Band: 2 standard deviations above middle line.",
    "boll_lb": "Bollinger Lower Band: 2 standard deviations below middle line.",
    "atr": "ATR: Averages true range to measure volatility.",
    "vwma": "VWMA: A moving average weighted by volume.",
}

# In-memory candle cache: (symbol_date) -> pd.DataFrame
_CANDLE_CACHE: dict[str, pd.DataFrame] = {}


def _fetch_finnhub_candles(symbol: str, end_dt: datetime) -> pd.DataFrame:
    """Fetches 500 days of OHLCV candles once and caches in memory."""
    sym = symbol.upper().strip()
    cache_key = f"{sym}_{end_dt.strftime('%Y-%m-%d')}"
    if cache_key in _CANDLE_CACHE:
        return _CANDLE_CACHE[cache_key].copy()

    api_key = os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        raise VendorNotConfiguredError("FINNHUB_API_KEY is not configured.")

    start_dt = end_dt - timedelta(days=500)
    from_ts = int(start_dt.replace(tzinfo=timezone.utc).timestamp())
    to_ts = int(end_dt.replace(tzinfo=timezone.utc).timestamp()) + 86399

    url = "https://finnhub.io/api/v1/stock/candle"
    params = {
        "symbol": sym,
        "resolution": "D",
        "from": from_ts,
        "to": to_ts,
        "token": api_key,
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json",
        "X-Finnhub-Token": api_key,
    }

    max_retries = 3
    last_err = None

    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=15)

            if response.status_code == 200:
                data = response.json()
                if data.get("s") == "no_data" or not data.get("t"):
                    raise NoMarketDataError(
                        symbol=sym,
                        canonical=sym,
                        detail=f"No candle data returned up to {end_dt.strftime('%Y-%m-%d')}",
                    )

                df = pd.DataFrame({
                    "timestamp": [
                        datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                        for ts in data["t"]
                    ],
                    "open": data["o"],
                    "high": data["h"],
                    "low": data["l"],
                    "close": data["c"],
                    "volume": data["v"],
                })
                df["date_dt"] = pd.to_datetime(df["timestamp"])
                df = df.sort_values("date_dt").reset_index(drop=True)
                _CANDLE_CACHE[cache_key] = df
                return df.copy()

            if response.status_code == 429 or response.status_code == 503 or "rate limited" in response.text.lower():
                if attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise VendorRateLimitError("Finnhub/Cloudflare temporary rate limit reached.")

            if response.status_code in (401, 403):
                raise VendorNotConfiguredError("Invalid or unauthorized FINNHUB_API_KEY.")

            raise RuntimeError(f"Finnhub API returned status {response.status_code}: {response.text[:200]}")

        except (requests.RequestException, VendorRateLimitError) as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise

    raise RuntimeError(f"Finnhub request failed after {max_retries} attempts: {last_err}")


def get_finnhub_stock(symbol: str, start_date: str, end_date: str) -> str:
    start_date = str(start_date).strip().replace("`", "").replace("'", "")
    end_date = str(end_date).strip().replace("`", "").replace("'", "")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    df = _fetch_finnhub_candles(symbol, end_dt)
    filtered = df[(df["timestamp"] >= start_date) & (df["timestamp"] <= end_date)]

    if filtered.empty:
        raise NoMarketDataError(
            symbol=symbol,
            canonical=symbol,
            detail=f"No candles within {start_date} to {end_date}",
        )

    return filtered[["timestamp", "open", "high", "low", "close", "volume"]].to_csv(index=False)


def get_finnhub_indicator(
    symbol: str,
    indicator: str,
    curr_date: str,
    look_back_days: int,
    interval: str = "daily",
    time_period: int = 14,
    series_type: str = "close",
    **kwargs,
) -> str:
    if indicator not in INDICATOR_DESCRIPTIONS:
        raise ValueError(f"Indicator {indicator} not supported.")

    curr_date = str(curr_date).strip().replace("`", "").replace("'", "")
    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    before_dt = curr_date_dt - timedelta(days=int(look_back_days))

    # Pulls from in-memory cache instantly
    df = _fetch_finnhub_candles(symbol, curr_date_dt)
    close = df["close"]

    if indicator == "close_50_sma":
        series = close.rolling(50).mean()
    elif indicator == "close_200_sma":
        series = close.rolling(200).mean()
    elif indicator == "close_10_ema":
        series = close.ewm(span=10, adjust=False).mean()
    elif indicator in ("macd", "macds", "macdh"):
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macds = macd.ewm(span=9, adjust=False).mean()
        series = macd if indicator == "macd" else (macds if indicator == "macds" else macd - macds)
    elif indicator == "rsi":
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / time_period, min_periods=time_period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / time_period, min_periods=time_period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        series = 100 - (100 / (1 + rs))
    elif indicator == "boll":
        series = close.rolling(20).mean()
    elif indicator == "boll_ub":
        series = close.rolling(20).mean() + 2 * close.rolling(20).std()
    elif indicator == "boll_lb":
        series = close.rolling(20).mean() - 2 * close.rolling(20).std()
    elif indicator == "atr":
        tr1 = df["high"] - df["low"]
        tr2 = (df["high"] - close.shift(1)).abs()
        tr3 = (df["low"] - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        series = tr.ewm(alpha=1 / time_period, min_periods=time_period, adjust=False).mean()
    elif indicator == "vwma":
        series = (close * df["volume"]).rolling(time_period).sum() / df["volume"].rolling(time_period).sum()
    else:
        return f"Error: Indicator {indicator} calculation not implemented."

    df["val"] = series

    mask = (df["date_dt"] >= before_dt) & (df["date_dt"] <= curr_date_dt) & df["val"].notna()
    window_df = df[mask].sort_values("date_dt")

    if window_df.empty:
        ind_string = "No data available for the specified date range.\n"
    else:
        ind_string = "".join(
            f"{row['timestamp']}: {row['val']:.4f}\n"
            for _, row in window_df.iterrows()
        )

    return (
        f"## {indicator.upper()} values from {before_dt.strftime('%Y-%m-%d')} to {curr_date}:\n\n"
        + ind_string
        + "\n\n"
        + INDICATOR_DESCRIPTIONS.get(indicator, "No description available.")
    )
