import io
import logging
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

from tradingagents.dataflows.errors import (
    NoMarketDataError,
    VendorNotConfiguredError,
)

logger = logging.getLogger(__name__)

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


def _fetch_from_stooq(symbol: str) -> pd.DataFrame:
    """Fallback 1: Stooq public daily CSV (No API key, no datacenter block)."""
    sym = symbol.upper().replace(".US", "")
    url = f"https://stooq.com/q/d/l/?s={sym.lower()}.us&i=d"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    if resp.status_code == 200 and "Date,Open" in resp.text:
        df = pd.read_csv(io.StringIO(resp.text))
        if not df.empty and "Date" in df.columns and "Close" in df.columns:
            df = df.rename(
                columns={
                    "Date": "timestamp",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            df["date_dt"] = pd.to_datetime(df["timestamp"])
            return df.sort_values("date_dt").reset_index(drop=True)
    raise ValueError(f"Stooq returned no data for {symbol}")


def _fetch_from_yahoo_chart(symbol: str) -> pd.DataFrame:
    """Fallback 2: Yahoo v8 chart using curl_cffi to bypass datacenter blocks."""
    sym = symbol.upper().replace(".US", "")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1d&range=2y"
    try:
        from curl_cffi import requests as cureq
        resp = cureq.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            impersonate="chrome124",
            timeout=10,
        )
    except Exception:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)

    if resp.status_code == 200:
        data = resp.json()
        results = data.get("chart", {}).get("result", [])
        if results:
            timestamps = results[0].get("timestamp", [])
            indicators = results[0].get("indicators", {}).get("quote", [{}])[0]
            df = pd.DataFrame({
                "timestamp": [
                    datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                    for ts in timestamps
                ],
                "open": indicators.get("open", []),
                "high": indicators.get("high", []),
                "low": indicators.get("low", []),
                "close": indicators.get("close", []),
                "volume": indicators.get("volume", []),
            }).dropna(subset=["close"])
            df["date_dt"] = pd.to_datetime(df["timestamp"])
            return df.sort_values("date_dt").reset_index(drop=True)
    raise ValueError(f"Yahoo chart returned no data for {symbol}")


def _fetch_candles(symbol: str, end_dt: datetime) -> pd.DataFrame:
    """Fetches candles from Finnhub, auto-falling back if Cloudflare throttles."""
    sym = symbol.upper().strip().replace("`", "").replace("'", "")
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

    finnhub_succeeded = False
    df = pd.DataFrame()

    try:
        resp = requests.get(url, params=params, timeout=12)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("s") != "no_data" and data.get("t"):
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
                finnhub_succeeded = True
    except Exception as exc:
        logger.warning("Finnhub direct fetch error: %s", exc)

    # If Cloudflare 503 / 429 blocked Finnhub on Render, trigger seamless fallback
    if not finnhub_succeeded:
        logger.warning(
            "Finnhub blocked/rate-limited on Render. Engaging backup data feeds..."
        )
        for fallback_fn in (_fetch_from_stooq, _fetch_from_yahoo_chart):
            try:
                df = fallback_fn(sym)
                break
            except Exception as fb_err:
                logger.warning("Fallback provider failed: %s", fb_err)

    if df.empty:
        raise NoMarketDataError(
            symbol=sym,
            canonical=sym,
            detail=f"No market data obtainable for {sym} up to {end_dt.strftime('%Y-%m-%d')}",
        )

    _CANDLE_CACHE[cache_key] = df
    return df.copy()


def get_finnhub_stock(symbol: str, start_date: str, end_date: str) -> str:
    start_date = str(start_date).strip().replace("`", "").replace("'", "")
    end_date = str(end_date).strip().replace("`", "").replace("'", "")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    df = _fetch_candles(symbol, end_dt)
    filtered = df[(df["timestamp"] >= start_date) & (df["timestamp"] <= end_date)]

    if filtered.empty:
        # Fall back to latest available rows if date requested is a weekend/holiday
        filtered = df.tail(30)

    return filtered[["timestamp", "open", "high", "low", "close", "volume"]].to_csv(
        index=False
    )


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

    df = _fetch_candles(symbol, curr_date_dt)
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
        window_df = df.tail(int(look_back_days))

    ind_string = "".join(
        f"{row['timestamp']}: {row['val']:.4f}\n" for _, row in window_df.iterrows()
    )

    return (
        f"## {indicator.upper()} values from {before_dt.strftime('%Y-%m-%d')} to {curr_date}:\n\n"
        + ind_string
        + "\n\n"
        + INDICATOR_DESCRIPTIONS.get(indicator, "No description available.")
    )
