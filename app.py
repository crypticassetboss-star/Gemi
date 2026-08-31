import os
import threading
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from tradingagents.dataflows import interface
from finnhub_vendor import get_finnhub_indicator, get_finnhub_stock

# Register finnhub methods into runtime vendor router
if "finnhub" not in interface.VENDOR_LIST:
    interface.VENDOR_LIST.append("finnhub")
interface.VENDOR_METHODS["get_stock_data"]["finnhub"] = get_finnhub_stock
interface.VENDOR_METHODS["get_indicators"]["finnhub"] = get_finnhub_indicator

app = FastAPI(title="TradingAgents Finnhub Service")

DEFAULT_ANALYSTS = ["market"]
VALID_ANALYSTS = {"market", "fundamentals", "news", "sentiment"}

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


@app.get("/")
def root():
    return {
        "status": "online",
        "service": "tradingagents-finnhub",
        "provider": "google-free-tier",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "analyze_sample": "/analyze?ticker=NVDA&date=2026-08-28",
            "status_lookup": "/analyze/{job_id}",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok"}


def _run_analysis(job_id: str, ticker: str, date: str, analysts: list[str]):
    try:
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        config = DEFAULT_CONFIG.copy()
        config["llm_provider"] = "google"
        config["deep_think_llm"] = "gemini-3.6-flash"
        config["quick_think_llm"] = "gemini-3.6-flash"

        config["data_vendors"] = {
            **config.get("data_vendors", {}),
            "core_stock_apis": "finnhub",
            "technical_indicators": "finnhub",
        }

        ta = TradingAgentsGraph(
            selected_analysts=analysts, debug=False, config=config
        )
        _, decision = ta.propagate(ticker, date)

        with _jobs_lock:
            _jobs[job_id].update(
                status="done",
                decision=decision,
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id].update(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )


def _start_job(ticker: str, date: str, analysts_param: str | None) -> dict:
    missing = [
        key
        for key in ("GOOGLE_API_KEY", "FINNHUB_API_KEY")
        if not os.environ.get(key)
    ]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{', '.join(missing)} not set on this service. "
                "Add them in the Render dashboard under Environment, then redeploy."
            ),
        )

    # Sanitize inputs from formatting backticks or trailing whitespace
    clean_ticker = ticker.strip().upper().replace("`", "").replace("'", "").replace('"', "")
    clean_date = date.strip().replace("`", "").replace("'", "").replace('"', "").split()[0]

    if analysts_param:
        analysts = [a.strip() for a in analysts_param.split(",") if a.strip()]
        invalid = [a for a in analysts if a not in VALID_ANALYSTS]
        if invalid or not analysts:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid analysts {invalid}. Choose from: {sorted(VALID_ANALYSTS)}.",
            )
    else:
        analysts = DEFAULT_ANALYSTS

    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "ticker": clean_ticker,
            "date": clean_date,
            "analysts": analysts,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }

    thread = threading.Thread(
        target=_run_analysis, args=(job_id, clean_ticker, clean_date, analysts), daemon=True
    )
    thread.start()

    return {"job_id": job_id, "status": "running", "analysts": analysts}


@app.post("/analyze")
def start_analysis(ticker: str, date: str, analysts: str | None = None):
    try:
        return _start_job(ticker, date, analysts)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/analyze/{job_id}")
def get_analysis(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return job


@app.get("/analyze")
def analyze_get(ticker: str, date: str, analysts: str | None = None):
    try:
        return _start_job(ticker, date, analysts)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
