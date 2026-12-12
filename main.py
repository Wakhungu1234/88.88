"""Hybrid SMC AI trading API — FastAPI + uvicorn."""
from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

import storage
import model as ml
from features import build_feature_row, bars_to_arrays

# ---- config ----
API_KEY = os.getenv("API_KEY", "Wakhungu328")  # Set a private API_KEY environment variable when deploying
DATA_DIR = os.getenv("DATA_DIR", "./data")
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.55"))
RETRAIN_MINUTES = int(os.getenv("RETRAIN_MINUTES", "30"))
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "120"))
MAX_BARS_PER_REQUEST = int(os.getenv("MAX_BARS_PER_REQUEST", "500"))
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(2 * 1024 * 1024)))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("hsmc")

_rate: Dict[str, List[float]] = {}
_rate_lock = threading.Lock()
_stop_bg = threading.Event()


def _check_rate(client: str) -> None:
    now = time.time()
    with _rate_lock:
        hits = [t for t in _rate.get(client, []) if now - t < 60.0]
        if len(hits) >= RATE_LIMIT_PER_MIN:
            raise HTTPException(429, "rate limit")
        hits.append(now)
        _rate[client] = hits


def require_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-KEY")) -> None:
    if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, "unauthorized")


def _retrain_loop() -> None:
    while not _stop_bg.wait(RETRAIN_MINUTES * 60):
        try:
            n = storage.count_labeled()
            if n >= ml.MIN_SAMPLES:
                log.info("background retrain: %s labeled rows", n)
                ml.train_and_save(DATA_DIR)
        except Exception:
            log.exception("background retrain failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init(DATA_DIR)
    ml.load_or_init(DATA_DIR)
    t = threading.Thread(target=_retrain_loop, name="retrain", daemon=True)
    t.start()
    log.info("server ready data_dir=%s model=%s", DATA_DIR, ml.status().get("version"))
    yield
    _stop_bg.set()


app = FastAPI(title="Hybrid SMC AI Server", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def body_limit(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl and int(cl) > MAX_BODY_BYTES:
        return JSONResponse({"detail": "payload too large"}, status_code=413)
    # never log API key
    client = request.client.host if request.client else "unknown"
    if request.url.path != "/health":
        try:
            _check_rate(client)
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code)
    return await call_next(request)


# ---- schemas ----
class Bar(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @field_validator("open", "high", "low", "close")
    @classmethod
    def pos(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("price must be > 0")
        return v


class IngestRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=32)
    timeframe: str = Field(..., min_length=1, max_length=16)
    bars: List[Bar]

    @field_validator("bars")
    @classmethod
    def bar_count(cls, v: List[Bar]) -> List[Bar]:
        if not v:
            raise ValueError("bars empty")
        if len(v) > MAX_BARS_PER_REQUEST:
            raise ValueError(f"max {MAX_BARS_PER_REQUEST} bars")
        return v


class SignalRequest(BaseModel):
    symbol: str
    timeframe: str
    bars: List[Bar]
    rule_direction: int = 0  # 1 buy, -1 sell, 0 none
    zone_tag: str = ""
    atr: float = 0.0

    @field_validator("bars")
    @classmethod
    def bar_count(cls, v: List[Bar]) -> List[Bar]:
        if len(v) < 40:
            raise ValueError("need >= 40 bars")
        if len(v) > MAX_BARS_PER_REQUEST:
            raise ValueError(f"max {MAX_BARS_PER_REQUEST} bars")
        return v

    @field_validator("rule_direction")
    @classmethod
    def dir_ok(cls, v: int) -> int:
        if v not in (-1, 0, 1):
            raise ValueError("rule_direction must be -1,0,1")
        return v


class OutcomeRequest(BaseModel):
    symbol: str
    timeframe: str
    feature_id: Optional[str] = None
    direction: int
    profit: float
    bars_held: int = 0
    features: Optional[Dict[str, float]] = None


class TrainRequest(BaseModel):
    force: bool = False


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "ts": int(time.time())}


@app.post("/ingest", dependencies=[Depends(require_api_key)])
def ingest(req: IngestRequest) -> Dict[str, Any]:
    n = storage.upsert_bars(req.symbol, req.timeframe, [b.model_dump() for b in req.bars])
    return {"stored": n, "symbol": req.symbol, "timeframe": req.timeframe}


@app.post("/signal", dependencies=[Depends(require_api_key)])
def signal(req: SignalRequest) -> Dict[str, Any]:
    arrays = bars_to_arrays([b.model_dump() for b in req.bars])
    feat, meta = build_feature_row(arrays, atr_hint=req.atr)
    pred = ml.predict(feat, rule_direction=req.rule_direction, zone_tag=req.zone_tag, atr=req.atr or meta.get("atr", 0.0))
    fid = storage.save_feature_snapshot(req.symbol, req.timeframe, feat, pred)
    pred["feature_id"] = fid
    pred["min_confidence"] = MIN_CONFIDENCE
    return pred


@app.post("/outcome", dependencies=[Depends(require_api_key)])
def outcome(req: OutcomeRequest) -> Dict[str, Any]:
    storage.save_outcome(
        feature_id=req.feature_id,
        symbol=req.symbol,
        timeframe=req.timeframe,
        direction=req.direction,
        profit=req.profit,
        bars_held=req.bars_held,
        features=req.features,
    )
    return {"ok": True}


@app.post("/train", dependencies=[Depends(require_api_key)])
def train(req: TrainRequest, bg: BackgroundTasks) -> Dict[str, Any]:
    n = storage.count_labeled()
    if n < ml.MIN_SAMPLES and not req.force:
        return {"started": False, "reason": f"need >= {ml.MIN_SAMPLES} labeled rows, have {n}"}

    def _job():
        try:
            ml.train_and_save(DATA_DIR)
        except Exception:
            log.exception("manual train failed")

    bg.add_task(_job)
    return {"started": True, "labeled": n}


@app.get("/model/status", dependencies=[Depends(require_api_key)])
def model_status() -> Dict[str, Any]:
    st = ml.status()
    st["labeled_rows"] = storage.count_labeled()
    st["bar_rows"] = storage.count_bars()
    return st
