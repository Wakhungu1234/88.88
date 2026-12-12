"""SQLite persistence for bars, feature snapshots, outcomes."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from features import FEATURE_NAMES, bars_to_arrays, build_feature_row, dataset_from_bars, triple_barrier_label

_lock = threading.Lock()
_db_path = ""


def init(data_dir: str) -> None:
    global _db_path
    os.makedirs(data_dir, exist_ok=True)
    _db_path = os.path.join(data_dir, "hsmc.sqlite")
    with _connect() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS bars (
              symbol TEXT, timeframe TEXT, t INTEGER,
              o REAL, h REAL, l REAL, c REAL, v REAL,
              PRIMARY KEY(symbol, timeframe, t)
            );
            CREATE TABLE IF NOT EXISTS features (
              id TEXT PRIMARY KEY,
              symbol TEXT, timeframe TEXT, ts INTEGER,
              feat_json TEXT, pred_json TEXT
            );
            CREATE TABLE IF NOT EXISTS outcomes (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              feature_id TEXT,
              symbol TEXT, timeframe TEXT, ts INTEGER,
              direction INTEGER, profit REAL, bars_held INTEGER,
              feat_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_bars_sym ON bars(symbol, timeframe, t);
            """
        )


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def upsert_bars(symbol: str, timeframe: str, bars: List[dict]) -> int:
    with _lock, _connect() as c:
        n = 0
        for b in bars:
            c.execute(
                "INSERT OR REPLACE INTO bars(symbol,timeframe,t,o,h,l,c,v) VALUES(?,?,?,?,?,?,?,?)",
                (
                    symbol, timeframe, int(b["time"]),
                    float(b["open"]), float(b["high"]), float(b["low"]),
                    float(b["close"]), float(b.get("volume", 0) or 0),
                ),
            )
            n += 1
        c.commit()
        return n


def count_bars() -> int:
    with _lock, _connect() as c:
        return int(c.execute("SELECT COUNT(*) FROM bars").fetchone()[0])


def count_labeled() -> int:
    with _lock, _connect() as c:
        return int(c.execute("SELECT COUNT(*) FROM outcomes WHERE profit IS NOT NULL").fetchone()[0])


def save_feature_snapshot(symbol: str, timeframe: str, feat: dict, pred: dict) -> str:
    fid = uuid.uuid4().hex[:16]
    with _lock, _connect() as c:
        c.execute(
            "INSERT INTO features(id,symbol,timeframe,ts,feat_json,pred_json) VALUES(?,?,?,?,?,?)",
            (fid, symbol, timeframe, int(time.time()), json.dumps(feat), json.dumps(pred)),
        )
        c.commit()
    return fid


def save_outcome(
    feature_id: Optional[str],
    symbol: str,
    timeframe: str,
    direction: int,
    profit: float,
    bars_held: int = 0,
    features: Optional[dict] = None,
) -> None:
    feat_json = None
    if features:
        feat_json = json.dumps(features)
    elif feature_id:
        with _lock, _connect() as c:
            row = c.execute("SELECT feat_json FROM features WHERE id=?", (feature_id,)).fetchone()
            if row:
                feat_json = row["feat_json"]
    with _lock, _connect() as c:
        c.execute(
            "INSERT INTO outcomes(feature_id,symbol,timeframe,ts,direction,profit,bars_held,feat_json) VALUES(?,?,?,?,?,?,?,?)",
            (feature_id, symbol, timeframe, int(time.time()), int(direction), float(profit), int(bars_held), feat_json),
        )
        c.commit()


def load_training_matrix() -> Tuple[np.ndarray, np.ndarray]:
    """Outcomes with feature snapshots → X,y (y=1 if profit>0)."""
    with _lock, _connect() as c:
        rows = c.execute(
            "SELECT direction, profit, feat_json FROM outcomes WHERE feat_json IS NOT NULL"
        ).fetchall()
    X, y = [], []
    for r in rows:
        try:
            feat = json.loads(r["feat_json"])
            vec = [float(feat.get(k, 0.0)) for k in FEATURE_NAMES]
        except Exception:
            continue
        # label: profitable long / short both map to "correct direction class"
        # store buy-class as 1 when (direction>0 and profit>0) or (direction<0 and profit<0) wait:
        # simpler: profitable trade in its direction → class 1 for that side's features;
        # we train buy-ish probability; for sell outcomes flip sign features lightly via label 0
        profitable = float(r["profit"]) > 0
        direction = int(r["direction"])
        if direction > 0:
            label = 1 if profitable else 0
        elif direction < 0:
            label = 0 if profitable else 1  # sell win ⇒ lower buy prob
        else:
            continue
        X.append(vec)
        y.append(label)
    if not X:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros((0,), dtype=int)
    return np.asarray(X, np.float64), np.asarray(y, int)


def build_labels_from_bars(horizon: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    with _lock, _connect() as c:
        syms = c.execute("SELECT DISTINCT symbol, timeframe FROM bars").fetchall()
    Xs, ys = [], []
    for row in syms:
        with _lock, _connect() as c:
            bars = c.execute(
                "SELECT t AS time, o AS open, h AS high, l AS low, c AS close, v AS volume "
                "FROM bars WHERE symbol=? AND timeframe=? ORDER BY t ASC",
                (row["symbol"], row["timeframe"]),
            ).fetchall()
        blist = [dict(b) for b in bars]
        if len(blist) < 80:
            continue
        X, y = dataset_from_bars(blist, horizon=horizon)
        if len(y):
            Xs.append(X)
            ys.append(y)
    if not Xs:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros((0,), dtype=int)
    return np.vstack(Xs), np.concatenate(ys)
