"""OHLCV feature engineering + triple-barrier labels."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def bars_to_arrays(bars: List[dict]) -> Dict[str, np.ndarray]:
    # expect chronological ascending; EA may send newest-first — normalize
    times = np.array([int(b["time"]) for b in bars], dtype=np.int64)
    order = np.argsort(times)
    out = {
        "time": times[order],
        "open": np.array([float(bars[i]["open"]) for i in order], dtype=np.float64),
        "high": np.array([float(bars[i]["high"]) for i in order], dtype=np.float64),
        "low": np.array([float(bars[i]["low"]) for i in order], dtype=np.float64),
        "close": np.array([float(bars[i]["close"]) for i in order], dtype=np.float64),
        "volume": np.array([float(bars[i].get("volume", 0) or 0) for i in order], dtype=np.float64),
    }
    return out


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    out = np.empty_like(x)
    a = 2.0 / (n + 1)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def _rsi(close: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(close, prepend=close[0])
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    ru = _ema(up, n)
    rd = _ema(dn, n)
    rs = np.where(rd == 0, 100.0, ru / (rd + 1e-12))
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    prev = np.roll(c, 1)
    prev[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    return _ema(tr, n)


def _macd(close: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    macd = _ema(close, 12) - _ema(close, 26)
    signal = _ema(macd, 9)
    return macd, macd - signal


FEATURE_NAMES = [
    "ret_1", "ret_3", "ret_8", "ret_21",
    "atr_pct", "rsi", "ema20_dist", "ema50_dist",
    "macd", "macd_hist",
    "body_ratio", "upper_wick", "lower_wick",
    "swing_dist", "fvg_up", "fvg_dn", "liq_sweep",
    "vol_regime", "hour_sin", "hour_cos",
    "mom_strength",
]


def build_feature_row(a: Dict[str, np.ndarray], atr_hint: float = 0.0) -> Tuple[Dict[str, float], Dict[str, Any]]:
    c, h, l, o = a["close"], a["high"], a["low"], a["open"]
    n = len(c)
    i = n - 1
    atr = _atr(h, l, c)
    atr_i = float(atr[i]) if atr[i] > 0 else (atr_hint if atr_hint > 0 else float(np.std(c[-20:]) + 1e-8))
    ema20, ema50 = _ema(c, 20), _ema(c, 50)
    rsi = _rsi(c)
    macd, hist = _macd(c)
    rng = max(h[i] - l[i], 1e-12)
    body = abs(c[i] - o[i]) / rng
    uw = (h[i] - max(c[i], o[i])) / rng
    lw = (min(c[i], o[i]) - l[i]) / rng
    # simple swing: distance from 20-bar high/low mid
    hh, ll = float(np.max(h[-20:])), float(np.min(l[-20:]))
    mid = 0.5 * (hh + ll)
    swing = (c[i] - mid) / atr_i
    fvg_up = 1.0 if n >= 3 and l[i] > h[i - 2] else 0.0
    fvg_dn = 1.0 if n >= 3 and h[i] < l[i - 2] else 0.0
    # liquidity sweep: wick beyond prior swing then close back
    liq = 0.0
    if n >= 10:
        if h[i] > np.max(h[-10:-1]) and c[i] < h[i] - 0.4 * rng:
            liq = -1.0
        elif l[i] < np.min(l[-10:-1]) and c[i] > l[i] + 0.4 * rng:
            liq = 1.0
    atr_ma = float(np.mean(atr[-50:])) if n >= 50 else atr_i
    vol_regime = atr_i / (atr_ma + 1e-12)
    # hour from unix (approx UTC)
    hour = (int(a["time"][i]) % 86400) / 3600.0
    hour_sin = float(np.sin(2 * np.pi * hour / 24))
    hour_cos = float(np.cos(2 * np.pi * hour / 24))
    mom = (c[i] - c[max(0, i - 8)]) / atr_i

    feat = {
        "ret_1": float((c[i] / c[i - 1] - 1) if i > 0 else 0),
        "ret_3": float((c[i] / c[max(0, i - 3)] - 1)),
        "ret_8": float((c[i] / c[max(0, i - 8)] - 1)),
        "ret_21": float((c[i] / c[max(0, i - 21)] - 1)),
        "atr_pct": float(atr_i / (c[i] + 1e-12)),
        "rsi": float(rsi[i]),
        "ema20_dist": float((c[i] - ema20[i]) / atr_i),
        "ema50_dist": float((c[i] - ema50[i]) / atr_i),
        "macd": float(macd[i] / atr_i),
        "macd_hist": float(hist[i] / atr_i),
        "body_ratio": float(body),
        "upper_wick": float(uw),
        "lower_wick": float(lw),
        "swing_dist": float(swing),
        "fvg_up": fvg_up,
        "fvg_dn": fvg_dn,
        "liq_sweep": float(liq),
        "vol_regime": float(vol_regime),
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "mom_strength": float(mom),
    }
    return feat, {"atr": atr_i, "vol_regime": vol_regime}


def detect_regime(feat: Dict[str, float]) -> str:
    vr = feat.get("vol_regime", 1.0)
    trend = abs(feat.get("ema20_dist", 0)) + abs(feat.get("ema50_dist", 0))
    if vr >= 1.6:
        return "high_vol"
    if trend >= 1.2 and abs(feat.get("mom_strength", 0)) > 0.8:
        return "trend"
    return "range"


def triple_barrier_label(
    a: Dict[str, np.ndarray], i: int, atr_mult_tp: float = 1.2, atr_mult_sl: float = 1.0, horizon: int = 12
) -> int:
    """+1 TP hit first, -1 SL first, 0 timeout/neutral. Labels for long-style barrier; flip for short separately."""
    c, h, l = a["close"], a["high"], a["low"]
    atr = _atr(h, l, c)
    atr_i = float(atr[i]) if atr[i] > 0 else float(np.std(c[max(0, i - 20) : i + 1]) + 1e-8)
    entry = c[i]
    tp = entry + atr_mult_tp * atr_i
    sl = entry - atr_mult_sl * atr_i
    end = min(len(c) - 1, i + horizon)
    for j in range(i + 1, end + 1):
        if l[j] <= sl:
            return -1
        if h[j] >= tp:
            return 1
    # timeout: sign of return if meaningful
    ret = (c[end] - entry) / atr_i
    if ret > 0.25:
        return 1
    if ret < -0.25:
        return -1
    return 0


def dataset_from_bars(bars: List[dict], horizon: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    a = bars_to_arrays(bars)
    n = len(a["close"])
    X, y = [], []
    for i in range(40, n - horizon - 1):
        # slice up to i inclusive
        sub = {k: v[: i + 1] for k, v in a.items()}
        feat, _ = build_feature_row(sub)
        lab = triple_barrier_label(a, i, horizon=horizon)
        if lab == 0:
            continue
        X.append([feat[k] for k in FEATURE_NAMES])
        y.append(1 if lab > 0 else 0)  # buy-ish class; sell scored via 1-prob + rule
    if not X:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros((0,), dtype=int)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int)


def vectorize(feat: Dict[str, float]) -> np.ndarray:
    return np.asarray([[feat.get(k, 0.0) for k in FEATURE_NAMES]], dtype=np.float64)
Next, the model and storage files:
