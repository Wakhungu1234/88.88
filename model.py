"""Gradient boosting model + cold-start heuristic + regime risk scaling."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from features import FEATURE_NAMES, detect_regime, vectorize
import storage

log = logging.getLogger("hsmc.model")

MIN_SAMPLES = int(os.getenv("MIN_TRAIN_SAMPLES", "400"))
MODEL_LOCK = threading.Lock()

_bundle: Dict[str, Any] = {
    "model": None,
    "version": 0,
    "last_trained": None,
    "metrics": {},
    "path": None,
}


def _model_path(data_dir: str) -> str:
    return os.path.join(data_dir, "model.joblib")


def _meta_path(data_dir: str) -> str:
    return os.path.join(data_dir, "model_meta.json")


def load_or_init(data_dir: str) -> None:
    os.makedirs(data_dir, exist_ok=True)
    path = _model_path(data_dir)
    meta_p = _meta_path(data_dir)
    with MODEL_LOCK:
        _bundle["path"] = path
        if os.path.isfile(path):
            try:
                _bundle["model"] = joblib.load(path)
                if os.path.isfile(meta_p):
                    with open(meta_p) as f:
                        meta = json.load(f)
                    _bundle["version"] = meta.get("version", 1)
                    _bundle["last_trained"] = meta.get("last_trained")
                    _bundle["metrics"] = meta.get("metrics", {})
                log.info("loaded model v%s", _bundle["version"])
            except Exception:
                log.exception("model load failed; cold start")
                _bundle["model"] = None


def status() -> Dict[str, Any]:
    with MODEL_LOCK:
        return {
            "version": _bundle["version"],
            "last_trained": _bundle["last_trained"],
            "metrics": _bundle["metrics"],
            "ready": _bundle["model"] is not None,
            "min_samples": MIN_SAMPLES,
            "features": FEATURE_NAMES,
        }


def _heuristic(feat: Dict[str, float], rule_direction: int) -> Dict[str, Any]:
    score = 0.0
    score += 0.35 * np.tanh(feat.get("ema20_dist", 0))
    score += 0.25 * np.tanh(feat.get("mom_strength", 0) / 2)
    rsi = feat.get("rsi", 50)
    score += 0.15 * ((50 - abs(rsi - 50)) / 50.0) * np.sign(feat.get("ema20_dist", 0) or 1)
    score += 0.15 * np.tanh(feat.get("macd_hist", 0))
    score += 0.10 * feat.get("liq_sweep", 0)
    if rule_direction != 0:
        score = 0.6 * score + 0.4 * rule_direction
    direction = 1 if score > 0.15 else (-1 if score < -0.15 else 0)
    conf = float(min(0.85, abs(score)))
    pb = 0.5 + 0.5 * max(0, score)
    ps = 0.5 + 0.5 * max(0, -score)
    return direction, conf, float(pb), float(ps), "heuristic_cold_start"


def _regime_scales(regime: str) -> Dict[str, float]:
    if regime == "high_vol":
        return {"risk_factor": 0.55, "sl_atr_mult": 1.8, "tp_atr_mult": 2.2}
    if regime == "trend":
        return {"risk_factor": 1.0, "sl_atr_mult": 1.4, "tp_atr_mult": 2.6}
    return {"risk_factor": 0.75, "sl_atr_mult": 1.2, "tp_atr_mult": 1.6}


def predict(feat: Dict[str, float], rule_direction: int = 0, zone_tag: str = "", atr: float = 0.0) -> Dict[str, Any]:
    regime = detect_regime(feat)
    scales = _regime_scales(regime)
    reason_parts = [f"regime={regime}"]
    if zone_tag:
        reason_parts.append(f"zone={zone_tag}")

    with MODEL_LOCK:
        mdl = _bundle["model"]

    if mdl is None:
        direction, conf, pb, ps, why = _heuristic(feat, rule_direction)
        reason_parts.append(why)
    else:
        X = vectorize(feat)
        try:
            # calibrated model: predict_proba class 1 = buy-ish
            proba = mdl.predict_proba(X)[0]
            # assume classes [0,1]
            classes = list(mdl.classes_) if hasattr(mdl, "classes_") else [0, 1]
            pb = float(proba[classes.index(1)]) if 1 in classes else float(proba[-1])
            ps = 1.0 - pb
        except Exception:
            direction, conf, pb, ps, why = _heuristic(feat, rule_direction)
            reason_parts.append("predict_fallback:" + why)
            return {
                "direction": direction,
                "confidence": round(conf, 4),
                "prob_buy": round(pb, 4),
                "prob_sell": round(ps, 4),
                "sl_atr_mult": scales["sl_atr_mult"],
                "tp_atr_mult": scales["tp_atr_mult"],
                "risk_factor": scales["risk_factor"],
                "regime": regime,
                "reason": ";".join(reason_parts),
            }

        # blend lightly with rule signal
        if rule_direction == 1:
            pb = 0.75 * pb + 0.25 * 1.0
            ps = 1.0 - pb
        elif rule_direction == -1:
            ps = 0.75 * ps + 0.25 * 1.0
            pb = 1.0 - ps

        if pb >= ps and pb >= 0.52:
            direction, conf = 1, pb
        elif ps > pb and ps >= 0.52:
            direction, conf = -1, ps
        else:
            direction, conf = 0, max(pb, ps)
        reason_parts.append(f"model_v{_bundle['version']}")

    # confidence floor nudge: disagree with strong rule → reduce
    if rule_direction != 0 and direction != 0 and rule_direction != direction:
        conf *= 0.55
        reason_parts.append("rule_conflict")

    return {
        "direction": int(direction),
        "confidence": round(float(conf), 4),
        "prob_buy": round(float(pb), 4),
        "prob_sell": round(float(ps), 4),
        "sl_atr_mult": float(scales["sl_atr_mult"]),
        "tp_atr_mult": float(scales["tp_atr_mult"]),
        "risk_factor": float(scales["risk_factor"]),
        "regime": regime,
        "reason": ";".join(reason_parts),
    }


def train_and_save(data_dir: str) -> Dict[str, Any]:
    X, y = storage.load_training_matrix()
    if len(y) < MIN_SAMPLES:
        # try build from raw bars
        Xb, yb = storage.build_labels_from_bars()
        if len(yb) >= MIN_SAMPLES:
            X, y = Xb, yb
        else:
            raise RuntimeError(f"not enough samples: {len(y)}")

    # class balance check
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if min(pos, neg) < 50:
        raise RuntimeError(f"class imbalance too extreme pos={pos} neg={neg}")

    tscv = TimeSeriesSplit(n_splits=min(5, max(2, len(y) // 150)))
    accs, f1s, aucs = [], [], []
    last_model = None
    for fold, (tr, te) in enumerate(tscv.split(X)):
        base = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.06,
            max_iter=180,
            min_samples_leaf=25,
            l2_regularization=0.1,
            random_state=42,
        )
        # calibration on each fold's train
        clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
        clf.fit(X[tr], y[tr])
        proba = clf.predict_proba(X[te])[:, 1] if 1 in clf.classes_ else clf.predict_proba(X[te])[:, -1]
        pred = (proba >= 0.5).astype(int)
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, zero_division=0))
        try:
            aucs.append(roc_auc_score(y[te], proba))
        except ValueError:
            pass
        last_model = clf
        log.info("fold %s acc=%.3f f1=%.3f", fold, accs[-1], f1s[-1])

    # final fit on all
    base = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.06, max_iter=200, min_samples_leaf=25,
        l2_regularization=0.1, random_state=42,
    )
    final = CalibratedClassifierCV(base, method="isotonic", cv=3)
    final.fit(X, y)

    metrics = {
        "n": int(len(y)),
        "pos": pos,
        "neg": neg,
        "cv_accuracy": float(np.mean(accs)) if accs else None,
        "cv_f1": float(np.mean(f1s)) if f1s else None,
        "cv_auc": float(np.mean(aucs)) if aucs else None,
        "walk_forward_folds": len(accs),
    }
    path = _model_path(data_dir)
    meta_p = _meta_path(data_dir)
    with MODEL_LOCK:
        ver = int(_bundle["version"]) + 1
        joblib.dump(final, path)
        meta = {"version": ver, "last_trained": int(time.time()), "metrics": metrics, "features": FEATURE_NAMES}
        with open(meta_p, "w") as f:
            json.dump(meta, f, indent=2)
        _bundle["model"] = final
        _bundle["version"] = ver
        _bundle["last_trained"] = meta["last_trained"]
        _bundle["metrics"] = metrics
    log.info("saved model v%s metrics=%s", ver, metrics)
    return metrics
