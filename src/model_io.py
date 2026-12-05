"""Compact XGBoost model storage: binary UBJSON, gzip-compressed (~4x smaller than JSON)."""
from __future__ import annotations

import gzip
from pathlib import Path

import xgboost as xgb


def save_xgb(model: xgb.XGBRegressor, path: Path) -> None:
    raw = model.get_booster().save_raw(raw_format="ubj")
    with gzip.open(path, "wb", compresslevel=9) as f:
        f.write(raw)


def load_xgb(path: Path) -> xgb.XGBRegressor:
    m = xgb.XGBRegressor()
    with gzip.open(path, "rb") as f:
        m.load_model(bytearray(f.read()))
    return m
