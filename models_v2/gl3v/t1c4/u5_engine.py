"""T1, упрощение h = 5 (лист Р3-T1H, п. 2): ряд K6x0 (HAR на RV без блока скачков, К1 + К5a) на full — раньше был только на dev (цикл 2) и на h = 1 (T1U.K6x0).
Расчёт — c2_engine без изменений (закрытая спецификация K6x0 цикла 2); новый только id, scope и регистрация."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from models_v2.gl3v.t1c2 import c2_engine, c2_spec

PFX = "T1-U5-"
CYCLE = "U5"
CFG = {**c2_spec.B0, "jump": "none"}  # K6x0
HS = (5,)


def code_sha() -> str:
    return c2_engine.code_sha()


def params_sha(sfx: str, scope: str) -> str:
    return hashlib.sha256(json.dumps({"cfg": c2_engine.cfg_full(CFG), "variant": sfx, "scope": scope}, sort_keys=True, default=str).encode()).hexdigest()


def data_sha() -> str:
    return c2_engine.data_sha()


def draws(sfx: str) -> list:
    return [None]


def forecast(sfx: str, h: int, scope: str = "full", draw: int | None = None) -> pd.DataFrame:
    assert sfx == "K6x0" and h in HS and scope == "full" and draw is None
    return c2_engine.forecast(CFG, h, scope)
