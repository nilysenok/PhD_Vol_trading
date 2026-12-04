"""Чтение рядов версий сессии LightGBM с проверкой sha256 (лист В5-ITOG2). Только чтение; обучения нет.

Вынесено из `load.py` (В9-RAZV): `lgbm_h1f` импортирует `lgbm_itog.load` и `lgbm_itog.calc`, поэтому они входят в sha замыкания кода ворот h1
(`docs/plany/lgbm/VOROTA.csv`) и остаются байт в байт как в коммите ворот `9b63e9311`. Этот модуль не импортируется ни одним пакетом ворот —
в замыкание не входит; правки чтения рядов сессии sha ворот не меняют (охрана: `tests/test_gl3v_lgbm_vorota_sha.py`).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .load import FORBIDDEN_FROM, REPO, clip, sha256

SHA_PREFIX = "sha256:"


def expected_sha(series_id: str) -> str:
    """У ряда сессии в столбце `series_id` строки VERSII.csv записано `sha256:<hex>` — ожидаемый sha файла."""
    if not series_id.startswith(SHA_PREFIX) or len(series_id) != len(SHA_PREFIX) + 64:
        raise ValueError(f"ряд сессии: в series_id нет sha256 (`{SHA_PREFIX}<64 hex>`): {series_id!r}")
    return series_id[len(SHA_PREFIX):]


def load_session(rel: str, sha: str, base: Path = REPO) -> tuple[list, list]:
    """Ряд версии сессии (date, ticker, rv, f; `tp` не читается). Сначала sha256 файла — несовпадение: отказ до чтения данных.
    Затем чтение с предикатом date < 2026-03-02 и вторая страховка: строка отложенной выборки в кадре — отказ."""
    p = Path(base) / rel
    got = sha256(p)
    if got != sha:
        raise ValueError(f"ряд сессии {rel}: sha256 файла {got} ≠ записанному {sha}; данные не читались")
    d = pd.read_parquet(p, columns=["date", "ticker", "rv", "f"], filters=[("date", "<", FORBIDDEN_FROM)])
    d["date"] = pd.to_datetime(d["date"])
    if len(d) and d["date"].max() >= FORBIDDEN_FROM:
        raise ValueError(f"ряд сессии {rel}: прочитана дата {d['date'].max().date()} ≥ 2026-03-02")
    return clip([d]), [(rel, got, sha)]
