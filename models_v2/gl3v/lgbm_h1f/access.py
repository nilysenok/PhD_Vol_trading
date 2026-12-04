"""Чтение входов с предикатом по дате ПРИ чтении (до загрузки в память): строки позже границы не попадают в память вовсе.

`common.data.load` читает `features_all.parquet` и `features_pit_v3.parquet` целиком и режет по дате после загрузки. Здесь на время
контекста `source(...)` модуль `pandas` внутри `common.data` заменён прокладкой: `read_parquet` двух файлов входов получает
`filters=[("date", "<", limit)]` (тип границы — по схеме файла: date32 или timestamp). Остальные вызовы и сама `data.load` не меняются,
поэтому панель, цели и матрица признаков — побитно те же функции, что у базы. Корень входов (`--data-root`) подставляется в оба пути.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1f import spec


def bound(path, limit: pd.Timestamp):
    """Граница предиката в типе столбца `date` файла (читается схема, строки не читаются)."""
    t = pq.read_schema(str(path)).field("date").type
    return limit.date() if pa.types.is_date(t) else limit


def read_filtered(path, limit: pd.Timestamp, **kw) -> pd.DataFrame:
    """parquet со строками date < limit (предикат при чтении)."""
    return pd.read_parquet(path, filters=[("date", "<", bound(path, limit))], **kw)


class _Shim:
    """Подмена `pandas` в `data`: все атрибуты — pandas, `read_parquet` входов — с предикатом; `calls` — журнал чтений входов."""

    def __init__(self, files: dict, limit: pd.Timestamp):
        self.files, self.limit, self.calls = {str(p) for p in files}, limit, []

    def __getattr__(self, name):
        return getattr(pd, name)

    def read_parquet(self, path, *a, **kw):
        if str(path) in self.files:
            self.calls.append((str(path), str(self.limit.date())))
            return read_filtered(path, self.limit, **kw)
        return pd.read_parquet(path, *a, **kw)


def _clear_caches() -> None:
    from models_v2.gl3v.t3 import c2core, eng
    c2core._C.clear()
    eng._CACHE.clear()


@contextlib.contextmanager
def source(ext: Path, limit: pd.Timestamp):
    """Входы из `ext`, строки с date ≥ limit не читаются. Выход: прокладка (журнал `calls`). Состояние `data` и кэши матриц восстанавливаются."""
    old = (data.pd, data.FEATURES_DISS, data.FEATURES_PIT_V3)
    ext = Path(ext)
    data.FEATURES_DISS = ext / "moex_volatility/data/features/features_all.parquet"
    data.FEATURES_PIT_V3 = ext / "data/regen/features_pit_v3.parquet"
    shim = _Shim([data.FEATURES_DISS, data.FEATURES_PIT_V3], limit)
    data.pd = shim
    _clear_caches()
    try:
        yield shim
    finally:
        data.pd, data.FEATURES_DISS, data.FEATURES_PIT_V3 = old
        _clear_caches()


def limit_of(scope: str) -> pd.Timestamp:
    """Граница предиката: dev — первый день после 31.12.2021; full — 02.03.2026 (отложенная выборка не читается)."""
    return spec.DEV_CUT + pd.Timedelta(days=1) if scope == "dev" else spec.FWD_FROM
