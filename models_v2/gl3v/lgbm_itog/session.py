"""Чтение рядов версий сессии LightGBM с проверкой sha256 (лист В5-ITOG2, В14-ITOG). Только чтение; обучения нет.

Вынесено из `load.py` (В9-RAZV): `lgbm_h1f` импортирует `lgbm_itog.load` и `lgbm_itog.calc`, поэтому они входят в sha замыкания кода ворот h1
(`docs/plany/lgbm/VOROTA.csv`) и остаются байт в байт как в коммите ворот `9b63e9311`. Этот модуль не импортируется ни одним пакетом ворот —
в замыкание не входит; правки чтения рядов сессии sha ворот не меняют (охрана: `tests/test_gl3v_lgbm_vorota_sha.py`).

Два вида ряда: один прогноз `f` (`load_session`) и прогноз по зёрнам в столбцах `<префикс><зерно>` (`load_session_seeds`, ряд версии H5-7.SREZ:
`G_s42`, `G_s43`, `G_s44`); потеря строки — среднее потерь зёрен (`load.build_L`), как у ворот h5.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .load import FORBIDDEN_FROM, REPO, clip, sha256

SHA_PREFIX = "sha256:"
SEEDS = (42, 43, 44)
SEED_PREFIX = "G_s"  # прогноз версии (после слоёв) по зёрнам; F_s* — база GF175 того же ряда, здесь не читается


def expected_sha(series_id: str) -> str:
    """У ряда сессии в столбце `series_id` строки VERSII.csv записано `sha256:<hex>` — ожидаемый sha файла."""
    if not series_id.startswith(SHA_PREFIX) or len(series_id) != len(SHA_PREFIX) + 64:
        raise ValueError(f"ряд сессии: в series_id нет sha256 (`{SHA_PREFIX}<64 hex>`): {series_id!r}")
    return series_id[len(SHA_PREFIX):]


def _read(rel: str, sha: str, base: Path, columns: list) -> tuple[pd.DataFrame, str]:
    """Сначала sha256 файла — несовпадение: отказ до чтения данных. Затем чтение с предикатом date < 2026-03-02 и вторая страховка:
    строка отложенной выборки в кадре — отказ."""
    p = Path(base) / rel
    got = sha256(p)
    if got != sha:
        raise ValueError(f"ряд сессии {rel}: sha256 файла {got} ≠ записанному {sha}; данные не читались")
    d = pd.read_parquet(p, columns=columns, filters=[("date", "<", FORBIDDEN_FROM)])
    d["date"] = pd.to_datetime(d["date"])
    if len(d) and d["date"].max() >= FORBIDDEN_FROM:
        raise ValueError(f"ряд сессии {rel}: прочитана дата {d['date'].max().date()} ≥ 2026-03-02")
    return d, got


def load_session(rel: str, sha: str, base: Path = REPO) -> tuple[list, list]:
    """Ряд версии сессии (date, ticker, rv, f; `tp` не читается)."""
    d, got = _read(rel, sha, base, ["date", "ticker", "rv", "f"])
    return clip([d]), [(rel, got, sha)]


def load_session_seeds(rel: str, sha: str, base: Path = REPO, seeds: tuple = SEEDS, prefix: str = SEED_PREFIX) -> tuple[list, list]:
    """Ряд версии сессии по зёрнам: кадр на зерно (date, ticker, rv, f = столбец `<prefix><зерно>`); остальные столбцы (F_s*, w_s*, tp) не читаются."""
    d, got = _read(rel, sha, base, ["date", "ticker", "rv"] + [f"{prefix}{s}" for s in seeds])
    frames = [d[["date", "ticker", "rv"]].assign(f=d[f"{prefix}{s}"].to_numpy(float)) for s in seeds]
    return clip(frames), [(rel, got, sha)]
