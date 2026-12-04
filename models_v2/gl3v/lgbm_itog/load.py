"""Чтение сохранённых рядов версий LightGBM (лист В1-ITOG). Только чтение; обучения нет.

Корень данных: `--data-root` / переменная `LGBM_ITOG_DATA_ROOT`. Если файла ряда нет в корне этой копии, а ряды лежат в другой
копии (ветка gl3-v), корень указывается явно. Читаются функции `t2019.calc` (`fix_frames`: файлы по окнам манифеста, КЛ по закрытым
парам) и `common.evalq`; формулы не дублируются. Строки с датой ≥ 2026-03-02 в расчёт не берутся (отложенная выборка);
full = годы даты 2017–2025.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from ..common import evalq, m17_extra
from ..t2019 import calc as t19calc, spec as t19spec

REPO = Path(__file__).resolve().parents[3]
ENV = "LGBM_ITOG_DATA_ROOT"
FIRST, LAST = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-12-31")
FORBIDDEN_FROM = pd.Timestamp("2026-03-02")
FIX_DIR = REPO / "docs/otchety/gl3v/FIX"


def data_root(arg: str | None = None) -> Path:
    """Корень данных: аргумент, затем переменная окружения, затем корень этой копии."""
    return Path(arg or os.environ.get(ENV) or REPO).resolve()


@contextlib.contextmanager
def use_root(root: Path):
    """На время чтения `t2019.spec.ROOT` указывает на корень данных (`fix_frames` строит пути от него); значение возвращается."""
    old = t19spec.ROOT
    t19spec.ROOT = Path(root)
    try:
        yield
    finally:
        t19spec.ROOT = old


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fix_entry(h: int, series_id: str, kl: str) -> dict:
    """Единственная версия манифеста `FIX_h<h>.json` с данным id ряда и КЛ; иначе ошибка."""
    d = json.loads((FIX_DIR / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    got = [v for v in d["versions"] if v["series_id"] == series_id and v["kl"] == kl]
    if len(got) != 1:
        raise ValueError(f"FIX_h{h}: версий {series_id}/{kl} — {len(got)}, нужна одна")
    return got[0]


def clip(frames: list) -> list:
    """Годы 2017–2025 по дате; всё позже 31.12.2025 и до 2017 отбрасывается (2016 — прогрев)."""
    return [f[(f["date"] >= FIRST) & (f["date"] <= LAST)].reset_index(drop=True) for f in frames]


def manifest_files(v: dict) -> list:
    """Файлы ряда версии: ключи `series` и файлы окон `files_by_window` (относительные пути)."""
    fs = set(v["series"])
    for grp in (v.get("files_by_window") or {}).get("full", []):
        fs |= set(grp)
    return sorted(fs)


def load_fix(v: dict, root: Path) -> tuple[list, list]:
    """(кадры по зёрнам, [(путь, sha файла, sha манифеста или None)]) для версии манифеста FIX."""
    with use_root(root):
        frames = t19calc.fix_frames(list(v["series"]), v["kl"], v["h"], v.get("files_by_window"))
    files = [(p, sha256(Path(root) / p), v["series"].get(p)) for p in manifest_files(v)]
    for f in frames:
        f["date"] = pd.to_datetime(f["date"])
    return clip(frames), files


def load_printed(rel: str, root: Path) -> tuple[list, list]:
    """Печатный ряд диссертации (date, ticker, rv_actual, rv_pred): строки ≥ 2026-03-02 не загружаются (фильтр чтения)."""
    p = Path(root) / rel
    d = pd.read_parquet(p, filters=[("date", "<", FORBIDDEN_FROM)])
    d["date"] = pd.to_datetime(d["date"])
    return clip([evalq.from_saved(d)]), [(rel, sha256(p), None)]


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


def build_L(frames: list) -> pd.DataFrame:
    """Таблица потерь на общих строках (`evalq.align`, среднее потерь по зёрнам — как `t2019.calc.losses`)."""
    return t19calc.losses(frames)


def dev_part(L: pd.DataFrame, h: int) -> pd.DataFrame:
    """Строгое окно dev (t⁺ ≤ 31.12.2021): `m17_extra.strict` (панель dev, даты ≤ 2021-12-31)."""
    return m17_extra.strict(L, h)
