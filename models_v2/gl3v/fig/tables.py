"""Чтение сводок М17 и выбор рядов для рисунков. Только чтение; значения берутся из таблиц при запуске."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..common.data import ROOT, TICKERS
from . import spec

M17_DIR = ROOT / "docs/otchety/gl3v/M17"
TAB_DIR = ROOT / "docs/otchety/gl3v/TAB"
ALL_COLS = ("model", "h", "window", "status", "n_rows", "n_tickers", "M17", "D1")
YEAR_COLS = ("model", "h", "year", "n_rows", "n_tickers", "M17", "pooled_year")
OK = "ок"


class NoSeries(Exception):
    """Ряда нет в сводке или он негоден: сообщение — причина."""


@dataclass(frozen=True)
class Tables:
    all: pd.DataFrame
    year: pd.DataFrame
    figser: pd.DataFrame  # TAB_FIG_SERIES.csv: ряды рисунков диссертации против сохранённых
    shas: dict  # имя файла -> sha256 байтов


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _need(df: pd.DataFrame, cols: tuple, name: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise NoSeries(f"{name}: нет столбцов {miss}")


def load(m17_dir: Path = M17_DIR, tab_dir: Path = TAB_DIR) -> Tables:
    paths = {"M17_ALL.csv": m17_dir / "M17_ALL.csv", "M17_YEAR.csv": m17_dir / "M17_YEAR.csv",
             "TAB_FIG_SERIES.csv": tab_dir / "TAB_FIG_SERIES.csv"}
    for name, p in paths.items():
        if not p.exists():
            raise NoSeries(f"нет файла {name}: {p}")
    a, y, f = (pd.read_csv(paths[n]) for n in paths)
    _need(a, ALL_COLS, "M17_ALL.csv")
    _need(y, YEAR_COLS, "M17_YEAR.csv")
    return Tables(a, y, f, {n: _sha(p) for n, p in paths.items()})


def _check_row(r: pd.Series, key: str, what: str) -> None:
    if int(r["n_tickers"]) != len(TICKERS):
        raise NoSeries(f"{key} {what}: бумаг {int(r['n_tickers'])} вместо {len(TICKERS)}")


def window_row(t: Tables, key: str, h: int, window: str) -> pd.Series:
    """Строка M17_ALL.csv ряда `key` на окне `window` и горизонте h; строго одна, статус «ок», 17 бумаг."""
    a = t.all
    r = a[(a["model"] == key) & (a["h"] == h) & (a["window"] == window)]
    if len(r) != 1:
        raise NoSeries(f"{key} h={h} {window}: строк {len(r)} вместо одной")
    r = r.iloc[0]
    if r["status"] != OK:
        raise NoSeries(f"{key} h={h} {window}: статус «{r['status']}»")
    _check_row(r, key, f"h={h} {window}")
    return r


def year_rows(t: Tables, key: str, h: int, years: tuple) -> dict:
    """Строки M17_YEAR.csv ряда `key`, горизонта h по годам из `years`; годы подряд с первого, без дыр, ровно по одной строке."""
    y = t.year
    s = y[(y["model"] == key) & (y["h"] == h) & (y["year"].isin(years))]
    if s.empty:
        raise NoSeries(f"{key} h={h}: нет строк по годам")
    if s["year"].duplicated().any():
        raise NoSeries(f"{key} h={h}: год повторён")
    have = sorted(int(v) for v in s["year"])
    if have != list(range(have[0], have[-1] + 1)):
        raise NoSeries(f"{key} h={h}: дыра в годах {have}")
    out = {}
    for _, r in s.iterrows():
        _check_row(r, key, f"h={h} {int(r['year'])}")
        out[int(r["year"])] = r
    return out


def pick(t: Tables, model: str, getter) -> tuple:
    """Первый ключ из `spec.NOW[model]`, для которого `getter(ключ)` даёт ряд; ни одного — отказ с причинами."""
    why = []
    for key in spec.NOW[model]:
        try:
            return key, getter(key)
        except NoSeries as e:
            why.append(str(e))
    raise NoSeries(f"{model}: нет годного ряда: " + "; ".join(why))
