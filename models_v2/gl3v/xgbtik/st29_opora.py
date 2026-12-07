"""Круг 9, лист К9-Л2: опора по имени (k / g / m) и начальное приближение деревьев для связей q и c (карточка К9 п. 2–3).

Опора по имени: k → `st25_ryad.load_opora("p1", h)`; g, m → `st28_ryad.load_opora(variant, h)` (лист К9-Л1; те же столбцы `ticker, date, h, f, opora, repl, yakor, pravilo, n_par`).
`opora` = ln f — шкала base_margin. Начальное приближение строки (столбец `bm`):
  q — ln опоры (деревья reg:gamma: прогноз = опора · exp(сумма деревьев));
  c — ln опоры + c(бумага, год y строки), c = среднее (ln(RV цели + EPS) − ln опоры) по ВСЕМ строкам этой бумаги с опорой и целью, закрытой до 01.01.y (меньше `MIN_PAR` строк — c = 0).
Год y — год даты прогноза строки; c не зависит от ячейки (одна и та же у строки в любой ячейке) и от данных с датой цели не раньше 01.01.y.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st25_ryad
from .consts import EPS
from .store import sha_file

MIN_PAR = 100
OPORY = {"k": "p1", "g": "g", "m": "m"}


def _mod(name: str):
    if name == "k":
        return st25_ryad
    from . import st28_ryad  # лист К9-Л1; до его готовности работает только k
    return st28_ryad


def load_opora(name: str, h: int, root=None) -> pd.DataFrame:
    """Ряд опоры по имени (с проверкой sha256 загрузчиком листа); root — каталог рядов (тесты)."""
    f = _mod(name).load_opora
    return f(OPORY[name], h) if root is None else f(OPORY[name], h, root)


def file_sha(name: str, h: int, root=None) -> str:
    """sha256 файла ряда, сверенный с записанным рядом (`.sha256`); иначе ValueError."""
    m = _mod(name)
    kw = {} if root is None else {"root": root}
    path, sp = m.path(OPORY[name], h, **kw), m.sha_path(OPORY[name], h, **kw)
    have, want = sha_file(path), sp.read_text().split()[0]
    if have != want:
        raise ValueError(f"ряд опоры {name} h{h}: sha256 не равен записанному")
    return have


def year_shifts(date: pd.Series, tp: pd.Series, rv: pd.Series, opora: pd.Series) -> dict:
    """{год y: c} одной бумаги по строкам с опорой и целью, закрытой до 01.01.y; < MIN_PAR строк — 0.0."""
    d = (np.log(rv.to_numpy(dtype=float) + EPS) - opora.to_numpy(dtype=float))
    ok = (opora.notna() & rv.notna() & tp.notna()).to_numpy()
    tpn = tp.to_numpy()
    out = {}
    for y in sorted(set(date.dt.year)):
        m = ok & (tpn < np.datetime64(pd.Timestamp(year=y, month=1, day=1)))
        out[y] = float(np.mean(d[m])) if int(m.sum()) >= MIN_PAR else 0.0
    return out


def shift_column(df: pd.DataFrame, h: int) -> np.ndarray:
    """c строки (бумага, год даты прогноза) по всей панели `df` (столбцы ticker, date, tp{h}, y{h}, opora); порядок — как в df."""
    c = np.zeros(len(df))
    for t, g in df.groupby("ticker", sort=False):
        ys = year_shifts(g["date"], g[f"tp{h}"], g[f"y{h}"], g["opora"])
        c[df.index.get_indexer(g.index)] = g["date"].dt.year.map(ys).to_numpy(dtype=float)
    return c


def prepare(panel: pd.DataFrame, comps: pd.DataFrame, name: str, link: str, h: int, root=None) -> pd.DataFrame:
    """Панель + компоненты + `opora` (ряд name, h) + `cshift` + `bm` (q: opora; c: opora + c); нет пары в ряду или дубль — ValueError. Порядок строк — как в панели."""
    if link not in ("q", "c"):
        raise ValueError(f"связь {link!r}: q | c")
    op = load_opora(name, h, root)
    if op.duplicated(["ticker", "date"]).any():
        raise ValueError("дубли ключа в ряду опоры")
    df = panel.join(comps).merge(op[["ticker", "date", "opora"]], on=["ticker", "date"], how="left", indicator=True)
    if (df.pop("_merge") != "both").any():
        raise ValueError("строки панели без пары в ряду опоры")
    df["cshift"] = shift_column(df, h) if link == "c" else 0.0
    df["bm"] = df["opora"] + df["cshift"]
    return df
