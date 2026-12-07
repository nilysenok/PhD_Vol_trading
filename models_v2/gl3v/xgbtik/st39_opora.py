"""Лист ИТ-Л3: ряд опоры `lxc62g` на расширенной панели (`st39_data.extended_panel`) — тем же кодом `st34_engine.forecast`, что прежний ряд; якорь 2026 — пары с целью до 01.01.2026 (`st31_reg.train_mask`).

Ряд кладётся в `period2/opora_lxc62g_h{h}.parquet` + `.sha256` (имена и столбцы — как у прежних: `st34_ryad.load_opora(variant, h, root=P2)`). Прежние строки (по ключу бумага, дата) обязаны совпасть с
прежним рядом побитно во всех столбцах (`compare`): регрессия якоря y оценена по парам с целью до 01.01.y, строки конца декабря 2025 с целями января 2026 в обучение не входят.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st31_reg as G, st34_engine as E, st34_ryad as R34
from .consts import HORIZONS
from .st39_data import KEYS, P2
from .store import sha_file

NAME = "lxc62g"
COLS = ["f", "opora", "repl", "yakor", "pravilo", "n_par", "h"]


def build(panel: pd.DataFrame, h: int, pr=None) -> pd.DataFrame:
    """Ряд опоры на все строки панели (порядок строк — как у панели)."""
    return E.forecast(panel, NAME, h, pr)[0]


def compare(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """{old: строк, same: совпало побитно во всех столбцах, new_rows: строк без пары в old, new_with: из них с опорой}; строка old, которой нет в new, — ValueError."""
    m = old.merge(new, on=KEYS, how="left", suffixes=("", "_n"), indicator=True)
    if (m["_merge"] != "both").any():
        raise ValueError("строки прежнего ряда опоры отсутствуют в новом")
    ok = np.ones(len(m), bool)
    for c in COLS:
        a, b = m[c].to_numpy(), m[c + "_n"].to_numpy()
        ok &= (a == b) | (pd.isna(m[c]).to_numpy() & pd.isna(m[c + "_n"]).to_numpy())
    add = new.merge(old[KEYS], on=KEYS, how="left", indicator=True)
    add = add[add["_merge"] == "left_only"]
    return {"old": len(old), "same": int(ok.sum()), "new_rows": len(add), "new_with": int(add["f"].notna().sum())}


def write_all(panel: pd.DataFrame, root=P2) -> list:
    """Пишет три ряда (h = 1, 5, 22) и их sha256; возвращает [(h, строк, sha)]."""
    root.mkdir(parents=True, exist_ok=True)
    pr, out = G.prep(panel), []
    for h in HORIZONS:
        fr = build(panel, h, pr)
        f = R34.R31.path(NAME, h, root)
        fr.to_parquet(f, index=False)
        s = sha_file(f)
        R34.R31.sha_path(NAME, h, root).write_text(f"{s}  {f.name}\n")
        out.append((h, len(fr), s))
    return out


def load(h: int, root=P2) -> pd.DataFrame:
    """Ряд из `period2/` с проверкой sha256 (`st34_ryad.load_opora`)."""
    return R34.load_opora(NAME, h, root)
