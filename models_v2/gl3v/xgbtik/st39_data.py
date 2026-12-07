"""Лист ИТ-Л3 (блок X-026, после взятия целей): второй период 2017 — 03.02.2026. Данные: расширенная матрица и панель опоры с датами прогноза января 2026 (дата цели не позже `LIMIT`).

Матрица пакета (`matrica_234.parquet`) кончается 30.12.2025 (`consts.LAST_DATE`: строки позже при сборке не материализуются). Здесь та же сборка (`snimok.build_panel`: 23 собственных признака из features_all, 211 внешних из
features_pit_v3, цели y{h} = RV дня t+h в строках бумаги, tp{h} — его дата) с отсечкой `LIMIT` = 03.02.2026 по дате ПРОГНОЗА (дата цели позже даты прогноза — строки позже отсечки нет, значит и цели не позже отсечки).
Отсечка 27.02.2026 панели проекта (`common.data.CUT["full"]`) здесь строже вдвое: в память для расчёта попадают только строки с датой не позже 03.02.2026; отложенная выборка 02.03–10.11.2026 не читается.
Прежний `consts.MATRIX` и прежние ряды не меняются: новое — в `period2/`. Прежние строки (дата прогноза ≤ 31.12.2025) обязаны остаться побитно прежними, кроме целей, которых в старой матрице не было (последние h строк бумаги).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st26_cel, st25_ryad as R25
from .consts import CELLS, DIR, HORIZONS, MATRIX
from .store import sha_file

LIMIT = pd.Timestamp("2026-02-03")  # цель позже этой даты не читается и не считается (конец основной панели)
P2 = DIR / "period2"
P2_CELLS = P2 / "cells"  # рядом — P2/ostatki, P2/gains (`st6_stages.side`: каталог рядом с cells)
MATRIX_P2 = P2 / "matrica_234_period2.parquet"
KEYS = ["ticker", "date"]
TARGET_COLS = [f"{k}{h}" for h in HORIZONS for k in ("y", "tp")]


def cut(df: pd.DataFrame, limit: pd.Timestamp = LIMIT) -> pd.DataFrame:
    """Строки с датой прогноза не позже `limit`; цель (y{h}) и её дата (tp{h}) позже `limit` — пусты. Порядок и индекс — 0…n−1 в прежнем порядке."""
    out = df[df["date"] <= limit].copy()
    for h in HORIZONS:
        late = (out[f"tp{h}"] > limit).to_numpy()
        out.loc[late, [f"y{h}", f"tp{h}"]] = np.nan
    return out.reset_index(drop=True)


def assert_limit(df: pd.DataFrame, limit: pd.Timestamp = LIMIT) -> None:
    """Гейт «будущее не в расчёте»: ни дата прогноза, ни одна заданная дата цели не позже `limit`, цель без даты цели невозможна (и наоборот); иначе ValueError."""
    if df["date"].max() > limit:
        raise ValueError(f"дата прогноза {df['date'].max().date()} позже {limit.date()}")
    for h in HORIZONS:
        tp = df[f"tp{h}"]
        if tp.notna().any() and tp.max() > limit:
            raise ValueError(f"h{h}: дата цели {tp.max().date()} позже {limit.date()}")
        if not np.array_equal(tp.notna().to_numpy(), df[f"y{h}"].notna().to_numpy()):
            raise ValueError(f"h{h}: цель и дата цели заданы не на одних строках")


def build_matrix(limit: pd.Timestamp = LIMIT) -> pd.DataFrame:
    """Расширенная матрица (тот же код сборки, что у `matrica_234.parquet`) с датами прогноза не позже `limit`."""
    from models_v2.gl3v.common import data
    from . import snimok
    df = cut(snimok.build_panel(data.FEATURES_DISS, data.FEATURES_PIT_V3, limit, data.feature_cols(), data.OWN_FEATURES), limit)
    assert_limit(df, limit)
    return df


def compare_old(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Расширение не меняет прежнего: по (бумага, дата) каждая строка `old` есть в `new`; все столбцы `old` равны побитно, кроме пустых целей `old` (там `new` может быть заполнен).
    Возвращает {"old": число строк old, "same": число строк, совпавших во всех столбцах, "added": {h: сколько пустых целей old заполнено в new}, "new_rows": строк new без пары в old}."""
    m = old.merge(new, on=KEYS, how="left", suffixes=("", "_n"), indicator=True)
    if (m["_merge"] != "both").any():
        raise ValueError(f"{int((m['_merge'] != 'both').sum())} строк старой матрицы нет в расширенной")
    ok = np.ones(len(m), bool)
    added = {}
    for c in [c for c in old.columns if c not in KEYS]:
        a, b = m[c].to_numpy(), m[c + "_n"].to_numpy()
        eq = (a == b) | (pd.isna(m[c]).to_numpy() & pd.isna(m[c + "_n"]).to_numpy())
        if c in TARGET_COLS:
            empty = pd.isna(m[c]).to_numpy()
            if c.startswith("y"):
                added[int(c[1:])] = int((empty & pd.notna(m[c + "_n"]).to_numpy()).sum())
            eq = eq | empty
        ok &= eq
    return {"old": len(old), "same": int(ok.sum()), "added": added, "new_rows": len(new) - len(old)}


def check_against_st26(new: pd.DataFrame, old: pd.DataFrame) -> bool:
    """Цели старых строк в расширенной матрице = цели `st26_cel.extend(old, панель)` (тот же расчёт на панели проекта) побитно по y{h}, tp{h}."""
    ext = st26_cel.extend(old, st26_cel.panel_targets())
    m = ext[KEYS + [f"{k}{h}" for h in HORIZONS for k in ("y", "tp")]].merge(new, on=KEYS, how="left", suffixes=("", "_n"))
    return all(np.array_equal(m[c].to_numpy(), m[c + "_n"].to_numpy(), equal_nan=True) for c in m.columns if c + "_n" in m.columns)


def extended_panel(limit: pd.Timestamp = LIMIT) -> pd.DataFrame:
    """Панель опоры (столбцы `st25_ryad.COLS` и цели) из `common.data.load("full", "diss")` с датами прогноза не позже `limit`; цели позже `limit` — пусты; порядок — по (бумага, дата), индекс 0…n−1."""
    from models_v2.gl3v.common import data
    p = data.load("full", "diss")
    p = cut(p[p["date"] <= limit][R25.COLS + [f"{k}{h}" for k in ("y", "tp") for h in HORIZONS]].copy(), limit)
    assert_limit(p, limit)
    if not p.sort_values(KEYS, kind="stable").index.equals(p.index):
        raise ValueError("панель не отсортирована по (бумага, дата)")
    return p


def matrix_sha() -> str:
    return sha_file(MATRIX_P2)


def untouched() -> dict:
    """sha256 прежних файлов пакета, которые лист не меняет (до / после работы)."""
    return {"matrica_234": sha_file(MATRIX), "cells_dir_exists": CELLS.exists()}
