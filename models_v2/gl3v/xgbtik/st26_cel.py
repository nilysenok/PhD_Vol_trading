"""Лист К8-Л2: цель строк конца декабря 2025 (дата прогноза ≤ 30.12.2025, цель закрывается в январе 2026) из панели проекта.

Матрица пакета (`matrica_234.parquet`) кончается 30.12.2025: у последних h строк бумаги `y{h}` и `tp{h}` пусты, ячейки их не прогнозируют (`cell.run_cell` берёт `y{h}` не пусто).
Здесь цель этих строк берётся из панели `common.data.load("full")` (срез 27.02.2026 — до отложенной выборки) тем же расчётом, что в матрице (`data._add_targets`: rv дня t+h по
строкам бумаги). Использованы только строки панели с датой не позже `LIMIT` (03.02.2026); дат позже 27.02.2026 панель не содержит. Файлы матрицы и ячеек не меняются.

  python3 -m models_v2.gl3v.xgbtik.st26_cel --proverka    # гейт G1: побитно на уже имеющихся целях, 17 / 85 / 374 новых строк, сверка rv с рядами K14
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from .consts import HORIZONS, MATRIX

LIMIT = pd.Timestamp("2026-02-03")  # цель позже этой даты не читается (дата панели ≤ 27.02.2026 и так)
EXPECT_NEW = {1: 17, 5: 85, 22: 374}  # столько строк у чтения Б снимает HAR-J (ITOG2/ZAPISKA_CHATAM.md)


def panel_targets() -> pd.DataFrame:
    """Цели панели full (`ticker, date, rv, y{h}, tp{h}`), строки с датой цели позже `LIMIT` — как пустые."""
    p = data.load("full")
    out = p[["ticker", "date", "rv"] + [f"{k}{h}" for h in HORIZONS for k in ("y", "tp")]].copy()
    for h in HORIZONS:
        late = out[f"tp{h}"] > LIMIT
        out.loc[late, [f"y{h}", f"tp{h}"]] = np.nan
    return out


def extend(matrix: pd.DataFrame, targ: pd.DataFrame) -> pd.DataFrame:
    """Матрица с целями из панели в пустых `y{h}`, `tp{h}`: заполняются только пустые ячейки; уже заданные должны совпасть побитно (иначе ValueError)."""
    key = ["ticker", "date"]
    t = targ.set_index(key)
    m = matrix.copy()
    idx = pd.MultiIndex.from_frame(m[key])
    for h in HORIZONS:
        for k in ("y", "tp"):
            col, new = f"{k}{h}", t[f"{k}{h}"].reindex(idx).to_numpy()
            have = m[col].notna().to_numpy()
            if not np.array_equal(m.loc[have, col].to_numpy(), new[have]):
                raise ValueError(f"{col}: цели матрицы и панели расходятся")
            m[col] = np.where(have, m[col].to_numpy(), new)
    return m


def new_rows(matrix: pd.DataFrame, ext: pd.DataFrame, h: int) -> pd.DataFrame:
    """Строки, у которых цель h есть только в панели: ticker, date, tp (дата цели), rv (rv цели)."""
    add = matrix[f"y{h}"].isna() & ext[f"y{h}"].notna()
    out = ext.loc[add, ["ticker", "date", f"tp{h}", f"y{h}"]]
    return out.rename(columns={f"tp{h}": "tp", f"y{h}": "rv"}).reset_index(drop=True)


def extended_matrix() -> tuple:
    """(матрица, расширенная матрица) — матрица читается из `consts.MATRIX`."""
    m = pd.read_parquet(MATRIX)
    return m, extend(m, panel_targets())


def check_vs_k14(new: pd.DataFrame, k14: pd.DataFrame, rtol: float = 1e-12) -> float:
    """Макс. относительное расхождение rv новых строк со столбцом `rv` ряда K14 по (бумага, дата прогноза); строки без пары или расхождение > rtol — ValueError."""
    m = new.merge(k14[["ticker", "date", "rv"]], on=["ticker", "date"], how="left", suffixes=("", "_k14"))
    if m["rv_k14"].isna().any():
        raise ValueError("новые строки не найдены в ряду K14")
    rel = float(np.max(np.abs(m["rv"] / m["rv_k14"] - 1.0)))
    if rel > rtol:
        raise ValueError(f"rv цели не совпадает с K14: {rel:.3e}")
    return rel


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proverka", action="store_true")
    ap.parse_args(argv)
    from .st26_metrika import K14_DIR, k14_file
    m, ext = extended_matrix()
    for h in HORIZONS:
        n = new_rows(m, ext, h)
        k14 = pd.read_parquet(K14_DIR / k14_file(h))
        rel = check_vs_k14(n, k14)
        print(f"h{h}: новых строк {len(n)} (ожидалось {EXPECT_NEW[h]}), даты цели до {n['tp'].max().date()}, rv совпал с K14 (макс. отн. {rel:.2e})")
        assert len(n) == EXPECT_NEW[h] and n["tp"].max() <= LIMIT
    print("G1: цели матрицы и панели совпали побитно на всех уже заданных строках")


if __name__ == "__main__":
    main()
