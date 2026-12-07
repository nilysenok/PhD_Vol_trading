"""Лист К8-Л2: прогноз строк конца декабря 2025 (цель — в январе 2026) для уже посчитанных ступеней: пересчёт ячейки якоря 2025 на расширенной матрице.

Файлы ячеек этих строк не содержат: матрица кончается 30.12.2025, `y{h}` последних h строк бумаги пуст, `cell.run_cell` и наследники берут только строки с целью. Модель якоря 2025 обучается на
строках с целью, закрытой до 01.01.2025, поэтому цели января 2026 на неё не влияют: расширенная матрица (`st26_cel.extended_matrix`) даёт тот же расчёт, что в файлах ячеек, плюс прогноз новых строк.
Вызываются прежние функции ячеек без изменений (`st14_cell.run_stage_cell` — T12_18gp12 и T18gp_0; `st15_cell.u_cell` — T19u25; `st20_cell.run_group` — T12_20v100); числа точки, n, сетка — из файлов
ячеек якорей 2017–2025 как в боевом пути. В файлы ячеек и реестры ничего не пишется. Гейт G5: строки, уже бывшие в файле ячейки, совпадают побитно (ticker, date, tdate, rv, y, yhat, s2_tr, s2_val).

  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st26_stroki --proverka
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import grid as G, ocenka, st26_cel
from .consts import CELLS
from .st2_stages import SETKA_T5

YEAR = 2025
KEYS = ("ticker", "date")
VALUE_COLS = ("tdate", "rv", "y", "yhat", "s2_tr", "s2_val")
PAIRS = (("T12_18gp12", 1), ("T18gp_0", 1), ("T12_20v100", 5), ("T12_20v100", 22), ("T19u25", 22), ("T18gp_0", 5), ("T18gp_0", 22))  # ступени и h старой опоры (справка T18gp_0 — в формах версии)


def _year_rows(stage: str, h: int, ext: pd.DataFrame, comps: pd.DataFrame, cols: list, root=CELLS) -> pd.DataFrame:
    """Все строки прогноза года YEAR (17 бумаг) ступени и h, посчитанные на матрице `ext`."""
    from . import st14_cell, st15_cell, st20_cell
    tickers, parts = list(data.TICKERS), []
    if stage == "T12_20v100":
        cs = st20_cell.setup_all(ext, comps, h, YEAR, cols, tickers, root)
        res = st20_cell.run_group(cs, stage, h, YEAR, G.read_setka(SETKA_T5), tickers, 1, root)
        return pd.concat([r[0] for r in res.values()], ignore_index=True)
    for t in tickers:
        if stage == "T19u25":
            parts.append(st15_cell.u_cell(ext, stage, t, h, YEAR, cols, root)[0])
        else:
            parts.append(st14_cell.run_stage_cell(ext, stage, t, h, YEAR, cols, G.read_setka(SETKA_T5), 1, root)[0])
    return pd.concat(parts, ignore_index=True)


def compare_old(new: pd.DataFrame, old: pd.DataFrame) -> tuple:
    """(число общих строк, побитно ли совпали значения общих строк, число строк файла без пары в пересчёте); общие — по (ticker, date)."""
    m = old.merge(new, on=list(KEYS), how="left", suffixes=("", "_n"), indicator=True)
    both = m[m["_merge"] == "both"]
    same = all(np.array_equal(both[c].to_numpy(), both[c + "_n"].to_numpy(), equal_nan=True) for c in VALUE_COLS)
    return len(both), bool(same), int((m["_merge"] != "both").sum())


def extra_rows(stage: str, h: int, ext: pd.DataFrame, comps: pd.DataFrame, cols: list, root=CELLS) -> tuple:
    """(строки только пересчёта — конец декабря 2025, число общих строк, совпали ли общие побитно)."""
    new = _year_rows(stage, h, ext, comps, cols, root)
    old = ocenka.read_stage(stage, h, (YEAR,), None, root)
    n, same, lost = compare_old(new, old)
    if lost:
        raise ValueError(f"{stage} h{h}: {lost} строк файла ячейки не воспроизведены пересчётом")
    key = old[list(KEYS)].drop_duplicates()
    extra = new.merge(key, on=list(KEYS), how="left", indicator=True)
    extra = extra[extra["_merge"] == "left_only"].drop(columns="_merge")
    return extra.reset_index(drop=True), n, same


def build_all(pairs=PAIRS, log=print, root=CELLS) -> dict:
    """{(ступень, h): extra-строки}; ValueError, если общие строки не совпали побитно. Регистрация ступеней процесса — на вызывающем (`sravn_data.register_all`)."""
    from .st12_har import components
    m, ext = st26_cel.extended_matrix()
    comps, cols, out = components(ext), data.feature_cols(), {}
    for st, h in pairs:
        t0 = time.time()
        ex, n, same = extra_rows(st, h, ext, comps, cols, root)
        log(f"{st} h{h}: общих строк {n}, побитно {'да' if same else 'НЕТ'}; новых строк {len(ex)}; {time.time() - t0:.0f} с")
        if not same:
            raise ValueError(f"{st} h{h}: пересчёт не воспроизвёл файл ячейки побитно")
        out[(st, h)] = ex
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proverka", action="store_true")
    ap.parse_args(argv)
    from . import sravn_data
    sravn_data.register_all()
    res = build_all()
    for (st, h), ex in res.items():
        need = st26_cel.EXPECT_NEW[h]
        print(f"{st} h{h}: новых строк {len(ex)} (ожидалось {need}); даты прогноза {ex['date'].min().date()}…{ex['date'].max().date()}; цель до {ex['tdate'].max().date()}")
        assert len(ex) == need and ex["tdate"].max() <= st26_cel.LIMIT


if __name__ == "__main__":
    main()
