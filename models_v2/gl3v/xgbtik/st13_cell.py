"""Ячейки сверки X-017: ячейки ступени T17o (`st12_cell`) с исключением задетых пар из обучения.

`st12_cell.tune_cell` / `final_cell` берут окна и опору из `st12_cell._setup`; здесь `_setup` заменён (один раз на процесс) версией, которая для имён st13 после `windows.split`
убирает задетые пары из масок обучения (`st13_excl.train_masks`: tune_train и final_train; валидация и прогноз не меняются) и оценивает опору на сокращённых масках. Остальной код — тот же
байт в байт, поэтому при пустом списке ячейка побитно совпадает с T17o_5 / T12_17o. Что обучается на сокращённых масках: МНК опоры, среднее ln RV замены опоры, деревья настройки
и итоговые, s² обучающей части (`_final` берёт строки маски fin). Имена, которых нет в ST13, идут прежней функцией.
"""
from __future__ import annotations

from types import SimpleNamespace

from . import st12_cell as C
from .consts import CELLS
from .st6_pick import pick_multi
from .st7_cell import load_per_year
from .st12_stages import cols_of
from .st13_excl import pairs_of, train_masks
from .st13_stages import ST13

_ORIG = getattr(C._setup, "_orig", C._setup)


def _setup13(panel, stage: str, ticker: str, h: int, year: int, all_cols: list) -> SimpleNamespace:
    if stage not in ST13:
        return _ORIG(panel, stage, ticker, h, year, all_cols)
    sp = ST13[stage]
    df, rv, y, m = C._prep(panel, ticker, h, year)
    m = train_masks(df, h, m, pairs_of(sp["excl"]))
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    if not (tr.any() and fin.any()):
        raise ValueError(f"после исключения нет обучающих строк: {ticker} h{h} Y{year}")
    return SimpleNamespace(sp=sp, cols=cols_of(all_cols), df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te,
                           btr=C._base(df, y, tr, sp["var"]), bfin=C._base(df, y, fin, sp["var"]))


if not getattr(C._setup, "_st13", False):
    _setup13._st13, _setup13._orig = True, _ORIG
    C._setup = _setup13


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени st13: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника якорей 2017…Y (равные веса годов)."""
    sp = ST13[stage]
    if sp["kind"] == "tune":
        out, meta, res = C.tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs)
        return out, {**meta, "excl": sp["excl"]}, res
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = C.final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test)
    return out, {**meta, "excl": sp["excl"], "qlike_val_mean_years": q, "anchors": sorted(per_year),
                 "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
