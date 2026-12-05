"""Ячейки сверки IRAO новой версии: ячейки ступеней Т18гп12 (`st14_cell`) с исключением задетых пар из обучения.

`st14_cell.tune_cell` / `final_cell` берут окна, опору, пол и границы v0 из `st14_cell._setup`; здесь `_setup` на время вызова (`patched`, с возвратом прежней функции в `finally`) заменён
версией, которая для имён st21 после `windows.split` убирает задетые пары из масок обучения (`st13_excl.train_masks`: tune_train и final_train; валидация и прогноз не меняются) и
считает опору, пол, границы v0 и fallback на сокращённых масках. Остальной код — тот же, поэтому при пустом списке ячейка побитно совпадает с T18gp12_5 / T12_18gp12. В отличие от
`st13_cell` подмена не остаётся в модуле после импорта: общий реестр функций пакета не меняется.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from . import st14_cell as C
from .consts import CELLS
from .st6_pick import pick_multi
from .st7_cell import load_per_year
from .st12_cell import _prep
from .st13_excl import pairs_of, train_masks
from .st14_har import bounds_of
from .st21_stages import ST21, cols_for

_ORIG = C._setup


def _setup21(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> SimpleNamespace:
    if stage not in ST21:
        return _ORIG(panel, stage, ticker, h, year, all_cols, root)
    sp = ST21[stage]
    df, rv, y, m = _prep(panel, ticker, h, year)
    m = train_masks(df, h, m, pairs_of(sp["excl"]))
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    if not (tr.any() and fin.any()):
        raise ValueError(f"после исключения нет обучающих строк: {ticker} h{h} Y{year}")
    bd_tr, bd_fin = bounds_of(df[tr]), bounds_of(df[fin])
    return SimpleNamespace(sp=sp, cols=cols_for(stage, h, year, all_cols, root), df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te, bd=(bd_tr, bd_fin),
                           btr=C._base(df, y, tr, sp["var"], bd_tr), bfin=C._base(df, y, fin, sp["var"], bd_fin))


@contextmanager
def patched():
    """На время блока `st14_cell._setup` знает ступени st21; после блока (и при ошибке) — прежняя функция."""
    prev = C._setup
    C._setup = _setup21
    try:
        yield
    finally:
        C._setup = prev


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None, root=CELLS):
    with patched():
        return C.tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs, _test_ns, root)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1, _test: bool = False, root=CELLS):
    with patched():
        return C.final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test, root)


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени st21: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника якорей 2017…Y (равные веса годов)."""
    sp = ST21[stage]
    if sp["kind"] == "tune":
        out, meta, res = tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs, None, root)
        return out, {**meta, "excl": sp["excl"]}, res
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test, root)
    return out, {**meta, "excl": sp["excl"], "qlike_val_mean_years": q, "anchors": sorted(per_year),
                 "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
