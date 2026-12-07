"""Ячейки К10-Л2: прежний код ячеек круга 9 (`st29_cell`, `st29_group`) со связью "l" (круг 8) плюс одно новое правило — ЯКОРЬ БЕЗ ОБУЧАЮЩИХ СТРОК У ВСЕХ БУМАГ.

У опор с графиком k (дата пары ≤ 31.12.(y−2)) опоры нет у строк 2015 года (на 2015 приходится «net»: порог 100 пар, «раннего старта» в рядах К10-Л1 нет), а строки обучения модели настройки якоря 2017 — это 2015 год:
обучающих строк настройки нет ни у одной из 17 бумаг. Карточка К10 п. 3: «ячейка своей бумаги без обучающих строк настройки = опора без деревьев» — работает и у `st29_cell` (своя бумага).
Дополнено (умолчание, записано в журнале): (1) общие деревья якоря, у которого пул настройки пуст (у всех бумаг нет обучающих строк), — опора без деревьев (`no_train`), как у своей бумаги;
(2) якорь, у которого кривых нет ни у одной бумаги (`no_train` у всех), в общий выбор точки `pick_multi` не входит (`st6_pick.pick_multi` на пустой год падает: «нет кривых года»); якоря с кривыми — как прежде.
"""
from __future__ import annotations

from contextlib import contextmanager

from . import st29_cell as C, st29_group as G
from .consts import CELLS
from .st32_stages import ST32


@contextmanager
def skip_empty_years():
    """На время вызова `load_per_year` (модули ячеек и групп круга 9) отдаёт только якоря, у которых есть кривые; затем восстанавливает."""
    orig_c, orig_g = C.load_per_year, G.load_per_year

    def usable(*a, **k):
        return {y: v for y, v in orig_c(*a, **k).items() if v["curves"]}

    C.load_per_year = G.load_per_year = usable
    try:
        yield
    finally:
        C.load_per_year, G.load_per_year = orig_c, orig_g


def own_cell(full, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Ячейка ступени своей бумаги (zero / tune / multi): (строки прогноза, мета, остатки валидации); общий выбор точки — по якорям с кривыми."""
    with skip_empty_years():
        return C.own_cell(full, stage, ticker, h, year, all_cols, grid, n_jobs, root, _test)


def run_group(full, cs: dict, stage: str, h: int, year: int, t5: list, outs: list, n_jobs: int = 1, root=CELLS, _test: bool = False) -> dict:
    """Общие деревья 17 бумаг (gtune / gmulti): пул настройки пуст — опора без деревьев у каждой бумаги выхода; иначе `st29_group.run_group` с якорями, у которых есть кривые."""
    if ST32[stage]["kind"] not in ("gtune", "gmulti"):
        raise ValueError(f"{stage}: не ступень общих деревьев")
    if not any(c.tr.any() for c in cs.values()):
        cols = next(iter(cs.values())).cols
        return {t: C.zero_cell(full, stage, t, h, year, n_jobs, True, cols) for t in outs}
    with skip_empty_years():
        return G.run_group(cs, stage, h, year, t5, outs, n_jobs, root, _test)
