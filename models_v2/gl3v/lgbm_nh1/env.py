"""Среда реальных данных листа: входы `lgbm_h1g.env.Env` (панель, признаки, бары с предикатом даты) + опора. Предел дат блока 2026-02-03 — отказ в коде.

dev: date ≤ 2021-12-31. full: предикат при чтении date < 2026-02-04 (у `lgbm_h1g` граница 2026-03-02 — здесь уже; бары — тем же прокладочным приёмом, граница восстанавливается).
Тест 2019: входы `lgbm_t19.h1.prepare` (до 2019-12-30, цель строк 2019 года ≤ 2020-02-10), опора — `support.read_t19`.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1f import access
from models_v2.gl3v.lgbm_h1g import spec as g_spec
from models_v2.gl3v.lgbm_h1g.env import Env as G
from models_v2.gl3v.lgbm_nh1 import spec, support

UNTIL = {"dev": access.limit_of("dev"), "full": spec.LIMIT + pd.Timedelta(days=1)}


@contextlib.contextmanager
def _bars_until(scope: str):
    old = dict(g_spec.BAR_CUT)
    if scope == "full":  # dev — граница прежнего кода (бары begin < 2021-12-31), не меняется: ряд обязан совпасть побитно
        g_spec.BAR_CUT["full"] = UNTIL["full"]
    try:
        yield
    finally:
        g_spec.BAR_CUT.clear()
        g_spec.BAR_CUT.update(old)


class Env(G):
    def inputs(self, c):
        with _bars_until(self.scope), _limit(self.scope):
            inp, F = super().inputs(c)
        pr = inp[0]
        if max(pr["date"].max(), pr["tp"].max()) > spec.LIMIT:
            raise RuntimeError("в панели есть даты позже 2026-02-03")
        return inp, F

    def support(self, pr: pd.DataFrame, h: int = 1) -> pd.DataFrame:
        """Опора на строках пар (общий файл), только строки с датой до границы чтения."""
        return support.align(pr, support.read(spec.OPORA / f"OPORA_h{h}.parquet", UNTIL[self.scope]))


@contextlib.contextmanager
def _limit(scope: str):
    """Граница предиката чтения панели full — 2026-02-04 (а не 2026-03-02 прежних ворот)."""
    old = access.limit_of
    access.limit_of = lambda s: UNTIL[s]
    try:
        yield
    finally:
        access.limit_of = old


class EnvT19:
    """Входы теста 2019: `lgbm_t19.h1.prepare` и опора прогона."""

    def __init__(self, ext: Path = spec.EXT):
        self.ext, self.reads = Path(ext), []

    def spec(self) -> dict:
        """Спецификация шагов — та же, по которой `h1.prepare` строит матрицу (`pipe.spec_full`)."""
        from models_v2.gl3v.lgbm_h1f import pipe
        return pipe.spec_full()

    def inputs(self, c):
        from models_v2.gl3v.lgbm_t19 import h1
        return h1.prepare(c, self.ext, self.reads)  # (inp, X2)

    def support(self, pr: pd.DataFrame, h: int = 1) -> pd.DataFrame:
        from models_v2.gl3v.lgbm_t19 import cut
        return support.align(pr, support.read_t19(spec.OPORA / f"OPORA_h{h}.parquet", spec.OPORA / f"OPORA_T2019_h{h}.parquet", cut.TARGET_LIMIT))
