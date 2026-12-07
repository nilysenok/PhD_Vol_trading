"""Общие средства тестов st27 (К8-Л3): синтетическая панель, ряды опоры во временном каталоге, «шпион» за base_margin и метками обучающих батчей, мутанты ячейки (патч `setup`)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import st7_cell, st20_cell, st25_ryad as R, st25_synt as SY, st27_cell as C
from models_v2.gl3v.xgbtik.st25_k14 import JCOLS

GRID, NS = H.GRID, H.TEST_NS
COLS = ["rv", "rsv_neg", "w0", "m0"] + list(JCOLS)
TICKERS = ("AAA", "BBB", "CCC")
STAGE = "T25k12_5"


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Синтетическая панель 2014-06…2020-12, ряды опоры p1/p2 в каталоге теста (load_opora с root), full[h] = prepare(...) для h = 1, 5, 22."""
    root = tmp_path_factory.mktemp("opora")
    panel = SY.synthetic_panel(tickers=TICKERS, start="2014-06-09", end="2020-12-30")
    R.write_all(panel, root)
    comps = C.base_comps(panel)
    full = {h: C.prepare(panel, comps, "p1", h, root) for h in (1, 5, 22)}
    return SimpleNamespace(root=root, panel=panel, comps=comps, full=full)


def ryad_map(world, h: int, variant: str = "p1") -> pd.Series:
    """Независимое чтение ряда опоры (ticker, date) -> opora прямо из файла."""
    op = R.load_opora(variant, h, world.root)
    return op.set_index(["ticker", "date"])["opora"]


class Spy:
    """Записывает у каждого `_mk` (построение DMatrix) ключи строк, base_margin (то, что получают деревья) и признак «с меткой» (обучающий батч)."""

    def __init__(self, monkeypatch, full_h: pd.DataFrame, h: int):
        self.rec, self.h, self.full = [], h, full_h
        orig = st7_cell._mk

        def mk(df, mask, cols, bm, y=None):
            self.rec.append(SimpleNamespace(keys=df.loc[mask, ["ticker", "date"]].reset_index(drop=True), bm=np.asarray(bm(mask), dtype=float), label=y is not None,
                                            tp=df.loc[mask, f"tp{h}"].reset_index(drop=True)))
            return orig(df, mask, cols, bm, y)

        for m in (st7_cell, C, st20_cell):
            monkeypatch.setattr(m, "_mk", mk)

    def base_equals_ryad(self, world, variant: str = "p1") -> bool:
        """Каждый base_margin каждого батча равен ряду `load_opora` по (бумага, дата) побитно; батчи есть и с меткой, и без."""
        ry = ryad_map(world, self.h, variant)
        if not any(r.label for r in self.rec) or not any(not r.label for r in self.rec):
            return False
        for r in self.rec:
            want = ry.reindex(pd.MultiIndex.from_frame(r.keys)).to_numpy()
            if not np.array_equal(r.bm, want, equal_nan=False):
                return False
        return True


def set_base(c, b: np.ndarray, only=None):
    """Мутант: подменяет опору строк ячейки массивом b (для масок `only` — любых, если None)."""
    orig = c.bm

    def base(mask):
        use = only is None or any(mask is m for m in only)
        return (b if use else orig)[mask]

    c.base, c.btr, c.bfin = base, (base,), (base,)
    if only is None:
        c.bm = b  # ячейки, читающие массив напрямую (T25x_0), видят ту же подмену
    return c


def patch_setup(monkeypatch, mut):
    orig = C.setup
    monkeypatch.setattr(C, "setup", lambda *a, **k: mut(orig(*a, **k)))
