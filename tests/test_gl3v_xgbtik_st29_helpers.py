"""Общие средства тестов st29 (К9-Л2): синтетическая панель, ряд опоры k во временном каталоге, готовые кадры `full[(связь, h)]`, «шпион» за DMatrix ячейки (метка, base_margin, строки)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import st25_ryad as R, st25_synt as SY, st27_cell as C27, st29_cell as C, st29_opora as OP
from models_v2.gl3v.xgbtik.st25_k14 import JCOLS

GRID, NS = H.GRID, H.TEST_NS
COLS = ["rv", "rsv_neg", "w0", "m0"] + list(JCOLS)
TICKERS = ("AAA", "BBB", "CCC")


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Синтетическая панель 2014-06…2020-12, ряд опоры p1 (имя k) в каталоге теста; full[(связь, h)] = prepare(...) для связей q, c и h = 1, 5, 22."""
    root = tmp_path_factory.mktemp("opora29")
    panel = SY.synthetic_panel(tickers=TICKERS, start="2014-06-09", end="2020-12-30")
    R.write_all(panel, root)
    comps = C27.base_comps(panel)
    full = {(z, h): OP.prepare(panel, comps, "k", z, h, root) for z in ("q", "c") for h in (1, 5, 22)}
    return SimpleNamespace(root=root, panel=panel, comps=comps, full=full)


def ryad_f(world, h: int) -> pd.Series:
    """Независимое чтение прогноза f (ticker, date) прямо из файла ряда опоры."""
    return R.load_opora("p1", h, world.root).set_index(["ticker", "date"])["f"]


class Spy:
    """Записывает у каждого DMatrix ячейки (`st29_cell._dm`) ключи строк, даты цели, base_margin и метку (None — батч без метки)."""

    def __init__(self, monkeypatch, h: int):
        self.rec, orig = [], C._dm

        def dm(df, cols, y=None, bm=None):
            self.rec.append(SimpleNamespace(keys=df[["ticker", "date"]].reset_index(drop=True), tp=df[f"tp{h}"].reset_index(drop=True), bm=np.asarray(bm, dtype=float),
                                            label=None if y is None else np.asarray(y, dtype=float)))
            return orig(df, cols, y, bm)

        monkeypatch.setattr(C, "_dm", dm)

    def labeled(self) -> list:
        return [r for r in self.rec if r.label is not None]


def patch_setup(monkeypatch, mut):
    orig = C.setup
    monkeypatch.setattr(C, "setup", lambda *a, **k: mut(orig(*a, **k)))
