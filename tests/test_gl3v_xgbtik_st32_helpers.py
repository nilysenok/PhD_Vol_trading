"""Общие средства тестов st32 (К10-Л2): синтетическая панель, ряд опоры p1 во временном каталоге (до появления рядов st31 он замещает ряд любой из 13 опор: те же столбцы),
готовые кадры `full[h]` через `st32_opora.prepare`, регистрация ступеней круга 10 в реестрах процесса со снятием после теста. «Шпион» за DMatrix ячейки и `patch_setup` — из помощников st29."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from test_gl3v_xgbtik_st29_helpers import COLS, GRID, NS, TICKERS, Spy, patch_setup  # noqa: F401  (реэкспорт для тестов st32)

from models_v2.gl3v.xgbtik import consts, otchet_vybor, st25_ryad as R, st25_synt as SY, st27_cell as C27, st29_stages as S29, st32_opora as OP, st32_stages as S

__all__ = ["COLS", "GRID", "NS", "TICKERS", "Spy", "patch_setup", "world", "reg", "ryad", "STAGE"]
STAGE = {"zero": "T27lp62g_0", "tune": "T27lp62g12_5", "multi": "T12_27lp62g12", "gtune": "T27lp62gv100_5", "gmulti": "T12_27lp62gv100", "u": "T27lp62gu25"}


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Синтетическая панель 2014-06…2020-12, ряды p1 в каталоге теста; full[h] = prepare(панель, компоненты, "p1", h) для h = 1, 5, 22."""
    root = tmp_path_factory.mktemp("opora32")
    panel = SY.synthetic_panel(tickers=TICKERS, start="2014-06-09", end="2020-12-30")
    R.write_all(panel, root)
    comps = C27.base_comps(panel)
    full = {h: OP.prepare(panel, comps, "p1", h, root) for h in (1, 5, 22)}
    return SimpleNamespace(root=root, panel=panel, comps=comps, full=full)


@pytest.fixture
def reg():
    """Ступени К10-Л2 зарегистрированы (в реестре круга 9 и пакета); после теста общие реестры такие, какими были."""
    st, s29, nb = dict(consts.STAGES), dict(S29.ST29), dict(otchet_vybor.N_BY_KIND)
    S.register()
    yield
    consts.STAGES.clear()
    consts.STAGES.update(st)
    S29.ST29.clear()
    S29.ST29.update(s29)
    otchet_vybor.N_BY_KIND.clear()
    otchet_vybor.N_BY_KIND.update(nb)


def ryad(world, h: int) -> pd.Series:
    """Независимое чтение `opora` (ticker, date) прямо из файла ряда."""
    return R.load_opora("p1", h, world.root).set_index(["ticker", "date"])["opora"]
