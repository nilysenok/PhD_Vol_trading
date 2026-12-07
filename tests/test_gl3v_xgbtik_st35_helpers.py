"""Общие средства тестов st35 (К11-Л2): синтетическая панель, ряд опоры p1 во временном каталоге (замещает ряд любой из восьми опор: те же столбцы), готовые кадры `full[h]` через `st35_opora.prepare`,
регистрация ступеней круга 11 (с опорой-заменой p1) в реестрах процесса со снятием после теста. «Шпион» за DMatrix и `patch_setup` — из помощников st29."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st29_helpers import COLS, GRID, NS, TICKERS, Spy, patch_setup  # noqa: F401  (реэкспорт для тестов st35)

from models_v2.gl3v.xgbtik import consts, otchet_vybor, st25_ryad as R, st25_synt as SY, st27_cell as C27, st29_stages as S29, st32_stages as S32, st35_opora as OP, st35_stages as S

__all__ = ["COLS", "GRID", "NS", "TICKERS", "Spy", "patch_setup", "world", "reg", "ryad", "STAGE", "with_weekends"]
STAGE = {"zero": "T28p1_0", "tune": "T28p1bt_5", "multi": "T12_28p1bt", "gtune": "T28p1vt_5", "gmulti": "T12_28p1vt", "b": "T28p1b{u}", "v": "T28p1v{u}"}


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Синтетическая панель 2014-06…2020-12, ряды p1 в каталоге теста; full[h] = prepare(панель, компоненты, "p1", h) для h = 1, 5, 22."""
    root = tmp_path_factory.mktemp("opora35")
    panel = SY.synthetic_panel(tickers=TICKERS, start="2014-06-09", end="2020-12-30")
    R.write_all(panel, root)
    comps = C27.base_comps(panel)
    full = {h: OP.prepare(panel, comps, "p1", h, root) for h in (1, 5, 22)}
    return SimpleNamespace(root=root, panel=panel, comps=comps, full=full)


@pytest.fixture
def reg():
    """Ступени К11-Л2 (с опорой-заменой p1) зарегистрированы; после теста общие реестры такие, какими были."""
    st, s29, s32, nb = dict(consts.STAGES), dict(S29.ST29), dict(S32.ST32), dict(otchet_vybor.N_BY_KIND)
    st35, ch = dict(S.ST35), dict(S.CHAINS)
    S.register(extra=("p1",))
    yield
    S.unregister()
    for d, old in ((consts.STAGES, st), (S29.ST29, s29), (S32.ST32, s32), (otchet_vybor.N_BY_KIND, nb), (S.ST35, st35), (S.CHAINS, ch)):
        d.clear()
        d.update(old)


def ryad(world, h: int) -> pd.Series:
    """Независимое чтение `opora` (ticker, date) прямо из файла ряда."""
    return R.load_opora("p1", h, world.root).set_index(["ticker", "date"])["opora"]


def with_weekends(f: pd.DataFrame, year: int, every: int = 6) -> pd.DataFrame:
    """Копия кадра: у каждой `every`-й пятницы года `year` дата строки сдвинута на субботу (строка остаётся в том же году и окне; пары (бумага, дата) не дублируются)."""
    g = f.copy()
    fri = np.flatnonzero((g["date"].dt.year == year) & (g["date"].dt.weekday == 4))
    g.loc[g.index[fri[::every]], "date"] += pd.Timedelta(days=1)
    return g
