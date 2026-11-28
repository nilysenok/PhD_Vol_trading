"""Р5-SIMPXGB: вложение (ступень «без упрощения» = записанная база побитно), мутанты глубины и входов, перечень ступеней карточки, счёт листьев."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from models_v2.gl3v.common import data
from models_v2.gl3v.t2s2 import calc, spec as S


@pytest.fixture(scope="module", params=[5, 22])
def cx(request):
    return request.param, calc.make_ctx(request.param)


def _ref(h: int, year: int) -> pd.DataFrame:
    d = pd.read_parquet(S.BASE_PATH[h].format(s=42))
    return d[d["step"] == year].sort_values(["date", "ticker"], ignore_index=True)


def _got(h, ctx, cfg) -> pd.DataFrame:
    return calc.series(ctx, cfg, 42, years=(2021,))[0].sort_values(["date", "ticker"], ignore_index=True)


def test_base_cfg_equals_recorded_series_bitwise_and_mutants_differ(cx):
    h, ctx = cx
    ref = _ref(h, 2021)
    got = _got(h, ctx, S.BASE[h])
    assert len(got) == len(ref) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())
    for mut in (S.Cfg(**{**S.BASE[h].__dict__, "depth": S.BASE[h].depth - 1}), S.Cfg(**{**S.BASE[h].__dict__, "cols": "F7"})):
        assert not np.array_equal(_got(h, ctx, mut)["F"].to_numpy(), ref["F"].to_numpy())  # мутация (глубина, входы) отличается от базы


def test_candidate_specs_match_card():
    assert [k for k in S.CAND[5]] == ["F7", "F4", "F3", "D4", "D3", "D2", "D1", "T80", "T65", "G100", "R2", "R3"]  # D1 — продление `S2_CARD_ADD1.md`
    assert [k for k in S.CAND[22]] == ["F7", "F4", "F3", "F1", "D6", "D4", "D3", "T40", "T30", "G51", "R2", "R3"]  # F1, R3 — продление ADD1
    assert S.ladder(5, "DEPTH") == ["D4", "D3", "D2", "D1"] and S.ladder(22, "FEAT") == ["F7", "F4", "F3", "F1"] and S.ladder(22, "REFIT") == ["R2", "R3"]
    assert S.COLS["F1"] == ["rv_m0"] and S.cfg_of(22, "F1").cols == "F1" and S.cfg_of(5, "D1").depth == 1 and S.cfg_of(22, "R3").refit == 3
    assert S.BASE[5].depth == 6 and S.BASE[5].cap == 1000 and S.BASE[22].depth == 12 and S.BASE[22].cap == 51
    assert S.COLS["F8"] == data.HARJ_D0 and S.COLS["F7"] == [c for c in data.HARJ_D0 if c != "jump_annualized"] and len(S.COLS["F7"]) == 7
    assert S.COLS["F4"] == ["rv_d0", "rv_w0", "rv_m0", "jump"] and S.COLS["F3"] == ["rv_d0", "rv_w0", "rv_m0"]
    assert [S.cfg_of(5, k).depth for k in ("D4", "D3", "D2")] == [4, 3, 2] and [S.cfg_of(5, k).cap for k in ("T80", "T65")] == [80, 65]
    assert S.cfg_of(5, "G100").fixed == 100 and S.cfg_of(22, "G51").fixed == 51 and [S.cfg_of(5, k).refit for k in ("R2", "R3")] == [2, 3]
    assert len({S.params_sha(k, S.cfg_of(5, k)) for k in S.CAND[5]}) == len(S.CAND[5])


def test_combo_cfg_gp_switches_off_es_and_takes_trees_cap():
    c = S.combo_cfg(5, {"FEAT": "F7", "DEPTH": "D4", "GP": "G100"})
    assert (c.cols, c.depth, c.fixed, c.cap) == ("F7", 4, 100, 1000)
    c = S.combo_cfg(5, {"DEPTH": "D3", "TREES": "T80", "GP": "G100"})
    assert c.fixed == 80 and c.depth == 3  # GP + TREES: число деревьев = потолок вершины TREES, ES выключен
    c = S.combo_cfg(22, {"DEPTH": "D6", "TREES": "T40"})
    assert (c.fixed, c.cap, c.depth) == (None, 40, 6)


def test_leaves_known_answer_on_stumps():
    """Известный ответ: пни (глубина 1) на данных с очевидным разбиением дают ровно два листа на дерево; мутация «считать узлы» дала бы 3."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = np.where(X[:, 0] > 0, 1.0, -1.0) + 0.01 * rng.normal(size=400)
    m = xgb.XGBRegressor(n_estimators=7, max_depth=1, learning_rate=0.3, n_jobs=1, tree_method="hist", verbosity=0).fit(X, y)
    assert calc.leaves(m, 7) == 14 and calc.leaves(m, 3) == 6
    df = m.get_booster().trees_to_dataframe()
    assert len(df) == 21  # узлов 3 на дерево: счёт листьев не равен счёту узлов
