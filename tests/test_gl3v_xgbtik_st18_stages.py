"""xgbtik st18 (круг 7, лист Л4): реестр ступеней Т20л / Т20ок, цепочки, регистрация, входы деревьев и ключ кэша (смена любого параметра ступени — промах)."""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T14
from test_gl3v_xgbtik_st14_helpers import eight  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import consts, otchet_vybor, st14_stages as S14, st18_stages as S


@pytest.fixture
def registered(eight, tmp_path):  # noqa: F811
    from models_v2.gl3v.xgbtik import st2_stages
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    k = S14.K_SEL
    S.register()
    S14.K_SEL = 3
    cells = tmp_path / "cells"
    cells.mkdir()
    yield cells
    S14.K_SEL = k
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def test_registry_chains_order_and_registration(registered):
    assert set(S.ST18) == {"T20l_0", "T20l_5", "T12_20l", "T20ok_0", "T20ok_5", "T12_20ok"}
    assert S.CHAINS == {"l": ("T20l_0", "T20l_5", "T12_20l"), "ok": ("T20ok_0", "T20ok_5", "T12_20ok")}
    assert S.ORDER[:2] == ("T20l_0", "T20ok_0") and set(S.ORDER) == set(S.ST18) and S.HORIZONS == (5, 22)  # сначала обе справки; h1 не считается
    assert all(S.ST18[s]["source"] is None for s in ("T20l_0", "T20l_5", "T20ok_0", "T20ok_5"))
    assert S.ST18["T12_20l"]["source"] == "T20l_5" and S.ST18["T12_20ok"]["source"] == "T20ok_5"
    assert [S.ST18[s]["kind"] for s in S.CHAINS["l"]] == ["zero", "tune", "multi"]
    assert all(s in consts.STAGES and not consts.STAGES[s][1] for s in S.ST18)
    assert [otchet_vybor.n_inputs(s) for s in S.ST18] == [14] * 6  # 12 отобранных + w0 + m0


def test_columns_are_those_of_t18gp12(registered):
    T14.write_gains(registered, 5, [2017])
    own = [c for c in T12.COLS if c in consts.OWN_NAMES]
    top = [c for c in own if c in ("jump", "rv", "rv_w")]
    for st in S.ST18:
        assert S.cols_for(st, 5, 2018, T12.COLS, registered) == S14.cols_for("T18gp12_5", 5, 2018, T12.COLS, registered) == top + ["w0", "m0"]
        assert S.cols_for(st, 5, 2017, T12.COLS, registered) == own + ["w0", "m0"]
    with pytest.raises(KeyError):
        S.cols_for("T18gp12_5", 5, 2018, T12.COLS, registered)  # чужая ступень отвергается


def test_key_needs_source_and_gains_and_changes_with_every_parameter(registered, monkeypatch):
    ctx = {"matrix": "m", "code": "c", "cols": T12.COLS, "grid": "g"}
    cells = registered
    assert S.key(ctx, "T20l_0", "BBB", 5, 2018, cells) is None and S.key(ctx, "T12_20l", "BBB", 5, 2018, cells) is None  # total_gain якоря 2017 не готов
    T14.write_gains(cells, 5, [2017])
    k = {st: S.key(ctx, st, "BBB", 5, 2018, cells) for st in ("T20l_0", "T20l_5", "T20ok_0", "T20ok_5")}
    assert len(set(k.values())) == 4 and all(k.values())  # справка, деревья и вариант опоры — разные ключи
    assert S.key(ctx, "T12_20l", "BBB", 5, 2018, cells) is None  # источник (кривые T20l_5) не готов
    assert S.key(ctx, "T20l_5", "BBB", 5, 2017, cells) and S.key(ctx, "T20l_5", "BBB", 22, 2018, cells) is None  # у 22 нет total_gain
    k0 = k["T20l_5"]
    for name, val in (("LAM", 0.5), ("WINDOW_MONTHS", 78)):  # параметры опоры входят в ключ (и в `base_spec`)
        monkeypatch.setattr(S, name, val)
        assert S.key(ctx, "T20l_5", "BBB", 5, 2018, cells) != k0, name
        monkeypatch.undo()  # K_SEL = 3 ставит фикстура `registered` и сама возвращает; повторный monkeypatch.setattr(K_SEL) после undo() оставлял 3 в процессе (после teardown фикстуры) — утечка
        assert S.key(ctx, "T20l_5", "BBB", 5, 2018, cells) == k0
    monkeypatch.setattr(S, "FLOOR_PCT", 5.0)
    assert S.key(ctx, "T20ok_5", "BBB", 5, 2018, cells) != k["T20ok_5"] and S.key(ctx, "T20l_5", "BBB", 5, 2018, cells) == k0  # пол — только у Т20ок
    monkeypatch.undo()
    for other in ({**ctx, "matrix": "m2"}, {**ctx, "code": "c2"}, {**ctx, "grid": "g2"}):
        assert S.key(other, "T20l_5", "BBB", 5, 2018, cells) != k0
    assert S.key(ctx, "T20l_5", "AAA", 5, 2018, cells) != k0 and S.key(ctx, "T20l_5", "BBB", 5, 2019, cells) is None
    T14.write_gains(cells, 5, [2017], {**T14.GAIN, "rv_d": 50.0})  # total_gain другой — другой ключ
    assert S.key(ctx, "T20l_5", "BBB", 5, 2018, cells) != k0


def test_code_sha_covers_own_and_t18_files():
    assert S.code_sha() == S.code_sha()
    assert {"st18_har.py", "st18_cell.py", "st18_stages.py", "st14_har.py", "st14_cell.py"} <= set(S.CODE_FILES)
