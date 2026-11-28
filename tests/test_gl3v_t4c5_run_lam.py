"""Р5-T4C5R: выбор слоя Λ по правилу (24) (простейший в пределах 0,5 %, контроль Λ2s обязателен для Λ2c) и сборка единицы `compute` на синтетике (проверка (24) подменена: реальных данных нет)."""
import functools

import numpy as np
import pytest

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t4c5 import ladder as LD, run_chain as RC, run_lam as RL, run_unit as RU
from tests import gl3v_t4c5_run_helpers as W


def good(_ctx, _g, _alt):
    return dict(rel_pct=1.0, years_better=4, dm_p1=0.01)


def bad(_ctx, _g, _alt):
    return dict(rel_pct=0.1, years_better=1, dm_p1=0.5)


@functools.lru_cache(maxsize=None)
def c22():
    return W.ctx_h22("noise")


def test_choose_known_answers():
    ok, m = {"L1": True, "L2c": True}, {"L1": 0.5000, "L2c": 0.4900}
    assert RL.choose(ok, m) == "L2c", "L2c лучше L1 на 2 % > 0,5 %"
    assert RL.choose(ok, {"L1": 0.5000, "L2c": 0.4990}) == "L1", "различие < 0,5 % — простейший"
    assert RL.choose({"L1": False, "L2c": True}, m) == "L2c" and RL.choose({"L1": False, "L2c": False}, m) is None and RL.choose({}, m) is None
    assert RL.choose({"L1": True}, {"L1": 1.0}) == "L1" and evalu.TIE == 0.5


def test_rule24_constants_are_the_calibration_ones():
    assert evalu.REL_MIN == 0.5 and evalu.YEARS_MIN == 3 and evalu.P_MAX == 0.10
    assert evalu.accepted(good(0, 0, 0)) and not evalu.accepted(bad(0, 0, 0))
    assert not evalu.accepted(dict(rel_pct=0.49, years_better=4, dm_p1=0.01)) and not evalu.accepted(dict(rel_pct=1.0, years_better=2, dm_p1=0.01))
    assert not evalu.accepted(dict(rel_pct=1.0, years_better=4, dm_p1=0.10))


def test_select_rows_series_and_control_condition_for_l2c():
    c = c22()
    out = RL.select(c, c["b0"], strict=False, check=good)
    assert set(out["series"]) == {"L1", "L2c", "L2s"} and {r["layer"] for r in out["rows"]} == {"L1", "L2c", "L2s"}
    l2c = next(r for r in out["rows"] if r["layer"] == "L2c")
    assert l2c["rule24"] and (l2c["ctl_ok"] or out["pick"] != "L2c"), "L2c без победы над Λ2s не выбирается"
    assert next(r for r in out["rows"] if r["layer"] == "L2s")["role"] == "control" and not next(r for r in out["rows"] if r["layer"] == "L2s")["selected"]
    assert RL.select(c, c["b0"], strict=False, check=bad)["pick"] is None, "(24) не выполнено: Λ0 — ряд без слоя"


def test_h5_has_only_l2c_and_never_l1():
    c = W.ctx_h5(True)
    out = RL.select(c, c["b0"], strict=False, check=good)
    assert set(out["series"]) == {"L2c", "L2s"} and out["pick"] in (None, "L2c") and LD.LAYERS[5] == ("L2c",)


def test_select_refuses_full_scope():
    with pytest.raises(ValueError):
        RL.select({**c22(), "scope": "full"}, c22()["b0"], strict=False, check=good)


def test_layer_is_applied_to_the_series_it_gets_and_uses_its_own_errors():
    c = c22()
    f = RC.apply(c, "Z1", c["b0"])
    assert not np.array_equal(RL.layer(c, "L2c", f), RL.layer(c, "L2c", c["b0"])), "слой считается по ошибкам ряда, к которому применён (порядок слоёв)"
    assert np.array_equal(RL.layer(W.ctx_h5(True), "L1", W.ctx_h5(True)["b0"]), W.ctx_h5(True)["b0"]), "Λ1 к ряду с КЛ не применяется"


def test_compute_unit_h1_signal_structure_and_registry_values():
    c = W.ctx_h1(True)
    u = RU.compute(c, strict=False, check=good)
    assert u["chain"] == ["M1"] and u["b0"] == "L" and u["c2"]["p"] == pytest.approx(0.05) and [a["dropped"] for a in u["abl"]] == ["M1"]
    rv = RU.record_values(u)
    assert set(rv) <= set(LD.ids(1)) and {"B0", "M1", "M1o", "M1p", "F", "C1k", "C2k", "F.abl1", "L1.B0", "L2c.B0", "L2s.B0", "L1.F", "L2c.F"} <= set(rv)
    assert u["scores"]["F"]["m17"] < u["scores"]["B0"]["m17"] and u["scores"]["M1p"]["m17"] > u["scores"]["F"]["m17"]
    assert set(u["lam_rows"]) == {"B0", "F"} and "L2s.F" in u["series"] and "L2s.F" not in rv, "L2s.F — контроль, в реестре его нет"


def test_compute_unit_empty_chain_f_equals_b0_and_no_c2_no_abl():
    c = W.ctx_h1(False)
    u = RU.compute(c, strict=False, check=bad)
    assert u["chain"] == [] and u["c2"] is None and u["abl"] == [] and np.array_equal(u["series"]["F"], c["b0"])
    assert u["lam"] == {"B0": None, "F": None} and np.array_equal(u["series"]["L1.F"], u["series"]["L1.B0"]), "пустая цепочка: слои на F совпадают со слоями на B0"
    assert "C2k" not in RU.record_values(u) and "F.abl1" not in RU.record_values(u)
