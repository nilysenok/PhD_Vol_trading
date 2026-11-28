"""Р5-SIMPXGB: порядок лестниц (50), план комбинации (карточка §3), выбор простейшей, регистрация до счёта (боевой реестр не пишется)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s2 import chain, run, spec as S


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def test_next_step_refused_until_previous_accepted(monkeypatch):
    st = [{"id": "D4", "state": "принята"}, {"id": "D3", "state": "не принята"}, {"id": "D2", "state": "после остановки не считался"}]
    monkeypatch.setattr(chain, "ladder_status", lambda h, d: st)
    with pytest.raises(SystemExit):
        run.allowed("D2", 5)  # D3 не принята — мутация «считать дальше» не проходит
    st[1]["state"] = "принята"
    run.allowed("D2", 5)
    run.allowed("D4", 5)  # первая ступень — без условий
    monkeypatch.setattr(chain, "next_combo", lambda h: None)
    with pytest.raises(SystemExit):
        run.allowed("D9", 5)


def _plan(monkeypatch, tips, combos, rows, losses):
    monkeypatch.setattr(chain, "pending", lambda h: [])
    monkeypatch.setattr(chain, "tips", lambda h: dict(tips))
    monkeypatch.setattr(chain, "combos", lambda h: combos)
    monkeypatch.setattr(chain, "done", lambda k, h: True)
    monkeypatch.setattr(chain, "one", lambda k, h, prev: rows.get(k) or {"ni": {"loss_pct": losses[k]}, "state": "принята"})


def test_combo_plan_all_tips_then_drops_dimension_with_largest_single_loss(monkeypatch):
    tips = {"FEAT": "F4", "DEPTH": "D3", "REFIT": "R2"}
    losses = {"F4": 0.10, "D3": 0.40, "R2": 0.20}
    _plan(monkeypatch, tips, {}, {}, losses)
    nc = chain.next_combo(5)
    assert nc["id"] == "K3" and nc["tips"] == tips and nc["cfg"]["depth"] == 3 and nc["cfg"]["refit"] == 2 and nc["cfg"]["cols"] == "F4"
    cs = {"K3": {"tips": tips}}
    _plan(monkeypatch, tips, cs, {"K3": {"state": "не принята"}}, losses)
    nc = chain.next_combo(5)
    assert nc["id"] == "K2" and set(nc["tips"]) == {"FEAT", "REFIT"}  # без DEPTH: у него наибольшая одиночная потеря
    cs["K2"] = {"tips": nc["tips"]}
    _plan(monkeypatch, tips, cs, {"K3": {"state": "не принята"}, "K2": {"state": "принята"}}, losses)
    assert chain.next_combo(5) is None  # принята — комбинаций больше нет
    _plan(monkeypatch, tips, cs, {"K3": {"state": "не принята"}, "K2": {"state": "не принята"}}, losses)
    assert chain.next_combo(5) is None  # m < 2: остаются одиночные вершины


def test_combo_not_planned_while_ladders_pending_or_fewer_than_two_tips(monkeypatch):
    _plan(monkeypatch, {"FEAT": "F7"}, {}, {}, {"F7": 0.0})
    assert chain.next_combo(5) is None
    monkeypatch.setattr(chain, "tips", lambda h: {"FEAT": "F7", "DEPTH": "D4"})
    monkeypatch.setattr(chain, "pending", lambda h: ["D3"])
    assert chain.next_combo(5) is None


def test_recommended_is_fewest_leaves_then_inputs_then_models(monkeypatch):
    monkeypatch.setattr(chain, "accepted_ids", lambda h: ["F7", "D3", "R2"])
    cx = {"F7": {"leaves_model": 2800.0, "features": 7, "n_models": 9}, "D3": {"leaves_model": 700.0, "features": 8, "n_models": 9},
          "R2": {"leaves_model": 700.0, "features": 8, "n_models": 5}}
    assert chain.recommended(5, cx) == "R2"
    cx["R2"]["features"] = 9
    assert chain.recommended(5, cx) == "D3"
    monkeypatch.setattr(chain, "accepted_ids", lambda h: [])
    assert chain.recommended(5, cx) == "B"


def test_register_writes_card_series_and_six_calibrations_once(tmpreg):
    real = reestr.REESTR.stat().st_size
    c = S.cfg_of(5, "F7")
    assert S.register("F7", c, "x") == 8
    ids = [r["id"] for r in reestr.read(tmpreg)]
    assert ids[0] == "T2S2.CARD" and "T2S2.F7" in ids and {f"T2S2.F7.{v}" for v in S.VARIANTS} <= set(ids)
    assert S.register("F7", c, "x") == 0 and len(reestr.read(tmpreg)) == 8 and reestr.REESTR.stat().st_size == real
    assert S.register("F7", S.cfg_of(22, "F7"), "x") == 7  # тот же id на другом h — отдельные пары (карточка в реестре одна)


def test_registered_gate_refuses_unregistered_and_changed_key(tmpreg):
    c = S.cfg_of(5, "D4")
    with pytest.raises(SystemExit):
        S.registered("D4", c)
    S.register("D4", c, "x")
    S.registered("D4", c)
    with pytest.raises(SystemExit):
        S.registered("D4", S.Cfg(**{**c.__dict__, "depth": 5}))  # мутация: параметры изменены после регистрации
    with pytest.raises(SystemExit):
        S.registered("D4", S.cfg_of(22, "D4") if "D4" in S.CAND[22] else S.cfg_of(22, "D6"))  # другой h — другая пара


def test_keys_differ_between_steps_and_horizons():
    assert S.params_sha("R2", S.cfg_of(5, "R2")) != S.params_sha("R2", S.cfg_of(22, "R2"))
    assert S.cal_params_sha("F7", 5, "KL1") != S.cal_params_sha("F7", 5, "KL2") != S.cal_params_sha("D4", 5, "KL2")
    assert S.paths("B", 5)[0].name == "T2U.Kv.r2_h5_s42.parquet" and S.paths("F7", 22)[0].parent == S.OUT
