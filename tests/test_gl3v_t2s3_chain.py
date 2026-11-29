"""T2S3: порядок лестниц (50), сочетание K_m (отказ — без измерения с наибольшей одиночной потерей), S1 последним поверх вершины, выбор простейшей (43)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.t2s3 import chain, spec as S
from models_v2.gl3v.t2s4 import reg


def _dec(monkeypatch, **acc):
    """acc: id → принята (bool) или (принята, потеря %)."""
    rows = []
    for k, v in acc.items():
        a, loss = v if isinstance(v, tuple) else (v, 0.0)
        rows.append({"id": k, "accepted": a, "ni": {"loss_pct": loss, "upper90_pct": loss}, "cfg": S.cfg_of(k).__dict__ if k in S.CAND else S.BASE_CFG.__dict__})
    monkeypatch.setattr(chain, "load", lambda: rows)


def _st(monkeypatch, **acc):
    _dec(monkeypatch, **acc)
    return {r["id"]: r["status"] for r in chain.status()}


def test_start_only_d6_is_due(monkeypatch):
    s = _st(monkeypatch)
    assert s["D6"] == "к счёту" and s["D4"] == "ждёт решения предыдущего" and s["G120"] == "ждёт решения предыдущего" and chain.next_ids() == ["D6"]


def test_depth_ladder_goes_until_first_refusal(monkeypatch):
    assert _st(monkeypatch, D6=True)["D4"] == "к счёту"
    s = _st(monkeypatch, D6=True, D4=False)
    assert s["D3"] == "после остановки не считался" and s["G120"] == "к счёту"  # отказ останавливает только своё измерение
    assert _st(monkeypatch, D6=False)["D4"] == "после остановки не считался"


def test_other_ladders_independent_from_base(monkeypatch):
    s = _st(monkeypatch, D6=False)
    assert s["G120"] == "к счёту" and chain.cfg_of("G120").fixed == 120 and chain.cfg_of("G120").depth == 8  # от базы, не от вершины DEPTH
    assert chain.cfg_of("R2").refit == 2 and chain.cfg_of("R2").depth == 8 and chain.cfg_of("R2").fixed is None


def test_tips_and_combo_all_tips_then_drop_dimension_with_largest_single_loss(monkeypatch):
    done = dict(D6=(True, 0.1), D4=(True, 0.2), D3=(False, 2.0), G120=(True, 0.4), R2=(True, 0.3))
    _dec(monkeypatch, **done)
    assert chain.tips() == {"DEPTH": "D4", "GP": "G120", "REFIT": "R2"}
    nc = chain.next_combo({r["id"]: r for r in chain.load()})
    c = chain.cfg_of("K3")
    assert nc["id"] == "K3" and (c.depth, c.fixed, c.refit) == (4, 120, 2) and c.cols == "ALL"
    _dec(monkeypatch, **done, K3=False)
    nc = chain.next_combo({r["id"]: r for r in chain.load()})
    assert nc["id"] == "K2" and set(nc["tips"]) == {"DEPTH", "REFIT"}  # без GP: у G120 наибольшая одиночная потеря 0,4
    _dec(monkeypatch, **done, K3=False, K2=True)
    assert chain.next_combo({r["id"]: r for r in chain.load()}) is None and chain.accepted_combo({r["id"]: r for r in chain.load()}) == "K2"
    _dec(monkeypatch, **done, K3=False, K2=False)
    assert chain.next_combo({r["id"]: r for r in chain.load()}) is None  # m < 2: остаются одиночные вершины


def test_combo_not_planned_while_ladders_pending_or_fewer_than_two_tips(monkeypatch):
    _dec(monkeypatch, D6=True)
    assert chain.next_combo({r["id"]: r for r in chain.load()}) is None
    s = _st(monkeypatch, D6=True, D4=False, G120=False, R2=False)
    assert s["K"].startswith("не требуется") and s["S1"] == "к счёту"


def test_s1_is_last_and_on_vertex_with_one_seed(monkeypatch):
    s = _st(monkeypatch, D6=True, D4=False, G120=True, R2=False)
    assert s["S1"] == "ждёт решения предыдущего"  # сочетание K2 ещё не решено
    done = dict(D6=(True, 0.1), D4=False, G120=(True, 0.4), R2=False, K2=True)
    _dec(monkeypatch, **done)
    monkeypatch.setattr(chain, "cfg_of", chain.cfg_of)  # без подмены: S1 берёт принятое сочетание
    monkeypatch.setattr(chain, "_dec", lambda: {r["id"]: r for r in chain.load()})
    c = chain.cfg_of("S1")
    assert c.seeds == (42,) and chain.vertex({r["id"]: r for r in chain.load()}) == "K2"
    _dec(monkeypatch, D6=False, D4=False, G120=False, R2=False)
    c = chain.cfg_of("S1")
    assert c.seeds == (42,) and (c.depth, c.cap, c.fixed, c.refit, c.cols) == (8, 764, None, 1, "ALL")  # от базы


def test_seed_is_declared_42_not_chosen_by_loss():
    """Мутант «S1 выбирает зерно по потерям»: `seed_cfg` не принимает потерь, файл ряда один — `_s42`."""
    import inspect
    c = S.seed_cfg(S.BASE_CFG)
    assert c.seeds == (42,) and [p.name for p in S.files("S1", "dev", c.seeds)] == ["S1_h1_dev_s42.parquet"]
    assert "loss" not in inspect.getsource(S.seed_cfg) and "min(" not in inspect.getsource(S.seed_cfg)


def test_candidate_specs_match_card():
    b = S.BASE_CFG
    assert (b.depth, b.cap, b.refit, b.fixed, b.cols, b.seeds) == (8, 764, 1, None, "ALL", (42, 43, 44))
    assert [S.cfg_of(k).depth for k in ("D6", "D4", "D3")] == [6, 4, 3] and S.cfg_of("G120").fixed == 120 and S.cfg_of("R2").refit == 2
    for k in S.CAND:
        c, diff = S.cfg_of(k), [f for f in b.__dict__ if getattr(S.cfg_of(k), f) != getattr(b, f)]
        assert len(diff) == 1, (k, diff)  # каждая ступень меняет ровно одно
    assert [(k, v[0]) for k, v in S.CAND.items()] == [("D6", "DEPTH"), ("D4", "DEPTH"), ("D3", "DEPTH"), ("G120", "GP"), ("R2", "REFIT")]


def test_recommended_is_fewest_leaves_then_inputs_then_models(monkeypatch):
    _dec(monkeypatch, D6=True, G120=True, R2=True)
    cx = {"B": {"leaves_model": 17000.0, "features": 234, "n_models": 27, "seeds": 3}, "D6": {"leaves_model": 5000.0, "features": 234, "n_models": 27, "seeds": 3},
          "G120": {"leaves_model": 5000.1, "features": 234, "n_models": 27, "seeds": 3}, "R2": {"leaves_model": 17000.0, "features": 234, "n_models": 15, "seeds": 3}}
    assert chain.recommended(cx) == "D6"  # листья равны с точностью до целого — решают входы, затем число моделей
    cx["G120"]["n_models"] = 3
    assert chain.recommended(cx) == "G120"
    cx["R2"].update(leaves_model=17500.0, seeds=1)  # одно зерно втрое сокращает листья всех деревьев версии (115 а), даже при чуть больших листьях на модель
    cx["D6"]["leaves_model"], cx["G120"]["leaves_model"] = 6000.0, 6000.0
    assert chain.recommended(cx) == "R2" and chain.simple_key(cx["R2"])[0] == 17500 and chain.simple_key(cx["D6"])[0] == 18000
    _dec(monkeypatch, D6=False)
    assert chain.recommended(cx) == "B"


def test_decide_refused_when_not_due_or_not_registered(monkeypatch, tmp_path):
    _dec(monkeypatch)
    with pytest.raises(SystemExit):
        chain.decide("D4")
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "d.json")
    monkeypatch.setattr(reg, "have", lambda h: set())
    with pytest.raises(SystemExit):
        chain.decide("D6")  # нет регистрации — решение не пишется
    assert not (tmp_path / "d.json").exists()
