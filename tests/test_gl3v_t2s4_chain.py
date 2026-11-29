"""T2S4: порядок ступеней (50), вершина DEPTH, условие Kc, S1 — зерно 42 без выбора по потерям, выбор простейшей (43), запись решения до регистрации запрещена."""
from __future__ import annotations

import pytest

from models_v2.gl3v.t2s4 import chain, reg, spec as S


def _dec(monkeypatch, **acc):
    rows = [{"id": k, "accepted": v, "ni": {"loss_pct": 0.0, "upper90_pct": 0.0}} for k, v in acc.items()]
    monkeypatch.setattr(chain, "load", lambda: rows)


def _st(monkeypatch, **acc):
    _dec(monkeypatch, **acc)
    return {r["id"]: r["status"] for r in chain.status()}


def test_start_only_d3_is_due(monkeypatch):
    s = _st(monkeypatch)
    assert s["D3"] == "к счёту" and s["D1"] == "ждёт решения предыдущего" and chain.next_ids() == ["D3"]


def test_d1_only_after_accepted_d3_and_stop_after_refusal(monkeypatch):
    assert _st(monkeypatch, D3=True)["D1"] == "к счёту"
    s = _st(monkeypatch, D3=False)
    assert s["D1"] == "после остановки не считался" and s["S1"] == "к счёту"  # (50): глубину ниже не считаем; зерно — отдельное измерение


def test_s1_waits_for_depth_ladder(monkeypatch):
    assert _st(monkeypatch, D3=True)["S1"] == "ждёт решения предыдущего"
    assert _st(monkeypatch, D3=True, D1=True)["S1"] == "к счёту"


def test_kc_needs_depth_tip_and_accepted_s1(monkeypatch):
    assert _st(monkeypatch, D3=True, D1=False, S1=True)["Kc"] == "к счёту" and chain.tip() == "D3"
    assert _st(monkeypatch, D3=True, D1=True, S1=True)["Kc"] == "к счёту" and chain.tip() == "D1"
    assert _st(monkeypatch, D3=False, S1=True)["Kc"] == "не требуется" and chain.tip() is None
    assert _st(monkeypatch, D3=True, D1=True, S1=False)["Kc"] == "не требуется"
    assert chain.cfg_of("Kc").depth == 1 and chain.cfg_of("Kc").seeds == (42,)


def test_seed_step_is_declared_42_not_chosen_by_loss(monkeypatch):
    """Мутант «S1 выбирает лучшее из трёх зёрен»: зерно задано в спецификации (42), ряд ступени — один файл `_s42`, решение от потерь зерна не зависит."""
    c = S.cfg_of("S1")
    assert c.seeds == (42,) and [p.name for p in S.files("S1")] == ["S1_h22_s42.parquet"] and c.depth == 6 and c.refit == 2 and c.cols == "F1"
    assert S.params_sha("S1", c) != S.params_sha("S1", S.cfg_of("D3"))
    import inspect
    assert "min(" not in inspect.getsource(S.cfg_of) and "loss" not in inspect.getsource(S.cfg_of)


def test_depth_steps_change_only_depth():
    b = S.BASE_CFG
    for k, d in (("D3", 3), ("D1", 1)):
        c = S.cfg_of(k)
        assert c.depth == d and (c.cols, c.cap, c.refit, c.fixed, c.seeds) == (b.cols, b.cap, b.refit, b.fixed, b.seeds)
    assert (b.depth, b.cap, b.refit, b.cols) == (6, 51, 2, "F1") and S.BASE_FILES[0].name == "K3_h22_s42.parquet"


def test_recommended_is_fewest_leaves_then_inputs_then_models(monkeypatch):
    _dec(monkeypatch, D3=True, D1=True, S1=True)
    cx = {"K3": {"leaves_model": 1900.0, "features": 1, "n_models": 15}, "D3": {"leaves_model": 400.0, "features": 1, "n_models": 15},
          "D1": {"leaves_model": 100.0, "features": 1, "n_models": 15}, "S1": {"leaves_model": 1900.0, "features": 1, "n_models": 5}}
    assert chain.recommended(cx) == "D1"
    cx["D1"]["n_models"], cx["D3"]["leaves_model"] = 15, 100.0
    cx["D3"]["n_models"] = 5
    assert chain.recommended(cx) == "D3"
    cx["D1"]["leaves_model"] = 5000.0
    cx["D3"].update(leaves_model=407.6, n_models=15)  # листья равны с точностью до целого (408), решают входы, затем число моделей
    cx["S1"].update(leaves_model=408.2, n_models=5)
    assert chain.recommended(cx) == "S1"
    _dec(monkeypatch, D3=False)
    assert chain.recommended(cx) == "K3"


def test_decide_refused_when_not_due_or_not_registered(monkeypatch, tmp_path):
    _dec(monkeypatch)
    with pytest.raises(SystemExit):
        chain.decide("D1")  # D3 не решена: решение D1 недопустимо
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "d.json")
    monkeypatch.setattr(reg, "have", lambda h: set())
    _dec(monkeypatch)
    with pytest.raises(SystemExit):
        chain.decide("D3")  # нет регистрации — решение не пишется (регистрация до счёта и решения)
    assert not (tmp_path / "d.json").exists()
