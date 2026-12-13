"""T2S6: лестницы до первого отказа (50), сочетание K_m, решение по ВСЕМ зёрнам (№ 221 а), КБ принимается только при КЛ3r по (24), рекомендованная по (43) и вторичный ключ устойчивости."""
from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s6 import cal, chain, spec as S


@pytest.fixture
def C(tmp_path):
    return replace(S.C, decisions=tmp_path / "d.json")


def put(C, **acc):
    for k, v in acc.items():
        a, loss = v if isinstance(v, tuple) else (v, 0.0)
        reg.save_decision(C.decisions, {"id": k, "accepted": a, "ni": {"loss_pct": loss, "upper90_pct": loss}, "cfg": asdict(chain.cfg_of(C, k))})


def st(C):
    return {r["id"]: r["status"] for r in chain.status(C)}


def test_start_due_steps_are_firsts_of_independent_ladders(C):
    assert chain.next_ids(C) == ["Z10", "M50", "L30", "Gf", "Ds", "CB"]
    assert "S1" not in st(C)  # шага S1 нет: база — одно зерно


def test_ladder_goes_until_first_refusal_and_stops_only_its_dimension(C):
    put(C, M50=True, M200=False, L30=(False, 2.0))
    s = st(C)
    assert s["M800"] == "после остановки не считался" and s["L300"] == "после остановки не считался" and s["L3000"] == "после остановки не считался"
    assert s["Z10"] == "к счёту" and s["Gf"] == "к счёту" and s["CB"] == "к счёту"
    assert st(replace(C, decisions=C.decisions.with_name("e.json")))["M200"] == "ждёт решения предыдущего"


def test_combo_all_tips_then_drops_dimension_with_largest_single_loss(C):
    put(C, Z10=(True, 0.1), M50=(True, 0.2), M200=(False, 3.0), L30=(True, 0.4), L300=(False, 1.0), Gf=False, Ds=False, CB=False)
    d = chain.dec(C)
    assert chain.tips(C, d) == {"SEED": "Z10", "MCW": "M50", "LAM": "L30"}
    assert chain.next_ids(C) == ["K3"] and chain.cfg_of(C, "K3").seeds == S.SEEDS10
    c = chain.cfg_of(C, "K3")
    assert (c.mcw, c.lam) == (50.0, 30.0)
    put(C, K3=False)
    assert chain.next_ids(C) == ["K2"]  # без LAM: у L30 наибольшая одиночная потеря 0,4
    c = chain.cfg_of(C, "K2")
    assert c.lam is None and c.mcw == 50.0 and c.seeds == S.SEEDS10
    put(C, K2=False)
    assert chain.next_ids(C) == []


def test_combo_not_required_with_fewer_than_two_tips(C):
    put(C, Z10=False, M50=False, L30=False, Gf=True, Ds=False, CB=False)
    assert st(C)["K"].startswith("не требуется")


def test_decide_refused_when_not_due_or_not_registered_writes_nothing(C, monkeypatch):
    with pytest.raises(SystemExit):
        chain.decide(C, "M200")  # не к счёту
    monkeypatch.setattr(reg, "have", lambda h: set())
    with pytest.raises(SystemExit):
        chain.decide(C, "M50")  # нет регистрации и ряда
    assert not C.decisions.exists()


def test_decide_by_spec_uses_all_ten_seeds_not_first_mutation_221a(C, tmp_path, monkeypatch):
    """Мутант «одно зерно вместо среднего» (№ 221 а): число кадров меньше числа зёрен спецификации — решение отказывает до записи."""
    out = tmp_path / "out"
    out.mkdir()
    C = replace(C, out=out)
    for p in C.files("Z10", "dev", S.SEEDS10):
        p.write_bytes(b"x")
    monkeypatch.setattr(reg, "have", lambda h: set(C.need_ids("Z10", C.cfg_of("Z10"))))
    monkeypatch.setattr(chain.sel, "raw_frames", lambda files, h: [None])
    with pytest.raises(SystemExit, match="221"):
        chain.decide(C, "Z10")
    assert not C.decisions.exists()


def stub_decide(monkeypatch, C, pick, ni_ok):
    """Подмена тяжёлых вычислений (кадры, калибровка, бутстрап) — проверяется только логика принятия."""
    monkeypatch.setattr(reg, "have", lambda h: set(C.need_ids("CB", C.cfg_of("CB"))))
    monkeypatch.setattr(chain, "raw_of", lambda C, k, w="dev": [object()])
    monkeypatch.setattr(chain, "base_fin", lambda C, w="dev": [])
    monkeypatch.setattr(chain, "dev_part", lambda f: f)
    monkeypatch.setattr(chain.cal, "rows_dev", lambda raw, label, h, only: ([{"variant": cal.VARIANT, "accepted": pick == cal.VARIANT}], pick))
    monkeypatch.setattr(chain.cal, "final_frames", lambda raw, kl, label, h: [])
    ni = {"accepted": ni_ok, "loss_pct": 0.1, "upper90_pct": 0.2}
    monkeypatch.setattr(chain.sel, "ni", lambda a, b, h: ni)
    monkeypatch.setattr(chain.sel, "steadiness", lambda a, b, h: {})
    monkeypatch.setattr(chain.sel, "m17_pair", lambda raw, fin, h, w: {"M17": 0.5})


def test_kb_accepted_only_when_rail_variant_passes_24_and_42(C, monkeypatch):
    stub_decide(monkeypatch, C, "KL0", True)
    d = chain.decide(C, "CB")
    assert d["pick"] == "KL0" and d["accepted"] is False  # (42) пройдено на КЛ0, но КЛ3r не принята по (24): версия с рамкой не принята
    C2 = replace(C, decisions=C.decisions.with_name("d2.json"))
    stub_decide(monkeypatch, C2, cal.VARIANT, True)
    assert chain.decide(C2, "CB")["accepted"] is True
    C3 = replace(C, decisions=C.decisions.with_name("d3.json"))
    stub_decide(monkeypatch, C3, cal.VARIANT, False)
    assert chain.decide(C3, "CB")["accepted"] is False
    with pytest.raises(SystemExit):
        chain.decide(C3, "CB")  # решение пишется один раз (k уже решена — не «к счёту»)


def test_recommended_is_fewest_leaves_then_inputs_then_models_then_stability(C):
    put(C, M50=True, L30=True, Z10=True)
    cx = {"REC": {"leaves_model": 408.0, "features": 1, "n_models": 5, "seeds": 1}, "M50": {"leaves_model": 408.0, "features": 1, "n_models": 5, "seeds": 1},
          "L30": {"leaves_model": 300.0, "features": 1, "n_models": 5, "seeds": 1}, "Z10": {"leaves_model": 408.0, "features": 1, "n_models": 5, "seeds": 10}}
    us = {k: {"u1": 1.0, "u2": 1.0} for k in cx}
    assert chain.recommended(C, cx, us) == "L30"  # проще всех
    cx["L30"]["leaves_model"] = 408.0
    us["M50"]["u1"] = 0.5
    assert chain.recommended(C, cx, us) == "M50"  # сложность равна: меньший разброс по зёрнам u1
    us["M50"]["u1"] = 1.0
    us["M50"]["u2"] = 0.9
    assert chain.recommended(C, cx, us) == "M50"  # затем худший год u2
    us["M50"]["u2"] = 1.0
    assert chain.recommended(C, cx, us) == "REC"  # полное равенство: остаётся действующая


def test_stability_does_not_displace_complexity_mutation(C):
    """Мутант «устойчивость вытесняет сложность (43)»: Z10 устойчивее (u1 меньше), но в 10 раз сложнее — действующая остаётся."""
    put(C, Z10=True)
    cx = {"REC": {"leaves_model": 408.0, "features": 1, "n_models": 5, "seeds": 1}, "Z10": {"leaves_model": 408.0, "features": 1, "n_models": 5, "seeds": 10}}
    us = {"REC": {"u1": 2.0, "u2": 1.0}, "Z10": {"u1": 0.1, "u2": 0.5}}
    assert chain.recommended(C, cx, us) == "REC"
    assert chain.recommended(replace(C, decisions=C.decisions.with_name("none.json")), {"REC": cx["REC"]}, {"REC": us["REC"]}) == "REC"  # принятых нет


def test_kb_complexity_is_the_base_series_models(C, monkeypatch):
    seen = []
    monkeypatch.setattr(chain.lad, "complexity", lambda C, k, st=(): seen.append(k) or {})
    chain.complexity(C, "CB")
    chain.complexity(C, "Z10")
    assert seen == ["REC", "Z10"]
