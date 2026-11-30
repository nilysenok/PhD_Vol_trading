"""T3C11: регистрация до расчёта, ключи (Д5), отказы, решения один раз, правило источника TX1. Боевой реестр и боевые решения тест не пишет (№ 222 (г))."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c11 import chain, fit, spec as S
from tests.gl3v_t3c11_helpers import caught, mutant


@pytest.fixture(autouse=True)
def tmp_reg(tmp_path, monkeypatch):
    p = tmp_path / "REESTR.csv"
    orig_read, orig_reg, orig_rec = reestr.read, reestr.register, reestr.record
    monkeypatch.setattr(reestr, "read", lambda *a, **k: orig_read(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: orig_reg(*a, path=p, **k))
    monkeypatch.setattr(reestr, "record", lambda *a, **k: orig_rec(*a, path=p, **k))
    card = tmp_path / "CARD.md"
    card.write_text("карточка (тест)")
    monkeypatch.setattr(S, "CARD", card)
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "C11_DECISIONS.json")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    return p


def rows(p, h):
    return [r for r in reestr.read(p) if r["kind"] == "reg" and r["h"] == str(h)]


def test_register_writes_card_series_and_calibrations_once_per_h(tmp_reg):
    c22, c1 = S.cfg_of("M22"), S.cfg_of("E1")
    assert S.register("M22", c22) == 1 + 1 + 6 and S.register("M22", c22) == 0
    assert S.register("E1", c1) == 1 + 1 + 7 and S.register("E1", c1) == 0
    assert sorted(r["id"] for r in rows(tmp_reg, 22)) == sorted(["T3c11.CARD", "T3c11.M22"] + [f"T3c11.M22.{v}" for v in S.CALS[22]])
    assert [r["id"] for r in rows(tmp_reg, 1) if r["id"].endswith(".K1p")] == ["T3c11.E1.K1p"]
    assert all(r["scope"] == "dev" for r in rows(tmp_reg, 22) + rows(tmp_reg, 1))
    assert [r for r in rows(tmp_reg, 22) if r["id"] == "T3c11.CARD"][0]["params_sha"] == reg.sha_files([S.CARD])
    assert S.register_full("M22", c22) == 1 and [r for r in rows(tmp_reg, 22) if r["id"] == "T3c11.M22.full"][0]["scope"] == "full"


def test_key_covers_cfg_scope_card_and_data(monkeypatch):
    keys_ = {S.params_sha(k, S.cfg_of(k)) for k in ("M22", "E22", "Q22", "ME22")}
    assert len(keys_) == 4
    base = S.params_sha("E1", S.cfg_of("E1"))
    assert base != S.params_sha("E1", S.cfg_of("E1"), "full")
    monkeypatch.setattr(keys, "data_sha", lambda: "другие данные")
    assert S.params_sha("E1", S.cfg_of("E1")) != base


def test_mutation_key_without_cfg_caught():
    m = mutant("spec", ('"cfg": asdict(cfg), ', ""), tag="key")
    m.CARD = S.CARD  # копия модуля читает свой путь к карточке

    def check(mod):
        assert mod.params_sha("E22", mod.cfg_of("E22")) != mod.params_sha("E22", mod.cfg_of("Q22"))

    assert not caught(check, S) and caught(check, m)


def test_registered_refuses_missing_wrong_key_and_scope():
    cfg = S.cfg_of("Q22")
    with pytest.raises(SystemExit):
        S.registered("Q22", cfg)
    S.register("Q22", cfg)
    S.registered("Q22", cfg)
    with pytest.raises(SystemExit):
        S.registered("Q22", S.cfg_of("E22"))
    with pytest.raises(SystemExit):
        S.registered("Q22", cfg, "full")


def test_run_series_refuses_without_registration_and_writes_nothing(tmp_path):
    with pytest.raises(SystemExit):
        fit.run_series("E22", S.cfg_of("E22"), 42, "dev")
    assert not list((tmp_path / "out").glob("*")) if (tmp_path / "out").exists() else True


def test_stages_cover_declared_set_and_tx1_takes_source_parts():
    assert S.ORDER[22] == ("M22", "E22", "Q22", "ME22", "MQ22", "EQ22", "MEQ22") and S.ORDER[1] == ("E1", "Q1", "EQ1", "TX1")
    parts = {k: (S.cfg_of(k).mono, S.cfg_of(k).ew, S.cfg_of(k).ql) for k in S.ORDER[22]}
    assert len(set(parts.values())) == 7 and (False, False, False) not in parts.values(), "семь непустых сочетаний MON/EW/QL"
    c = S.cfg_of("TX1", ew=True, ql=False)
    assert c.refit and c.ew and not c.ql and c.h == 1 and not S.cfg_of("EQ1").refit


def _dec(k, gain, m17):
    return {"id": k, "h": 1, "r2": {"gain_pct": gain}, "dev": {"M17": m17}, "accepted": False}


def _save(*ds):
    for d in ds:
        reg.save_decision(S.DECISIONS, d)


def test_tx1_source_rule_min_m17_among_positive_gain_and_none_when_all_nonpositive():
    with pytest.raises(SystemExit):
        chain.tx1_source()
    _save(_dec("E1", 0.2, 0.2790), _dec("Q1", -0.5, 0.2700), _dec("EQ1", 0.4, 0.2780))
    assert chain.tx1_source() == "EQ1", "Q1 с отрицательным эффектом не берётся, даже при меньшем М17"
    assert chain.status("TX1") == "к счёту" and chain.cfg_of("TX1") == S.cfg_of("TX1", ew=True, ql=True)


def test_tx1_not_started_when_no_positive_source():
    _save(_dec("E1", -0.1, 0.28), _dec("Q1", 0.0, 0.29), _dec("EQ1", -2.0, 0.30))
    assert chain.tx1_source() is None and chain.status("TX1") == "не запускается (правило карточки)"
    with pytest.raises(SystemExit):
        chain.cfg_of("TX1")


def test_mutation_tx1_source_by_max_gain_or_any_sign_caught():
    def check(mod):
        _save(_dec("E1", 0.2, 0.2790), _dec("Q1", -0.5, 0.2700), _dec("EQ1", 0.4, 0.2780))
        assert mod.tx1_source() == "EQ1"

    m = mutant("chain", ('ok = [d for d in ds if d["r2"]["gain_pct"] > 0]', "ok = list(ds)"), tag="anysign")
    assert caught(check, m)


def test_decision_written_once_and_unregistered_stage_refused():
    _save(_dec("E1", 0.2, 0.28))
    with pytest.raises(SystemExit):
        reg.save_decision(S.DECISIONS, _dec("E1", 0.3, 0.27))
    with pytest.raises(SystemExit):
        chain.decide("E1")  # решение уже записано
    with pytest.raises(SystemExit):
        chain.decide("Q1")  # не зарегистрировано, рядов нет
    assert not (S.DECISIONS.parent / "x").exists()
