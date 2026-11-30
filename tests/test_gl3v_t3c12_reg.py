"""T3C12: регистрация до расчёта, ключи (Д5), отказы, решения один раз, правило ветви h1. Боевой реестр и боевые решения тест не пишет (№ 222 (г))."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c12 import chain, fit, spec as S
from tests.gl3v_t3c12_helpers import caught, mutant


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
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "C12_DECISIONS.json")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    return p


def rows(p, h):
    return [r for r in reestr.read(p) if r["kind"] == "reg" and r["h"] == str(h)]


def test_register_writes_card_series_and_calibrations_once_per_h(tmp_reg):
    k22, f22, f1 = S.cfg_of("K22"), S.cfg_of("F22"), S.cfg_of("F1")
    assert S.register("K22", k22) == 1 + 1 + 2 and S.register("K22", k22) == 0
    assert S.register("F22", f22) == 1 + 8 and S.register("F22", f22) == 0
    assert S.register("F1", f1) == 1 + 1 + 9 and S.register("F1", f1) == 0
    assert sorted(r["id"] for r in rows(tmp_reg, 22)) == sorted(["T3c12.CARD", "T3c12.K22", "T3c12.F22"] + [f"T3c12.K22.{v}" for v in S.cals("K22")] + [f"T3c12.F22.{v}" for v in S.cals("F22")])
    assert [r["id"] for r in rows(tmp_reg, 1) if r["id"].endswith(".K1p")] == ["T3c12.F1.K1p"]
    assert all(r["scope"] == "dev" for r in rows(tmp_reg, 22) + rows(tmp_reg, 1))
    assert [r for r in rows(tmp_reg, 22) if r["id"] == "T3c12.CARD"][0]["params_sha"] == reg.sha_files([S.CARD])
    assert S.register_full("F22", f22) == 1 and [r for r in rows(tmp_reg, 22) if r["id"] == "T3c12.F22.full"][0]["scope"] == "full"


def test_key_covers_cfg_scope_card_data_and_klb_constants(monkeypatch):
    keys_ = {S.params_sha(k, S.cfg_of(k)) for k in ("F1", "G1i", "G1g", "G1m", "K1")}
    assert len(keys_) == 5
    base = S.params_sha("F22", S.cfg_of("F22"))
    assert base != S.params_sha("F22", S.cfg_of("F22"), "full") and base != S.params_sha("K22", S.cfg_of("K22"))
    monkeypatch.setattr(keys, "data_sha", lambda: "другие данные")
    assert S.params_sha("F22", S.cfg_of("F22")) != base
    monkeypatch.undo()
    cal_base = S.cal_params_sha("F22", S.cfg_of("F22"), "KLB")
    monkeypatch.setattr(S, "KLB_W", 251)
    assert S.cal_params_sha("F22", S.cfg_of("F22"), "KLB") != cal_base, "константы КЛБ входят в ключ калибровочной пары"
    assert S.cal_params_sha("F22", S.cfg_of("F22"), "KL1") == S.cal_params_sha("F22", S.cfg_of("F22"), "KL1")


def test_mutation_key_without_cfg_caught():
    m = mutant("spec", ('"cfg": asdict(cfg), ', ""), tag="key")
    m.CARD = S.CARD  # копия модуля читает свой путь к карточке

    def check(mod):
        assert mod.params_sha("F1", mod.cfg_of("F1")) != mod.params_sha("F1", mod.cfg_of("G1i"))

    assert not caught(check, S) and caught(check, m)


def test_registered_refuses_missing_wrong_key_and_scope():
    cfg = S.cfg_of("F22")
    with pytest.raises(SystemExit):
        S.registered("F22", cfg)
    S.register("F22", cfg)
    S.registered("F22", cfg)
    with pytest.raises(SystemExit):
        S.registered("F22", S.cfg_of("K22"))
    with pytest.raises(SystemExit):
        S.registered("F22", cfg, "full")


def test_run_series_refuses_without_registration_and_k22_has_no_own_series(tmp_path):
    with pytest.raises(SystemExit):
        fit.run_series("F22", S.cfg_of("F22"), 42, "dev")
    with pytest.raises(AssertionError):
        fit.run_series("K22", S.cfg_of("K22"), 42, "dev")
    assert not list((tmp_path / "out").glob("*")) if (tmp_path / "out").exists() else True


def test_stages_cover_declared_set():
    assert S.ORDER[22] == ("K22", "F22") and S.ORDER[1] == ("K1", "F1", "G1i", "G1g", "G1m")
    assert [S.cfg_of(k).feats for k in S.ORDER[22] + S.ORDER[1]] == ["all", "own", "all", "own", "own+ID", "own+GL", "own+MA"]
    assert not S.own_series("K22") and all(S.own_series(k) for k in S.ORDER[1] + ("F22",))
    assert [p.name for p in S.files("K22", "dev")] == [f"T3c3.NOES.h22.s{s}.parquet" for s in S.SEEDS]
    assert [p.name for p in S.files("K22", "full")] == [f"T3c3.NOES.full.h22.s{s}.parquet" for s in S.SEEDS]
    assert S.es_files("F1", "dev")[0].name == "T3c12.F1.h1.es.s42.parquet" and S.files("F22", "full")[0].name == "T3c12.F22.full.h22.s42.parquet"


def _dec(k, gain, h):
    return {"id": k, "h": h, "r2": {"gain_pct": gain}, "dev": {"M17": 0.5}, "accepted": False}


def _save(*ds):
    for d in ds:
        reg.save_decision(S.DECISIONS, d)


def test_h1_branch_rule_by_sign_of_h22_effects_not_by_acceptance():
    assert [chain.status(k) for k in S.ORDER[1]] == ["ждёт решения K22, F22"] * 5
    _save(_dec("K22", 0.3, 22), _dec("F22", 0.1, 22))
    assert [chain.status(k) for k in S.ORDER[1]] == ["к счёту", "к счёту", "не запускается (правило карточки)", "не запускается (правило карточки)", "не запускается (правило карточки)"]


def test_h1_branch_rule_group_branch_when_f22_not_positive():
    _save(_dec("K22", -0.3, 22), _dec("F22", 0.0, 22))
    st = {k: chain.status(k) for k in S.ORDER[1]}
    assert st["K1"] == "не запускается (правило карточки)" and st["F1"] == "не запускается (правило карточки)"
    assert st["G1i"] == st["G1g"] == st["G1m"] == "к счёту", "эффект ровно 0 — не положительный: ветвь групп"


def test_mutation_branch_rule_any_sign_caught():
    def check(mod):
        _save(_dec("K22", -0.3, 22), _dec("F22", -1.0, 22))
        assert mod.h1_runs("F1") is False and mod.h1_runs("G1m") is True

    m = mutant("chain", ('return g > 0 if k in ("K1", "F1") else g <= 0', 'return True'), tag="anysign")
    assert caught(check, m)


def test_decision_written_once_and_unregistered_stage_refused():
    _save(_dec("F22", 0.2, 22))
    with pytest.raises(SystemExit):
        reg.save_decision(S.DECISIONS, _dec("F22", 0.3, 22))
    with pytest.raises(SystemExit):
        chain.decide("F22")  # решение уже записано
    with pytest.raises(SystemExit):
        chain.decide("K22")  # не зарегистрировано
    with pytest.raises(SystemExit):
        chain.decide("F1")  # ждёт решения h22
