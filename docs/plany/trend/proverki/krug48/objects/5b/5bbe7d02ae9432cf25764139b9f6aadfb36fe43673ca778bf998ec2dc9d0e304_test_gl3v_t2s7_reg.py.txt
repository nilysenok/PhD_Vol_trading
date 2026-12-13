"""T2S7: регистрация до счёта (№ 214), ключ кэша со спецификацией (потолок, зёрна), `code_sha` по замыканию, отказ без регистрации, full только принятым, порядок; боевой реестр не пишется."""
from __future__ import annotations

import time
from dataclasses import asdict, replace

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import cli
from models_v2.gl3v.t2s7 import dec, run, spec as S

VARS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


@pytest.fixture
def C(tmp_path, monkeypatch):
    c = replace(S.C, decisions=tmp_path / "d.json", out=tmp_path / "out")
    monkeypatch.setattr(S, "C", c)
    return c


def test_register_writes_card_series_and_six_calibrations_once_not_to_battle_registry(tmpreg, C):
    real = reestr.REESTR.stat().st_size
    assert C.register("E80", C.cfg_of("E80"), "x") == 8  # карточка + ряд + шесть калибровок на собственном ряде
    rows = reestr.read()
    assert rows[0]["id"] == "T2S7.CARD" and {r["id"] for r in rows} >= {"T2S7.E80", *{f"T2S7.E80.{v}" for v in VARS}}
    assert {r["h"] for r in rows} == {"22"} and {r["cycle"] for r in rows} == {"S7"} and {r["team"] for r in rows} == {"T2"}
    assert C.register("E80", C.cfg_of("E80"), "x") == 0 and reestr.REESTR.stat().st_size == real
    assert C.register("E120", C.cfg_of("E120"), "x") == 7


def test_full_registered_only_after_and_separately_with_stage_key(tmpreg, C):
    c = C.cfg_of("E80")
    C.register("E80", c, "x")
    assert C.register_full("E80", c) == 1 and C.register_full("E80", c) == 0
    assert C.params_sha("E80", c, "dev") != C.params_sha("E80", c, "add")
    C.registered("E80", c, "add")
    with pytest.raises(SystemExit):
        C.registered("E120", C.cfg_of("E120"), "add")


def test_compute_refuses_without_registration_and_writes_nothing(tmpreg, C):
    """Мутант «регистрация после счёта»: расчёт без регистрации отказывает до создания файлов."""
    with pytest.raises(SystemExit):
        run.main(["compute", "E80"])
    assert not C.out.exists()


def test_registered_gate_refuses_changed_spec_and_code(tmpreg, C, monkeypatch):
    c = C.cfg_of("E80")
    with pytest.raises(SystemExit):
        C.registered("E80", c)
    C.register("E80", c, "x")
    C.registered("E80", c)
    for bad in (replace(c, cap=81), replace(c, cap=51), replace(c, seeds=(42,)), replace(c, depth=2), replace(c, mcw=50.0)):
        with pytest.raises(SystemExit):
            C.registered("E80", bad)
    monkeypatch.setattr(type(C), "code_sha", lambda self: "x" * 64)
    with pytest.raises(SystemExit):
        C.registered("E80", c)


def test_cache_key_covers_cap_seeds_and_data_mutation_214(monkeypatch):
    """Мутант (№ 214) «ключ без спецификации»: ключи кандидатов различны, потолок и зёрна меняют ключ, данные — тоже."""
    keys = {k: S.C.params_sha(k, S.C.cfg_of(k)) for k in S.C.cand}
    assert len(set(keys.values())) == len(S.C.cand)
    c = S.C.cfg_of("E80")
    assert len({S.C.params_sha("E80", x) for x in (c, replace(c, cap=81), replace(c, cap=51), replace(c, seeds=(42, 43)))}) == 4
    k0 = S.C.params_sha("E80", c)
    monkeypatch.setattr("models_v2.gl3v.t2s5.case.keys.data_sha", lambda: "other")
    assert S.C.params_sha("E80", c) != k0


def test_cache_key_covers_decision_rule_state():
    """Правило принятия (A1–A7, порог, окно) — в ключе: смена порога меняет ключ ряда."""
    c = S.C.cfg_of("E80")
    assert S.C.params_sha("E80", c) != replace(S.C, state={**S.C.state, "thr": 0.5}).params_sha("E80", c)


def test_code_sha_covers_closure_files_including_rule_and_decision(tmp_path):
    base = S.C.code_sha()
    assert [p.name for p in S.C.code_files] == ["calc.py", "calc.py", "spec.py", "dec.py", "sel.py", "reg.py", "rule.py"]
    for i, p in enumerate(S.C.code_files):
        q = tmp_path / f"{i}_{p.name}"
        q.write_bytes(p.read_bytes() + b"\n# x\n")
        D = replace(S.C, code_files=tuple(q if j == i else r for j, r in enumerate(S.C.code_files)))
        assert D.code_sha() != base, p.name
    assert replace(S.C, engine_sha=lambda: "other").code_sha() != base


def test_full_refused_for_not_accepted_step(tmpreg, C):
    reg.save_decision(C.decisions, {"id": "E80", "accepted": False, "cfg": asdict(C.cfg_of("E80"))})
    n = len(reestr.read())
    for a in (["full", "E80"], ["fullcalc", "E80"], ["full", "E120"]):
        with pytest.raises(SystemExit):
            run.main(a)
    assert len(reestr.read()) == n


def test_order_violation_and_check_commands_do_not_write(tmpreg, C):
    C.register("E80", C.cfg_of("E80"), "x")
    assert reg.order_violations("T2S7", 22, {"T2S7.E80": time.time() - 3600}, reg.sha_files([C.card])) == ["T2S7.E80: ряд записан раньше регистрации"]
    before = tmpreg.read_bytes()
    assert cli.check_card(C) == 0 and run.check_order() == 0 and tmpreg.read_bytes() == before
    for a in (["--help"], ["--chek-card"], ["register"], ["register", "X9"], ["compute", "E80", "x"], ["decide"], ["control", "x"], ["winner", "x"]):
        assert run.main(a) == 2 and tmpreg.read_bytes() == before


def test_check_card_catches_card_changed_after_registration(tmpreg, C, tmp_path):
    C.register("E80", C.cfg_of("E80"), "x")
    other = tmp_path / "S7_CARD.md"
    other.write_text("другая карточка")
    assert cli.check_card(replace(C, card=other)) == 1


def test_full_registration_without_acceptance_is_an_order_violation(tmpreg, C):
    C.register("E80", C.cfg_of("E80"), "x")
    C.register_full("E80", C.cfg_of("E80"))
    assert dec.dec(C) == {} and run.check_order() == 1


def test_registration_of_both_candidates_precedes_any_series_in_status(tmpreg, C):
    assert dec.next_ids(C) == ["E80", "E120"]  # обе ступени к счёту сразу: сетка объявлена до счёта, лестницы нет
