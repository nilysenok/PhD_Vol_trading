"""T2S5: регистрация до счёта (№ 214), ключ кэша со спецификацией и этапом, `code_sha` по замыканию, отказ без регистрации, full только принятым, порядок; боевой реестр не пишется."""
from __future__ import annotations

import time
from dataclasses import asdict, replace

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import calc, cli, lad, run, spec as S

VARS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def case(tmp_path, h: int = 5):
    return replace(S.CASES[h], decisions=tmp_path / f"d{h}.json", out=tmp_path / "out")


def test_register_writes_card_series_and_six_calibrations_once_not_to_battle_registry(tmpreg, tmp_path):
    real, C = reestr.REESTR.stat().st_size, case(tmp_path)
    c = C.cfg_of("F7")
    assert C.register("F7", c, "x") == 8
    rows = reestr.read()
    assert rows[0]["id"] == "T2S5.CARD" and {r["id"] for r in rows} >= {"T2S5.F7", *{f"T2S5.F7.{v}" for v in VARS}}
    assert {r["h"] for r in rows} == {"5"} and {r["cycle"] for r in rows} == {"S5"} and {r["team"] for r in rows} == {"T2"}
    assert C.register("F7", c, "x") == 0 and reestr.REESTR.stat().st_size == real
    assert C.register("F4", C.cfg_of("F4"), "x") == 7


def test_full_registered_only_after_and_separately_with_stage_key(tmpreg, tmp_path):
    C = case(tmp_path)
    c = C.cfg_of("F7")
    C.register("F7", c, "x")
    assert C.register_full("F7", c) == 1 and C.register_full("F7", c) == 0
    assert C.params_sha("F7", c, "dev") != C.params_sha("F7", c, "add")  # этап и годы — в ключе
    C.registered("F7", c, "add")
    with pytest.raises(SystemExit):
        C.registered("F4", C.cfg_of("F4"), "add")  # не зарегистрирована добавка


def test_compute_refuses_without_registration_and_writes_nothing(tmpreg, tmp_path):
    """Мутант «регистрация после счёта»: расчёт без регистрации отказывает до создания файлов."""
    C = case(tmp_path)
    with pytest.raises(SystemExit):
        cli.run_case(C, ["compute", "F7"], calc, run.control)
    assert not C.out.exists()


def test_registered_gate_refuses_changed_spec_and_code(tmpreg, tmp_path, monkeypatch):
    C = case(tmp_path)
    c = C.cfg_of("F7")
    with pytest.raises(SystemExit):
        C.registered("F7", c)
    C.register("F7", c, "x")
    C.registered("F7", c)
    with pytest.raises(SystemExit):
        C.registered("F7", replace(c, depth=2))
    monkeypatch.setattr(type(C), "code_sha", lambda self: "x" * 64)
    with pytest.raises(SystemExit):
        C.registered("F7", c)


def test_cache_key_covers_spec_data_and_card_mutation_without_spec_is_caught(tmp_path, monkeypatch):
    """Мутант (№ 214) «ключ кэша без спецификации»: ключи всех ступеней и изменений спецификации различаются; смена данных меняет ключ."""
    for h in S.HS:
        C = S.CASES[h]
        keys = {k: C.params_sha(k, C.cfg_of(k)) for k in C.cand}
        assert len(set(keys.values())) == len(C.cand)
    C = S.CASES[5]
    c = C.cfg_of("F7")
    assert len({C.params_sha("F7", x) for x in (c, replace(c, depth=2), replace(c, seeds=(42,)), replace(c, cap=700), replace(c, fixed=120), replace(c, refit=2), replace(c, cols="F1"), replace(c, hp="json"))}) == 8
    assert C.cal_params_sha("F7", c, "KL1") != C.cal_params_sha("F7", c, "KL2")
    k0 = C.params_sha("F7", c)
    monkeypatch.setattr("models_v2.gl3v.t2s5.case.keys.data_sha", lambda: "other")
    assert C.params_sha("F7", c) != k0


def test_code_sha_covers_closure_files(tmp_path, monkeypatch):
    C = S.CASES[5]
    assert [p.name for p in C.code_files] == ["case.py", "spec.py", "calc.py", "lad.py", "sel.py", "reg.py"]
    base = C.code_sha()
    for i, p in enumerate(C.code_files):
        q = tmp_path / p.name
        q.write_bytes(p.read_bytes() + b"\n# x\n")
        D = replace(C, code_files=tuple(q if j == i else r for j, r in enumerate(C.code_files)))
        assert D.code_sha() != base, p.name
    assert replace(C, engine_sha=lambda: "other").code_sha() != base  # ядро XGBoost (`t2.steps`) — в замыкании


def test_full_refused_for_not_accepted_step(tmpreg, tmp_path):
    C = case(tmp_path)
    reg.save_decision(C.decisions, {"id": "F7", "accepted": False, "ni": {"loss_pct": 1.0, "upper90_pct": 2.0}, "cfg": asdict(C.cfg_of("F7"))})
    n = len(reestr.read())
    for a in (["full", "F7"], ["fullcalc", "F7"], ["full", "F4"]):
        with pytest.raises(SystemExit):
            cli.run_case(C, a, calc, run.control)
    assert len(reestr.read()) == n


def test_order_violation_and_check_commands_do_not_write(tmpreg, tmp_path):
    C = case(tmp_path)
    C.register("F7", C.cfg_of("F7"), "x")
    assert reg.order_violations("T2S5", 5, {"T2S5.F7": time.time() - 3600}, reg.sha_files([C.card])) == ["T2S5.F7: ряд записан раньше регистрации"]
    before = tmpreg.read_bytes()
    assert cli.check_card(C) == 0 and cli.check_order(C) == 0 and tmpreg.read_bytes() == before
    for a in (["--help"], ["--chek-card"], ["register"], ["register", "5"], ["register", "5", "X9"], ["compute", "5", "F7", "x"], ["compute", "7", "F7"], ["decide", "5"]):
        assert run.main(a) == 2 and tmpreg.read_bytes() == before


def test_check_card_catches_card_changed_after_registration(tmpreg, tmp_path):
    C = case(tmp_path)
    C.register("F7", C.cfg_of("F7"), "x")
    other = tmp_path / "S5_CARD.md"
    other.write_text("другая карточка")
    assert cli.check_card(replace(C, card=other)) == 1


def test_full_registration_without_acceptance_is_an_order_violation(tmpreg, tmp_path):
    C = case(tmp_path)
    C.register("F7", C.cfg_of("F7"), "x")
    C.register_full("F7", C.cfg_of("F7"))
    assert lad.dec(C) == {} and cli.check_order(C) == 1  # full есть, принятия нет
