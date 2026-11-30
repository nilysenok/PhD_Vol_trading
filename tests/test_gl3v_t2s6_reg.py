"""T2S6: регистрация до счёта (№ 214), ключ кэша со спецификацией (min_child_weight, reg_lambda, subsample, рамка, сдвиг, зёрна), `code_sha` по замыканию, отказ без регистрации, full только принятым, порядок; боевой реестр не пишется."""
from __future__ import annotations

import time
from dataclasses import asdict, replace

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import cli
from models_v2.gl3v.t2s6 import cal, calc, chain, run, spec as S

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
    assert C.register("M50", C.cfg_of("M50"), "x") == 8  # карточка + ряд + шесть калибровок на собственном ряде
    rows = reestr.read()
    assert rows[0]["id"] == "T2S6.CARD" and {r["id"] for r in rows} >= {"T2S6.M50", *{f"T2S6.M50.{v}" for v in VARS}}
    assert {r["h"] for r in rows} == {"22"} and {r["cycle"] for r in rows} == {"S6"} and {r["team"] for r in rows} == {"T2"}
    assert C.register("M50", C.cfg_of("M50"), "x") == 0 and reestr.REESTR.stat().st_size == real
    assert C.register("L30", C.cfg_of("L30"), "x") == 7


def test_calibration_candidate_registers_only_the_railed_variant(tmpreg, C):
    assert C.register("CB", C.cfg_of("CB"), "x") == 3  # карточка + ряд + один вариант KL3r
    assert {r["id"] for r in reestr.read()} == {"T2S6.CARD", "T2S6.CB", "T2S6.CB.KL3r"}
    assert C.need_ids("CB", C.cfg_of("CB")) == ["T2S6.CB", "T2S6.CB.KL3r"]


def test_full_registered_only_after_and_separately_with_stage_key(tmpreg, C):
    c = C.cfg_of("M50")
    C.register("M50", c, "x")
    assert C.register_full("M50", c) == 1 and C.register_full("M50", c) == 0
    assert C.params_sha("M50", c, "dev") != C.params_sha("M50", c, "add")
    C.registered("M50", c, "add")
    with pytest.raises(SystemExit):
        C.registered("L30", C.cfg_of("L30"), "add")


def test_compute_refuses_without_registration_and_writes_nothing(tmpreg, C):
    """Мутант «регистрация после счёта»: расчёт без регистрации отказывает до создания файлов."""
    with pytest.raises(SystemExit):
        run.main(["compute", "M50"])
    assert not C.out.exists()  # каталог выхода случая (временный) не создан


def test_registered_gate_refuses_changed_spec_and_code(tmpreg, C, monkeypatch):
    c = C.cfg_of("M50")
    with pytest.raises(SystemExit):
        C.registered("M50", c)
    C.register("M50", c, "x")
    C.registered("M50", c)
    for bad in (replace(c, mcw=51.0), replace(c, lam=1.0), replace(c, sub=0.9), replace(c, shift=1), replace(c, depth=2)):
        with pytest.raises(SystemExit):
            C.registered("M50", bad)
    monkeypatch.setattr(type(C), "code_sha", lambda self: "x" * 64)
    with pytest.raises(SystemExit):
        C.registered("M50", c)


def test_cache_key_covers_every_changed_hyperparameter_mutation_214():
    """Мутант (№ 214) «ключ без спецификации»: ключи всех кандидатов различны, и каждое из объявленных изменений меняет ключ."""
    keys = {k: S.C.params_sha(k, S.C.cfg_of(k)) for k in S.C.cand}
    assert len(set(keys.values())) == len(S.C.cand)
    c = S.C.cfg_of("M50")
    assert len({S.C.params_sha("M50", x) for x in (c, replace(c, mcw=51.0), replace(c, lam=1.0), replace(c, sub=0.9), replace(c, shift=1), replace(c, seeds=(42, 43)), replace(c, cal=cal.VARIANT), replace(c, fixed=51))}) == 8


def test_cache_key_changes_with_data(monkeypatch):
    k0 = S.C.params_sha("M50", S.C.cfg_of("M50"))
    monkeypatch.setattr("models_v2.gl3v.t2s5.case.keys.data_sha", lambda: "other")
    assert S.C.params_sha("M50", S.C.cfg_of("M50")) != k0


def test_code_sha_covers_closure_files(tmp_path):
    base = S.C.code_sha()
    assert [p.name for p in S.C.code_files] == ["calc.py", "cal.py", "spec.py", "sel.py", "reg.py"]
    for i, p in enumerate(S.C.code_files):
        q = tmp_path / p.name
        q.write_bytes(p.read_bytes() + b"\n# x\n")
        D = replace(S.C, code_files=tuple(q if j == i else r for j, r in enumerate(S.C.code_files)))
        assert D.code_sha() != base, p.name
    assert replace(S.C, engine_sha=lambda: "other").code_sha() != base


def test_candidate_specs_change_exactly_one_thing_from_base():
    for k, (dim, _, ch) in S.CAND.items():
        diff = [f for f in asdict(S.BASE_CFG) if getattr(S.C.cfg_of(k), f) != getattr(S.BASE_CFG, f)]
        assert len(diff) == 1 and diff[0] in ch, (k, diff)
    assert [S.CAND[k][0] for k in S.CAND] == ["SEED", "MCW", "MCW", "MCW", "LAM", "LAM", "LAM", "FIXT", "DET", "CAL"]
    assert S.BASE_CFG.seeds == (42,) and S.CAND["Z10"][2]["seeds"] == tuple(range(42, 52))


def test_full_refused_for_not_accepted_step(tmpreg, C):
    reg.save_decision(C.decisions, {"id": "M50", "accepted": False, "ni": {"loss_pct": 1.0, "upper90_pct": 2.0}, "cfg": asdict(C.cfg_of("M50"))})
    n = len(reestr.read())
    for a in (["full", "M50"], ["fullcalc", "M50"], ["full", "L30"]):
        with pytest.raises(SystemExit):
            run.main(a)
    assert len(reestr.read()) == n


def test_order_violation_and_check_commands_do_not_write(tmpreg, C):
    C.register("M50", C.cfg_of("M50"), "x")
    assert reg.order_violations("T2S6", 22, {"T2S6.M50": time.time() - 3600}, reg.sha_files([C.card])) == ["T2S6.M50: ряд записан раньше регистрации"]
    before = tmpreg.read_bytes()
    assert cli.check_card(C) == 0 and run.check_order() == 0 and tmpreg.read_bytes() == before
    for a in (["--help"], ["--chek-card"], ["register"], ["register", "X9"], ["compute", "M50", "x"], ["decide"], ["control", "x"]):
        assert run.main(a) == 2 and tmpreg.read_bytes() == before


def test_check_card_catches_card_changed_after_registration(tmpreg, C, tmp_path):
    C.register("M50", C.cfg_of("M50"), "x")
    other = tmp_path / "S6_CARD.md"
    other.write_text("другая карточка")
    assert cli.check_card(replace(C, card=other)) == 1


def test_full_registration_without_acceptance_is_an_order_violation(tmpreg, C):
    C.register("M50", C.cfg_of("M50"), "x")
    C.register_full("M50", C.cfg_of("M50"))
    assert chain.dec(C) == {} and run.check_order() == 1


def test_dx_and_ustoj_rows_not_earlier_than_card_are_ok_and_earlier_are_caught(tmpreg, C):
    C.register("M50", C.cfg_of("M50"), "x")
    reestr.register("T2S6.DX", "T2", "S6", "full", "c" * 64, "p" * 64, "диагностика", h=22)
    assert run.check_order() == 0
    rows = reestr.read()
    assert [r["id"] for r in rows][:1] == ["T2S6.CARD"]
