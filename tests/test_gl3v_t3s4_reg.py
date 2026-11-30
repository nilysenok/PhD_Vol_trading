"""T3S4: регистрация до счёта (№ 214), ключ кэша, `code_sha` по замыканию, отказ без регистрации, имена рядов по канону каталога T3, full только принятым, порядок; боевой реестр не пишется."""
from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import cli, lad
from models_v2.gl3v.t3s4 import fit, run, spec as S


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def case(tmp_path):
    return replace(S.C, decisions=tmp_path / "d.json", out=tmp_path / "out")


def test_register_card_series_six_calibrations_once_not_to_battle_registry(tmpreg, tmp_path):
    real, C = reestr.REESTR.stat().st_size, case(tmp_path)
    c = C.cfg_of("F20")
    assert C.register("F20", c, "x") == 8
    rows = reestr.read()
    assert rows[0]["id"] == "T3S4.CARD" and {r["id"] for r in rows} >= {"T3S4.h5.F20", *{f"T3S4.h5.F20.{v}" for v in ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")}}
    assert {r["h"] for r in rows} == {"5"} and {r["cycle"] for r in rows} == {"S4"} and {r["team"] for r in rows} == {"T3"}
    assert C.register("F20", c, "x") == 0 and reestr.REESTR.stat().st_size == real


def test_series_names_follow_t3_catalog_canon(tmp_path):
    C = case(tmp_path)
    assert C.files("F20", "dev", (42,))[0].name == "T3S4.h5.F20.h5.s42.parquet" and C.files("F20", "add", (42,))[0].name == "T3S4.h5.F20.full.h5.s42.parquet"
    assert C.rid("S1") == "T3S4.h5.S1" and C.rid("K2") == "T3S4.h5.K2"


def test_compute_refuses_without_registration_and_writes_nothing(tmpreg, tmp_path):
    C = case(tmp_path)
    with pytest.raises(SystemExit):
        cli.run_case(C, ["compute", "F20"], fit, run.control)
    assert not C.out.exists()


def test_registered_gate_refuses_changed_spec_and_code(tmpreg, tmp_path):
    C = case(tmp_path)
    c = C.cfg_of("GF150")
    with pytest.raises(SystemExit):
        C.registered("GF150", c)
    C.register("GF150", c, "x")
    C.registered("GF150", c)
    with pytest.raises(SystemExit):
        C.registered("GF150", replace(c, n=151))
    with pytest.raises(SystemExit):
        replace(C, engine_sha=lambda: "other").registered("GF150", c)


def test_cache_key_covers_spec_and_stage(monkeypatch):
    """Мутант (№ 214) «ключ без спецификации»: ключи всех ступеней различаются, группа, n, режим обучения, зёрна и этап — в ключе; смена данных меняет ключ."""
    C = S.C
    assert len({C.params_sha(k, C.cfg_of(k)) for k in C.cand}) == len(C.cand)
    c = C.cfg_of("F20")
    assert len({C.params_sha("F20", x) for x in (c, replace(c, cols="F19"), replace(c, n=100, train="fit"), replace(c, seeds=(42,)), replace(c, refit=4))}) == 5
    assert C.params_sha("F20", c, "dev") != C.params_sha("F20", c, "add")
    k0 = C.params_sha("F20", c)
    monkeypatch.setattr("models_v2.gl3v.t2s5.case.keys.data_sha", lambda: "other")
    assert C.params_sha("F20", c) != k0


def test_code_sha_covers_closure_files(tmp_path):
    C = S.C
    assert [p.name for p in C.code_files] == ["spec.py", "fit.py", "case.py", "lad.py", "sel.py", "reg.py"]
    base = C.code_sha()
    for i, p in enumerate(C.code_files):
        q = tmp_path / p.name
        q.write_bytes(p.read_bytes() + b"\n# x\n")
        assert replace(C, code_files=tuple(q if j == i else r for j, r in enumerate(C.code_files))).code_sha() != base, p.name


def test_full_refused_for_not_accepted_step_and_check_commands_do_not_write(tmpreg, tmp_path):
    C = case(tmp_path)
    reg.save_decision(C.decisions, {"id": "F20", "accepted": False, "ni": {"loss_pct": 1.0, "upper90_pct": 2.0}, "cfg": asdict(C.cfg_of("F20"))})
    C.register("F20", C.cfg_of("F20"), "x")
    before = tmpreg.read_bytes()
    for a in (["full", "F20"], ["fullcalc", "F20"], ["full", "F19"]):
        with pytest.raises(SystemExit):
            cli.run_case(C, a, fit, run.control)
    assert cli.check_card(C) == 0 and cli.check_order(C) == 0 and tmpreg.read_bytes() == before
    for a in (["--help"], ["--chek-card"], ["register"], ["register", "X9"], ["compute", "F20", "x"]):
        assert run.main(a) == 2 and tmpreg.read_bytes() == before


def test_decide_refused_when_not_due_or_without_registration_writes_nothing(tmpreg, tmp_path):
    C = case(tmp_path)
    for k in ("F19", "GF150", "F20"):
        with pytest.raises(SystemExit):
            lad.decide(C, k)  # F19, GF150 — не к счёту; F20 — нет регистрации
    assert not C.decisions.exists()


def test_decide_uses_all_three_seeds_not_first_mutation_221a(tmpreg, tmp_path, monkeypatch):
    """Мутант «одно зерно вместо среднего» (№ 221 а): число кадров короче числа зёрен спецификации — решение отказывает до записи."""
    C = case(tmp_path)
    C.register("F20", C.cfg_of("F20"), "x")
    C.out.mkdir()
    for p in C.files("F20", "dev"):
        p.write_bytes(b"x")
    monkeypatch.setattr(lad.sel, "raw_frames", lambda files, h: [None])
    with pytest.raises(SystemExit, match="221"):
        lad.decide(C, "F20")
    assert not C.decisions.exists()
