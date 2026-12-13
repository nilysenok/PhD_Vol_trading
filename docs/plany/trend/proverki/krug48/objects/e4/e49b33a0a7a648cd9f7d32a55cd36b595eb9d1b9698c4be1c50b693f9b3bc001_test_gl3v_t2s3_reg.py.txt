"""T2S3: регистрация до счёта (№ 214), ключ кэша со спецификацией и этапом, `code_sha` по замыканию, отказ без регистрации, full только принятым, порядок; боевой реестр не пишется."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s3 import run, spec as S
from models_v2.gl3v.t2s4 import calc, reg


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def test_register_writes_card_series_and_six_calibrations_once_not_to_battle_registry(tmpreg):
    real = reestr.REESTR.stat().st_size
    c = S.cfg_of("D6")
    assert S.register("D6", c, "x") == 8
    rows = reestr.read()
    assert rows[0]["id"] == "T2S3.CARD" and {r["id"] for r in rows} >= {"T2S3.D6", *{f"T2S3.D6.{v}" for v in ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")}}
    assert {r["h"] for r in rows} == {"1"} and {r["cycle"] for r in rows} == {"S3"} and {r["team"] for r in rows} == {"T2"}
    assert S.register("D6", c, "x") == 0 and reestr.REESTR.stat().st_size == real
    assert S.register("D4", S.cfg_of("D4"), "x") == 7


def test_full_registered_only_after_and_separately_with_stage_key(tmpreg):
    c = S.cfg_of("D6")
    S.register("D6", c, "x")
    assert S.register_full("D6", c) == 1 and S.register_full("D6", c) == 0
    assert S.params_sha("D6", c, "dev") != S.params_sha("D6", c, "add")  # этап и годы — в ключе
    S.registered("D6", c, "add")
    with pytest.raises(SystemExit):
        S.registered("D4", S.cfg_of("D4"), "add")  # не зарегистрирована добавка


def test_compute_refuses_without_registration_and_writes_nothing(tmpreg, tmp_path, monkeypatch):
    """Мутант «регистрация после счёта»: расчёт без регистрации отказывает до создания файлов."""
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit):
        run.main(["compute", "D6"])
    assert not (tmp_path / "out").exists()


def test_registered_gate_refuses_changed_spec_and_code(tmpreg, monkeypatch):
    c = S.cfg_of("D6")
    with pytest.raises(SystemExit):
        S.registered("D6", c)
    S.register("D6", c, "x")
    S.registered("D6", c)
    with pytest.raises(SystemExit):
        S.registered("D6", replace(c, depth=5))
    monkeypatch.setattr(S, "code_sha", lambda: "x" * 64)
    with pytest.raises(SystemExit):
        S.registered("D6", c)


def test_cache_key_covers_spec_data_and_card_mutation_without_spec_is_caught(monkeypatch):
    """Мутант (№ 214) «ключ кэша без спецификации»: ключи всех ступеней, глубин, зёрен, ES/фикс. различаются; смена данных меняет ключ."""
    keys = {k: S.params_sha(k, S.cfg_of(k)) for k in S.CAND}
    assert len(set(keys.values())) == len(S.CAND)
    c = S.cfg_of("D6")
    assert len({S.params_sha("D6", x) for x in (c, replace(c, depth=7), replace(c, seeds=(42,)), replace(c, cap=700), replace(c, fixed=120), replace(c, refit=2), replace(c, cols="F1"))}) == 7
    assert S.cal_params_sha("D6", c, "KL1") != S.cal_params_sha("D6", c, "KL2")
    k0 = S.params_sha("D6", c)
    monkeypatch.setattr(S.keys, "data_sha", lambda: "other")
    assert S.params_sha("D6", c) != k0


def test_code_sha_covers_closure_files(tmp_path, monkeypatch):
    names = [p.name for p in S.code_files()]
    assert names == ["spec.py", "chain.py", "calc.py", "sel.py", "reg.py"]
    base = S.code_sha()
    for i, p in enumerate(S.code_files()):
        q = tmp_path / p.name
        q.write_bytes(p.read_bytes() + b"\n# x\n")
        files = [q if j == i else r for j, r in enumerate(S.code_files())]
        monkeypatch.setattr(S, "code_files", lambda files=files: files)
        assert S.code_sha() != base, p.name
        monkeypatch.undo()


def test_full_refused_for_not_accepted_step(monkeypatch, tmpreg):
    from models_v2.gl3v.t2s3 import chain
    monkeypatch.setattr(chain, "load", lambda: [{"id": "D6", "accepted": False, "ni": {"loss_pct": 1.0, "upper90_pct": 2.0}, "cfg": S.cfg_of("D6").__dict__}])
    n = len(reestr.read())
    for a in (["full", "D6"], ["fullcalc", "D6"]):
        with pytest.raises(SystemExit):
            run.main(a)
    assert len(reestr.read()) == n


def test_order_violation_and_check_commands_do_not_write(tmpreg, tmp_path, monkeypatch):
    from models_v2.gl3v.t2s3 import chain
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(chain, "load", lambda: [])  # решений нет: проверка порядка по пустому набору рядов
    S.register("D6", S.cfg_of("D6"), "x")
    card = reg.sha_files([S.CARD])
    assert reg.order_violations("T2S3", 1, {"T2S3.D6": time.time() - 3600}, card) == ["T2S3.D6: ряд записан раньше регистрации"]
    before = tmpreg.read_bytes()
    assert run.check_card() == 0 and run.check_order() == 0 and tmpreg.read_bytes() == before
    for a in (["--help"], ["--chek-card"], ["register"], ["register", "X9"], ["compute", "D6", "x"]):
        assert run.main(a) == 2 and tmpreg.read_bytes() == before


def test_overwrite_refused(tmp_path):
    f = tmp_path / "a.parquet"
    f.write_bytes(b"x")
    with pytest.raises(SystemExit):
        calc.refuse_overwrite([f])
