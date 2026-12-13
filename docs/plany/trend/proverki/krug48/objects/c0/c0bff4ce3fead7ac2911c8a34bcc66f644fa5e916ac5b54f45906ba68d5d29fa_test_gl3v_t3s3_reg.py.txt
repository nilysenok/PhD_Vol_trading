"""T3S3: регистрация до счёта (№ 214), ключ кэша со спецификацией (n, ES, состав обучения, расписание, зёрна), `code_sha` по замыканию, отказ перезаписи, full только принятым; боевой реестр не пишется."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3s3 import chain, fit, run, spec as S


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def test_register_card_series_six_calibrations_once_abl_without_calibrations(tmpreg):
    real = reestr.REESTR.stat().st_size
    c = S.cfg_of("G250")
    assert S.register("G250", c) == 8
    rows = reestr.read()
    assert rows[0]["id"] == "T3S3.CARD" and {r["id"] for r in rows} >= {"T3S3.h5.G250", *{f"T3S3.h5.G250.{v}" for v in ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")}}
    assert {r["h"] for r in rows} == {"5"} and {r["cycle"] for r in rows} == {"S3"} and {r["team"] for r in rows} == {"T3"}
    assert S.register("G250", c) == 0 and reestr.REESTR.stat().st_size == real
    assert S.register("ABL", S.cfg_of("ABL")) == 1  # диагностика: одна пара, без калибровок
    assert S.register("S1", S.cfg_of("S1", True)) == 7


def test_full_registered_after_and_separately(tmpreg):
    c = S.cfg_of("G250")
    S.register("G250", c)
    assert S.register_full("G250", c) == 1 and S.register_full("G250", c) == 0
    assert "T3S3.h5.G250.full" in {r["id"] for r in reestr.read()} and {r["scope"] for r in reestr.read() if r["id"].endswith(".full")} == {"full"}
    S.registered("G250", c, "add")
    with pytest.raises(SystemExit):
        S.registered("S1", S.cfg_of("S1", True), "add")


def test_compute_refuses_without_registration_and_writes_nothing(tmpreg, tmp_path, monkeypatch):
    """Мутант «регистрация после счёта» (№ 214): расчёт без регистрации отказывает до создания файлов."""
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit):
        run.main(["compute", "G250"])
    assert not (tmp_path / "out").exists()


def test_registered_gate_refuses_changed_spec_and_code(tmpreg, monkeypatch):
    c = S.cfg_of("G250")
    with pytest.raises(SystemExit):
        S.registered("G250", c)
    S.register("G250", c)
    S.registered("G250", c)
    with pytest.raises(SystemExit):
        S.registered("G250", replace(c, n=251))
    monkeypatch.setattr(S, "code_sha", lambda: "x" * 64)
    with pytest.raises(SystemExit):
        S.registered("G250", c)


def test_cache_key_covers_specification_mutation_without_spec_is_caught(monkeypatch):
    """Мутант (№ 214) «ключ кэша без спецификации»: n, отсутствие ES, состав обучения, расписание якорей, зёрна, этап и данные меняют ключ."""
    c = S.cfg_of("G250")
    variants = (c, replace(c, n=251), replace(c, n=None, train="es"), replace(c, train="fit"), replace(c, refit=1), replace(c, refit=4), replace(c, seeds=(42,)))
    assert len({S.params_sha("G250", x) for x in variants}) == len(variants)
    assert S.params_sha("G250", c, "dev") != S.params_sha("G250", c, "add") and S.cal_params_sha("G250", c, "KL1") != S.cal_params_sha("G250", c, "KL2")
    assert S.params_sha("G250", c) != S.params_sha("ABL", S.cfg_of("ABL")) != S.params_sha("S1", S.cfg_of("S1", True))
    k0 = S.params_sha("G250", c)
    monkeypatch.setattr(S.keys, "data_sha", lambda: "other")
    assert S.params_sha("G250", c) != k0


def test_code_sha_covers_closure_files(tmp_path, monkeypatch):
    names = [p.name for p in S.code_files()]
    assert names == ["spec.py", "fit.py", "chain.py", "sel.py", "reg.py"]
    base = S.code_sha()
    for i, p in enumerate(S.code_files()):
        q = tmp_path / p.name
        q.write_bytes(p.read_bytes() + b"\n# x\n")
        files = [q if j == i else r for j, r in enumerate(S.code_files())]
        monkeypatch.setattr(S, "code_files", lambda files=files: files)
        assert S.code_sha() != base, p.name
        monkeypatch.undo()


def test_overwrite_refused(tmp_path):
    f = tmp_path / "a.parquet"
    f.write_bytes(b"x")
    with pytest.raises(SystemExit):
        fit.refuse_overwrite([f])
    assert f.read_bytes() == b"x"


def test_full_refused_for_not_accepted_step(monkeypatch, tmpreg):
    monkeypatch.setattr(chain, "load", lambda: [{"id": "G250", "accepted": False, "ni": {"loss_pct": 1.0, "upper90_pct": 2.0}, "cfg": S.cfg_of("G250").__dict__}])
    n = len(reestr.read())
    for a in (["full", "G250"], ["fullcalc", "G250"], ["full", "S1"]):
        with pytest.raises(SystemExit):
            run.main(a)
    assert len(reestr.read()) == n


def test_order_violation_and_check_commands_do_not_write(tmpreg, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    S.register("G250", S.cfg_of("G250"))
    card = reg.sha_files([S.CARD])
    assert reg.order_violations("T3S3", 5, {"T3S3.h5.G250": time.time() - 3600}, card) == ["T3S3.h5.G250: ряд записан раньше регистрации"]
    before = tmpreg.read_bytes()
    assert run.check_card() == 0 and run.check_order() == 0 and tmpreg.read_bytes() == before
    for a in (["--help"], ["--chek-card"], ["register"], ["register", "X9"], ["compute", "G250", "x"]):
        assert run.main(a) == 2 and tmpreg.read_bytes() == before
