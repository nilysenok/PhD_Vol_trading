"""LEST HJ1: регистрация 12 пар до счёта и запись результатов — только через `common/reestr.py`; тесты пишут во временный реестр (класс № 226), боевой `REESTR.csv` не трогают.
Мутанты: счёт без регистрации (`--run` отказывает до расчёта), частичная регистрация, повторная регистрация, результат без регистрации, карточка правилась после регистрации, ряд записан раньше регистрации."""
from __future__ import annotations

import os
import time

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_hj1 import reg, run, spec as S


@pytest.fixture()
def tmp_reg(tmp_path, monkeypatch):
    p = tmp_path / "REESTR.csv"
    monkeypatch.setattr(S, "inputs_sha", lambda: "f" * 64)  # без хэширования большого файла признаков
    monkeypatch.setattr(reestr, "REESTR", p)  # `reg.rows` читает реестр по умолчанию в момент вызова
    monkeypatch.setattr(S, "OUT", tmp_path / "ser")  # боевые ряды и выходы листа тесты не видят (и не пишут)
    monkeypatch.setattr(S, "REZ", tmp_path / "rez")
    S.OUT.mkdir()
    return p


def test_register_all_writes_twelve_pairs_h1_scope_dev_with_card_and_inputs_sha(tmp_reg):
    ids = reg.register_all(tmp_reg)
    rs = reestr.read(tmp_reg)
    assert ids == [s.id for s in S.STEPS] and len(rs) == 12 and {r["kind"] for r in rs} == {"reg"}
    assert {r["h"] for r in rs} == {"1"} and {r["scope"] for r in rs} == {"dev"} and {r["team"] for r in rs} == {"LEST"}
    assert len({r["params_sha"] for r in rs}) == 12 and len({r["id"] for r in rs}) == 12
    assert all(f"карточка {S.card_sha()[:16]}" in r["note"] and "входы ffffffffffffffff" in r["note"] for r in rs)
    assert all(r["code_sha"] == S.code_sha() for r in rs)
    assert not any(r["id"].endswith(".K1E1") or r["id"].endswith(".Cj") for r in rs)  # S13 есть в реестре выпуска, S14 не регистрируется


def test_n_program_grows_by_twelve_pairs(tmp_reg, tmp_path):
    prior = tmp_path / "N_PRIOR.csv"
    prior.write_text("n,in_n\n100,yes\n7,no\n", encoding="utf-8")
    before = reestr.n_program(tmp_reg, prior)
    reg.register_all(tmp_reg)
    assert reestr.n_program(tmp_reg, prior) == before + 12 == 112
    assert reg.counts(tmp_reg, prior) == {"all": 12, "reg": 12, "res": 0, "n_program": 112}


def test_second_registration_is_refused_and_writes_nothing(tmp_reg):
    reg.register_all(tmp_reg)
    with pytest.raises(SystemExit):
        reg.register_all(tmp_reg)
    assert len(reestr.read(tmp_reg)) == 12


def test_partial_registration_is_refused_before_first_write(tmp_reg):
    s = S.by_name("DJ")
    reestr.register(s.id, "LEST", "x", "dev", "c", "p", path=tmp_reg, h=1)
    with pytest.raises(SystemExit):
        reg.register_all(tmp_reg)
    assert len(reestr.read(tmp_reg)) == 1  # частичной регистрации не бывает


def test_record_requires_registration_and_is_single(tmp_reg):
    s = S.by_name("E2")
    with pytest.raises(reestr.RegistryError):
        reg.record(s, 0.3, tmp_reg)
    reg.register_all(tmp_reg)
    reg.record(s, 0.28474, tmp_reg)
    with pytest.raises(reestr.RegistryError):
        reg.record(s, 0.28474, tmp_reg)
    res = [r for r in reestr.read(tmp_reg) if r["kind"] == "res"]
    assert len(res) == 1 and res[0]["id"] == s.id and float(res[0]["qlike_dev"]) == 0.28474


def test_run_refuses_before_any_computation_when_not_registered(tmp_reg, monkeypatch):
    calls = []
    monkeypatch.setattr(run.calc, "series_of", lambda *a, **k: calls.append(a))
    with pytest.raises(SystemExit):
        run.cmd_run()
    assert calls == []  # счёт не начат: мутант «счёт без регистрации» пойман


def test_mutant_run_without_need_registered_would_compute(tmp_reg, monkeypatch):
    """Контроль самого теста: если бы проверка регистрации отсутствовала, `series_of` был бы вызван."""
    calls = []
    monkeypatch.setattr(run.calc, "series_of", lambda *a, **k: calls.append(a) or (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(run.reg, "need_registered", lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        run.cmd_run()
    assert len(calls) == 1


def test_check_flags_card_changed_after_registration_and_missing_pairs(tmp_reg, monkeypatch):
    assert any("регистраций 0" in b for b in reg.check(tmp_reg))
    reg.register_all(tmp_reg)
    assert reg.check(tmp_reg) == []
    monkeypatch.setattr(S, "card_sha", lambda: "0" * 64)
    assert sum("sha карточки" in b for b in reg.check(tmp_reg)) == 12


def test_check_flags_series_written_before_registration(tmp_reg):
    p = S.series_path("DJ", "dev")
    p.write_bytes(b"x")
    os.utime(p, (time.time() - 3600, time.time() - 3600))  # ряд на час старше регистрации
    reg.register_all(tmp_reg)
    bad = reg.check(tmp_reg)
    assert any("DJ" in b and "раньше регистрации" in b for b in bad)
    os.utime(p, (time.time() + 60, time.time() + 60))
    reg.record(S.by_name("DJ"), 0.3, tmp_reg)
    assert not any("DJ" in b for b in reg.check(tmp_reg))


def test_unknown_flag_refuses_without_write(capsys):
    assert run.main(["--help"]) == 2 and run.main(["--run", "x"]) == 2 and run.main(["--regster"]) == 2
