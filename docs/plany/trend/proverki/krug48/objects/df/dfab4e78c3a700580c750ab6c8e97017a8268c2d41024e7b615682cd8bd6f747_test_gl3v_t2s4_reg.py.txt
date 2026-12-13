"""T2S4: регистрация до счёта (№ 214), ключ кэша со спецификацией, `code_sha` по замыканию, отказ перезаписи ряда, порядок «регистрация раньше ряда»; боевой реестр не пишется."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import calc, reg, run, spec as S


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def test_register_writes_card_series_and_six_calibrations_once_and_not_to_battle_registry(tmpreg):
    real = reestr.REESTR.stat().st_size
    c = S.cfg_of("D3")
    assert S.register("D3", c) == 8
    ids = [r["id"] for r in reestr.read()]
    assert ids[0] == "T2S4.CARD" and "T2S4.D3" in ids and {f"T2S4.D3.{v}" for v in ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")} <= set(ids)
    assert {r["scope"] for r in reestr.read() if r["id"] == "T2S4.D3"} == {"full"} and {r["team"] for r in reestr.read()} == {"T2"} and {r["cycle"] for r in reestr.read()} == {"S4"}
    assert S.register("D3", c) == 0 and len(reestr.read()) == 8 and reestr.REESTR.stat().st_size == real
    assert S.register("D1", S.cfg_of("D1")) == 7  # карточка одна


def test_compute_refuses_without_registration_and_writes_nothing(tmpreg, tmp_path, monkeypatch):
    """Мутант «регистрация после счёта»: расчёт без регистрации отказывает до создания каталога и файлов."""
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit):
        run.main(["compute", "D3"])
    assert not (tmp_path / "out").exists()


def test_registered_gate_refuses_changed_spec_and_changed_code(tmpreg, monkeypatch):
    c = S.cfg_of("D3")
    with pytest.raises(SystemExit):
        S.registered("D3", c)
    S.register("D3", c)
    S.registered("D3", c)
    with pytest.raises(SystemExit):
        S.registered("D3", replace(c, depth=4))  # мутация: параметры изменены после регистрации
    monkeypatch.setattr(S, "code_sha", lambda: "x" * 64)
    with pytest.raises(SystemExit):
        S.registered("D3", c)  # код изменён после регистрации


def test_cache_key_covers_full_specification_mutation_without_spec_is_caught():
    """Мутант (№ 214) «ключ кэша без спецификации»: ключи разных ступеней, глубин, зёрен и входов обязаны различаться."""
    keys = {k: S.params_sha(k, S.cfg_of(k)) for k in ("D3", "D1", "S1")}
    assert len(set(keys.values())) == 3 and S.params_sha("D3", S.cfg_of("D3")) == keys["D3"]
    c = S.cfg_of("D3")
    assert len({S.params_sha("D3", x) for x in (c, replace(c, depth=2), replace(c, seeds=(42,)), replace(c, cols="ALL"), replace(c, refit=1), replace(c, cap=50))}) == 6
    assert S.cal_params_sha("D3", c, "KL1") != S.cal_params_sha("D3", c, "KL2") != S.cal_params_sha("D1", S.cfg_of("D1"), "KL2")


def test_cache_key_covers_data_and_card(monkeypatch):
    c, k0 = S.cfg_of("D3"), S.params_sha("D3", S.cfg_of("D3"))
    monkeypatch.setattr(S.keys, "data_sha", lambda: "other")
    assert S.params_sha("D3", c) != k0


def test_code_sha_covers_closure_files(tmp_path, monkeypatch):
    """code_sha по замыканию: изменение любого файла замыкания меняет sha; список — calc, sel, reg, spec, chain, diag."""
    names = [p.name for p in S.code_files()]
    assert names == ["calc.py", "sel.py", "reg.py", "spec.py", "chain.py", "diag.py"]
    base = S.code_sha()
    for i, p in enumerate(S.code_files()):
        q = tmp_path / p.name
        q.write_bytes(p.read_bytes() + b"\n# x\n")
        files = [q if j == i else r for j, r in enumerate(S.code_files())]
        monkeypatch.setattr(S, "code_files", lambda files=files: files)
        assert S.code_sha() != base, p.name
        monkeypatch.undo()


def test_overwrite_of_existing_series_is_refused(tmp_path):
    f = tmp_path / "a.parquet"
    f.write_bytes(b"x")
    with pytest.raises(SystemExit):
        calc.refuse_overwrite([f])
    assert f.read_bytes() == b"x"
    calc.refuse_overwrite([tmp_path / "none.parquet"])


def test_order_violation_series_written_before_registration(tmpreg):
    S.register("D3", S.cfg_of("D3"))
    card = reg.sha_files([S.CARD])
    assert reg.order_violations("T2S4", 22, {"T2S4.D3": time.time() + 5}, card) == []
    assert reg.order_violations("T2S4", 22, {"T2S4.D3": time.time() - 3600}, card) == ["T2S4.D3: ряд записан раньше регистрации"]
    assert reg.order_violations("T2S4", 22, {}, "bad") == ["sha карточки не совпал"]


def test_check_commands_do_not_write(tmpreg, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path / "out")  # рядов нет: порядок проверяется по пустому набору
    S.register("D3", S.cfg_of("D3"))
    before = tmpreg.read_bytes()
    assert run.check_card() == 0 and run.check_order() == 0
    assert tmpreg.read_bytes() == before
    for a in (["--help"], ["--chek-card"], ["register"], ["register", "X9"], ["compute", "D3", "x"]):
        assert run.main(a) == 2 and tmpreg.read_bytes() == before


def test_decisions_are_written_once(tmp_path):
    p = tmp_path / "d.json"
    reg.save_decision(p, {"id": "D3", "accepted": True})
    with pytest.raises(SystemExit):
        reg.save_decision(p, {"id": "D3", "accepted": False})
    assert [d["accepted"] for d in reg.load_decisions(p)] == [True]
