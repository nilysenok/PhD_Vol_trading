"""T1 цикл 9: запуск — неизвестный флаг без записи, регистрация 8 пар до расчёта, отказ full без принятых, изоляция боевого реестра, ряды не раньше регистрации."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c9 import c9_run as R, c9_spec as S, c9_tables as TB

REAL = reestr.REESTR


def _real_lines() -> int:
    return len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """Изолированный реестр и решения (урок C6: тест отказа записал пару в боевой реестр)."""
    monkeypatch.setattr(R, "REG_PATH", tmp_path / "REESTR.csv")
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    monkeypatch.setattr(R, "DEC_HARC", tmp_path / "harc_decision.json")
    monkeypatch.setattr(S, "DOCS", tmp_path)
    return tmp_path


def test_unknown_flag_refused_without_any_write(iso):
    n = _real_lines()
    assert R.main(["--help"]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main([]) == 2 and R.main(["--chek"]) == 2
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n


def test_register_eight_pairs_once_all_h22_dev(iso):
    assert R.main(["--reg"]) == 0
    rows = reestr.read(R.REG_PATH)
    assert len(rows) == 8 == len(S.ITEMS) + 1 and {r["h"] for r in rows} == {"22"} and {r["scope"] for r in rows} == {"dev"}
    assert {r["id"] for r in rows} == {S.PFX + i for i in S.ITEMS} | {S.PFX + "HARC22-D"}
    assert R.register_dev() == 0 and len(reestr.read(R.REG_PATH)) == 8  # повтор не дублирует
    assert {r["code_sha"] for r in rows} == {S.code_sha()} and {r["params_sha"] for r in rows} == {S.card_sha()}


def test_seven_pairs_of_the_cycle_are_two_select_and_five_controls():
    assert [i for i, r in S.ITEMS.items() if r == "select"] == ["I1", "I2"] and sum(r == "control" for r in S.ITEMS.values()) == 5 and len(S.ITEMS) == 7


def test_dev_refused_before_any_calculation_when_not_registered(iso, monkeypatch):
    monkeypatch.setattr(TB, "build_dev", lambda: pytest.fail("расчёт до регистрации"))
    with pytest.raises(SystemExit):
        R.run_dev()
    assert R.register_dev() == 8
    monkeypatch.setattr(S, "card_sha", lambda: "x" * 64)  # карточка изменена после регистрации
    with pytest.raises(SystemExit):
        R.run_dev()


def test_harc_refused_before_registration_and_before_any_write(iso, monkeypatch):
    from models_v2.gl3v.t1c9 import c9_harc
    monkeypatch.setattr(c9_harc, "dev", lambda: pytest.fail("расчёт до регистрации"))
    with pytest.raises(SystemExit):
        R.run_harc()
    assert not list(iso.iterdir())


def test_full_refused_without_accepted_writes_nothing(iso):
    n = _real_lines()
    assert R.run_full() == 1  # decision.json нет
    (iso / "decision.json").write_text(json.dumps({"selected": None, "accepted": []}))
    assert R.run_full() == 1
    (iso / "decision.json").write_text(json.dumps({"selected": "CL", "accepted": ["CL", "CU-I1", "CM-I1"]}))  # дефект C6: имя контроля принималось
    assert R.run_full() == 1 and R.accepted_variants() == []
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n


def test_accepted_variants_keeps_declared_order_and_only_variants(iso):
    (iso / "decision.json").write_text(json.dumps({"accepted": ["I2", "CL", "I1", "ZZ"]}))
    assert R.accepted_variants() == ["I1", "I2"]


def test_tests_never_write_to_the_live_registry(iso):
    n = _real_lines()
    R.main(["--reg"])
    R.main(["--full"])
    assert _real_lines() == n


def test_real_series_files_are_not_older_than_their_registration():
    """Ряд `T1c9.*` может появиться только после регистрации своей пары (регистрация до счёта); пока рядов нет — тест пуст."""
    import datetime as dt
    reg = {r["id"]: r["time"] for r in reestr.read(REAL) if r["kind"] == "reg" and r["id"].startswith(S.PFX)}
    for f in sorted(S.OUT.glob("T1c9.*.h22.parquet")):
        _, name, window, _, _ = f.name.split(".")
        pair = {"I1": "FI1", "I2": "FI2", "HARC22": "HARC22-F"}.get(name) if window == "full" else (name if name in S.ITEMS else None)
        if pair is not None:
            assert S.PFX + pair in reg, f"{f.name}: пары нет в реестре"
            assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[S.PFX + pair]), f.name
