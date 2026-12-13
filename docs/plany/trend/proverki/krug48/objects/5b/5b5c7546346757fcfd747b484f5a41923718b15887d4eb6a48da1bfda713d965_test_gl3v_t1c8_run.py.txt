"""T1 цикл 8: запуск — неизвестный флаг без записи, регистрация до расчёта, отказ full без принятых, изоляция боевого реестра."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c8 import c8_run as R, c8_spec as S

REAL = reestr.REESTR


def _real_lines() -> int:
    return len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """Изолированный реестр (урок C6: тест отказа записал пару в боевой реестр)."""
    monkeypatch.setattr(R, "REG_PATH", tmp_path / "REESTR.csv")
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    return tmp_path


def test_unknown_flag_refused_without_any_write(iso):
    n = _real_lines()
    assert R.main(["--help"]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main([]) == 2 and R.main(["--chek"]) == 2
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n


def test_register_thirteen_pairs_once_and_h22(iso):
    assert R.main(["--reg"]) == 0
    rows = reestr.read(R.REG_PATH)
    assert len(rows) == 13 == len(S.ITEMS) and {r["h"] for r in rows} == {"22"} and {r["scope"] for r in rows} == {"dev"}
    assert {r["id"] for r in rows} == {S.PFX + i for i in S.ITEMS} and R.register_dev() == 0 and len(reestr.read(R.REG_PATH)) == 13  # повтор не дублирует


def test_full_refused_without_accepted_writes_nothing(iso):
    n = _real_lines()
    assert R.run_full() == 1  # decision.json нет
    (iso / "decision.json").write_text(json.dumps({"selected": None, "accepted": []}))
    assert R.run_full() == 1
    (iso / "decision.json").write_text(json.dumps({"selected": "CL", "accepted": ["CL", "CU-A1"]}))  # дефект C6: имя контроля принималось; здесь — отказ ДО регистрации
    assert R.run_full() == 1 and R.accepted_variants() == []
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n


def test_accepted_variants_keeps_declared_order_and_only_variants(iso):
    (iso / "decision.json").write_text(json.dumps({"accepted": ["G1", "CL", "A1", "ZZ", "V2"]}))
    assert R.accepted_variants() == ["A1", "V2", "G1"]


def test_dev_refused_when_not_registered_or_code_changed(iso, monkeypatch):
    with pytest.raises(SystemExit):
        R._need_registered(list(S.ITEMS), "dev")  # не зарегистрировано
    R.register_dev()
    R._need_registered(list(S.ITEMS), "dev")
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit):
        R._need_registered(list(S.ITEMS), "dev")


def test_registration_precedes_series_files(iso, monkeypatch):
    """Ряды пишутся только после регистрации: run_dev без регистрации не доходит до расчёта."""
    called = []
    monkeypatch.setattr(R.TB, "build_dev", lambda: called.append(1))
    with pytest.raises(SystemExit):
        R.run_dev()
    assert not called


def test_full_registers_each_accepted_before_computing(iso, monkeypatch):
    (iso / "decision.json").write_text(json.dumps({"accepted": ["A1", "V1"]}))
    seen = {}

    def boom(sels):
        seen["reg"] = sorted(r["id"] for r in reestr.read(R.REG_PATH) if r["scope"] == "full")  # на момент счёта обе строки уже в реестре
        raise RuntimeError("stop")

    monkeypatch.setattr(R.TB, "build_full", boom)
    with pytest.raises(RuntimeError):
        R.run_full()
    assert seen["reg"] == [S.PFX + "FA1", S.PFX + "FV1"]


def test_real_registry_has_registration_before_series_files():
    import datetime as dt
    reg = {r["id"]: r["time"] for r in reestr.read() if r["kind"] == "reg" and r["h"] == "22" and r["id"].startswith(S.PFX)}
    for v in (*S.VARIANTS, "CL"):
        for w, i in (("dev", v), ("full", "F" + v)):
            p = S.series_path(v, w)
            if p.exists():
                assert S.PFX + i in reg and dt.datetime.fromtimestamp(p.stat().st_mtime) >= dt.datetime.fromisoformat(reg[S.PFX + i])
