"""T1 цикл 11: запуск — неизвестный флаг без записи, 22 пары dev до расчёта, отказ без регистрации, отказ full и плато без принятых (до регистрации), только принятые идут на full, КЛ только на dev, изоляция боевого реестра."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c11 import c11_full as FU, c11_run as R, c11_spec as S, c11_tables as TB

REAL = reestr.REESTR


def _real_lines() -> int:
    return len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REG_PATH", tmp_path / "REESTR.csv")
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    return tmp_path


def test_unknown_flag_refused_without_any_write(iso):
    n = _real_lines()
    assert R.main(["--help"]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main([]) == 2 and R.main(["--chek"]) == 2
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n


def test_register_22_pairs_once_with_roles_and_horizon(iso):
    assert R.main(["--reg"]) == 0
    rows = reestr.read(R.REG_PATH)
    assert len(rows) == 22 == len(S.dev_items()) and {r["scope"] for r in rows} == {"dev"} and {r["team"] for r in rows} == {"T1"} and {r["h"] for r in rows} == {"22"}
    ids = {r["id"] for r in rows}
    assert {S.PFX + v for v in S.SELECT + S.DIAG} <= ids and S.PFX + "CL" in ids and S.PFX + "G3.KL6b" in ids and S.PFX + "FD1" not in ids  # full и плато — только после решения
    assert R.register_dev() == 0 and len(reestr.read(R.REG_PATH)) == 22
    assert {r["code_sha"] for r in rows} == {S.code_sha()} and {r["params_sha"] for r in rows} == {S.card_sha()}


def test_dev_refused_before_any_calculation_when_not_registered_or_card_changed(iso, monkeypatch):
    monkeypatch.setattr(TB, "select", lambda *a, **k: pytest.fail("расчёт до регистрации"))
    monkeypatch.setattr(R.s_calc, "panel", lambda *a, **k: pytest.fail("панель до регистрации"))
    with pytest.raises(SystemExit):
        R.run_dev()
    assert R.register_dev() == 22
    monkeypatch.setattr(S, "card_sha", lambda: "x" * 64)  # карточка изменена после регистрации
    with pytest.raises(SystemExit):
        R.run_dev()


def test_dev_refused_when_code_changed_after_registration(iso, monkeypatch):
    R.register_dev()
    monkeypatch.setattr(S, "code_sha", lambda: "y" * 64)
    monkeypatch.setattr(R.s_calc, "panel", lambda *a, **k: pytest.fail("панель до проверки sha"))
    with pytest.raises(SystemExit):
        R.run_dev()


def test_full_and_plateau_refused_without_accepted_write_nothing(iso):
    n = _real_lines()
    assert R.run_full() == 1 and R.run_plateau() == 1  # decision.json нет
    g3 = {"step": {"passed": False}, "vs_j1b": {"passed": False}}
    (iso / "decision.json").write_text(json.dumps({"select": {"accepted": []}, "g3": g3}))
    assert R.run_full() == 1 and R.run_plateau() == 1
    (iso / "decision.json").write_text(json.dumps({"select": {"accepted": ["CL", "CM-D1", "CU-D1", "D0", "JL", "J1b"]}, "g3": g3}))  # урок C6: контроли и диагностики не принимаются
    assert R.run_full() == 1 and R.run_plateau() == 1
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n and not list(iso.glob("full_*"))


def test_todo_takes_only_accepted_candidates_and_g3_with_kl_from_decision():
    dec = {"select": {"accepted": ["Q1", "CL", "D0"]}, "g3": {"step": {"passed": True, "selected_kl": "KL3"}}}
    assert FU.todo(dec) == [("Q1", "KL0"), ("G3", "KL3")]
    dec = {"select": {"accepted": ["L1", "P3"]}, "g3": {"step": {"passed": False, "selected_kl": "KL3"}}}
    assert FU.todo(dec) == [("P3", "KL0"), ("L1", "KL0")]


def test_full_pairs_registered_only_after_decision_and_before_calculation(iso, monkeypatch):
    (iso / "decision.json").write_text(json.dumps({"select": {"accepted": ["Q1"]}, "g3": {"step": {"passed": False}}}))
    seen = {}

    def fake(items):
        seen["registered"] = [r["id"] for r in reestr.read(R.REG_PATH) if r["kind"] == "reg"]
        raise RuntimeError("stop")

    monkeypatch.setattr(FU, "compute", fake)
    with pytest.raises(RuntimeError):
        R.run_full()
    assert seen["registered"] == [S.full_id("Q1")]  # регистрация до расчёта; других пар нет


def test_plateau_registered_before_calculation_and_only_for_accepted(iso, monkeypatch):
    (iso / "decision.json").write_text(json.dumps({"select": {"accepted": ["P3"]}, "g3": {"step": {"passed": False}}}))
    monkeypatch.setattr(R.s_calc, "panel", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError):
        R.run_plateau()
    assert [r["id"] for r in reestr.read(R.REG_PATH)] == [f"{S.PFX}P3.n1", f"{S.PFX}P3.n2"]


def test_snapshot_reg_has_own_rows_of_scope_only(iso):
    R.register_dev()
    s = R.snapshot_reg("dev")
    assert len(s) == 22 and set(s["scope"]) == {"dev"} and R.snapshot_reg("full").empty


def test_tests_never_write_to_the_live_registry(iso):
    n = _real_lines()
    R.main(["--reg"])
    R.main(["--full"])
    assert _real_lines() == n


def test_kl_selection_refuses_full_window_series():
    from models_v2.gl3v.t1c10 import c10_simp as P
    df = pd.DataFrame({"tp": pd.to_datetime(["2021-12-30", "2022-01-03"]), "f": [1.0, 1.0]})
    with pytest.raises(ValueError):
        P.pick_kl(df, 22, S.KLS)  # мутант «КЛ по full» не проходит


def test_series_files_are_not_older_than_their_registration():
    import datetime as dt
    reg = {r["id"]: r["time"] for r in reestr.read(REAL) if r["kind"] == "reg" and r["id"].startswith(S.PFX)}
    for f in sorted(S.OUT.glob("T1c11.*.parquet")):
        parts = f.name.split(".")
        name, window = ".".join(parts[1:-4]), parts[-3]
        pair = S.full_id(name) if window == "full" else f"{S.PFX}{name}" if name in S.SELECT + S.DIAG + S.CTRL else f"{S.PFX}{name}.KL0" if name == "G3" else None
        assert pair in reg, f"{f.name}: пары {pair} нет в реестре"
        assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[pair]), f.name
