"""T1 цикл 10: запуск — неизвестный флаг без записи, 29 пар dev до расчёта, отказ без регистрации, отказ full без принятых (до регистрации), только принятые идут на full, изоляция боевого реестра."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c10 import c10_full as FU, c10_run as R, c10_spec as S, c10_tables as TB

REAL = reestr.REESTR


def _real_lines() -> int:
    return len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REG_PATH", tmp_path / "REESTR.csv")
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    monkeypatch.setattr(R, "INP", tmp_path / "inputs.json")
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    return tmp_path


def test_unknown_flag_refused_without_any_write(iso):
    n = _real_lines()
    assert R.main(["--help"]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main([]) == 2 and R.main(["--chek"]) == 2
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n


def test_register_29_pairs_once_with_roles_and_horizons(iso):
    assert R.main(["--reg"]) == 0
    rows = reestr.read(R.REG_PATH)
    assert len(rows) == 29 == len(S.dev_items()) and {r["scope"] for r in rows} == {"dev"} and {r["team"] for r in rows} == {"T1"}
    assert sum(r["h"] == "22" for r in rows) == 22 and sum(r["h"] == "5" for r in rows) == 7
    ids = {r["id"] for r in rows}
    assert {S.PFX + v for v in S.SELECT} <= ids and S.PFX + "CL" in ids and S.PFX + "K1.KL0" in ids and S.PFX + "Z.K1E1.KL0" not in ids  # сочетание — перед своим счётом
    assert R.register_dev() == 0 and len(reestr.read(R.REG_PATH)) == 29  # повтор не дублирует
    assert {r["code_sha"] for r in rows} == {S.code_sha()} and {r["params_sha"] for r in rows} == {S.card_sha()}


def test_dev_refused_before_any_calculation_when_not_registered_or_card_changed(iso, monkeypatch):
    monkeypatch.setattr(TB, "select22", lambda *a, **k: pytest.fail("расчёт до регистрации"))
    monkeypatch.setattr(R.s_calc, "panel", lambda *a, **k: pytest.fail("панель до регистрации"))
    with pytest.raises(SystemExit):
        R.run_dev()
    assert R.register_dev() == 29
    monkeypatch.setattr(S, "card_sha", lambda: "x" * 64)  # карточка изменена после регистрации
    with pytest.raises(SystemExit):
        R.run_dev()


def test_dev_refused_when_code_changed_after_registration(iso, monkeypatch):
    R.register_dev()
    monkeypatch.setattr(S, "code_sha", lambda: "y" * 64)
    monkeypatch.setattr(R.s_calc, "panel", lambda *a, **k: pytest.fail("панель до проверки sha"))
    with pytest.raises(SystemExit):
        R.run_dev()


def test_full_refused_without_accepted_writes_nothing(iso):
    n = _real_lines()
    assert R.run_full() == 1  # decision.json нет
    empty = {"select": {"accepted": []}, "j1": {"steps": [{"cand": "J1a", "passed": False}]}, "h5": {"steps": [{"cand": "K1", "passed": False}]}}
    (iso / "decision.json").write_text(json.dumps(empty))
    assert R.run_full() == 1
    (iso / "decision.json").write_text(json.dumps(empty | {"select": {"accepted": ["CL", "CM-RS1", "CU-RS1"]}}))  # урок C6: имя контроля не принимается
    assert R.run_full() == 1
    assert not (iso / "REESTR.csv").exists() and _real_lines() == n and not list(iso.glob("full_*"))


def test_todo_takes_only_accepted_variants_and_keeps_kl_from_decision():
    dec = {"select": {"accepted": ["Q1", "CL"]}, "j1": {"steps": [{"cand": "J1a", "passed": True, "selected_kl": "KL3"}, {"cand": "J1b", "passed": False, "selected_kl": "KL0"}]},
           "h5": {"steps": [{"cand": "K1", "passed": True, "selected_kl": "KL0"}, {"cand": "E1", "passed": False, "selected_kl": "KL2"}, {"cand": "Cjfe", "passed": True, "selected_kl": "KL1"}]}}
    assert FU.todo(dec) == [("select", "Q1", 22, "KL0"), ("simp22", "J1a", 22, "KL3"), ("simp5", "K1", 5, "KL0")]


def test_full_pairs_registered_only_after_decision_and_before_calculation(iso, monkeypatch):
    dec = {"select": {"accepted": ["RS1"]}, "j1": {"steps": []}, "h5": {"steps": []}}
    (iso / "decision.json").write_text(json.dumps(dec))
    seen = {}

    def fake(items):
        seen["registered"] = [r["id"] for r in reestr.read(R.REG_PATH) if r["kind"] == "reg"]
        raise RuntimeError("stop")

    monkeypatch.setattr(FU, "compute", fake)
    with pytest.raises(RuntimeError):
        R.run_full()
    assert seen["registered"] == [S.full_id("RS1")]  # регистрация до расчёта; других пар нет


def test_tests_never_write_to_the_live_registry(iso):
    n = _real_lines()
    R.main(["--reg"])
    R.main(["--full"])
    assert _real_lines() == n


def test_kl_selection_refuses_full_window_series():
    import pandas as pd
    from models_v2.gl3v.t1c10 import c10_simp as P
    df = pd.DataFrame({"tp": pd.to_datetime(["2021-12-30", "2022-01-03"]), "f": [1.0, 1.0]})
    with pytest.raises(ValueError):
        P.pick_kl(df, 22, S.KLS)  # мутант «КЛ по full» не проходит


def test_real_series_files_are_not_older_than_their_registration():
    import datetime as dt
    reg = {r["id"]: r["time"] for r in reestr.read(REAL) if r["kind"] == "reg" and r["id"].startswith(S.PFX)}
    for f in sorted(S.OUT.glob("T1c10.*.parquet")):
        parts = f.name.split(".")
        name, window = ".".join(parts[1:-4]), parts[-3]
        pair = S.full_id(name) if window == "full" else f"{S.PFX}{name}" if name in S.SELECT + S.CTRL else f"{S.PFX}{name}.KL0"
        assert pair in reg, f"{f.name}: пары {pair} нет в реестре"
        assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[pair]), f.name
