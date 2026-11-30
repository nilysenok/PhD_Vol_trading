"""T3C13: регистрация до счёта, отказ расчёта без регистрации и при смене кода, КЛ только по dev, решение один раз, проверки не пишут, неизвестный флаг не пишет.
Боевой реестр и боевые решения не пишутся (№ 222 (г)): реестр подменён на запись в памяти."""
from __future__ import annotations

import inspect

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3c13 import chain, fit, run, spec as S


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    rows: list = []

    def register(i, team, cycle, scope, code, params, note, h=None, **kw):
        assert "path" not in kw and h == S.H
        rows.append({"id": i, "kind": "reg", "scope": scope, "code_sha": code, "params_sha": params, "h": str(h), "time": "2026-11-30T18:00:00"})

    card = tmp_path / "CARD.md"
    card.write_text("карточка")
    monkeypatch.setattr(S, "CARD", card)
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "DEC.json")
    monkeypatch.setattr(S, "DOC", tmp_path)
    monkeypatch.setattr(reestr, "register", register)
    monkeypatch.setattr(reestr, "read", lambda *a, **k: list(rows))
    monkeypatch.setattr(reestr, "record", lambda *a, **k: (_ for _ in ()).throw(AssertionError("запись результата в реестр из теста")))
    return rows


def test_registration_before_calculation_idempotent_and_ids(isolated):
    assert S.register("L1", S.cfg_of("L1")) == 1 + 1 + len(S.OLD22) and S.register("L1", S.cfg_of("L1")) == 0
    ids = {r["id"] for r in isolated}
    assert ids == {"T3c13.CARD", "T3c13.L1"} | {f"T3c13.L1.{v}" for v in S.OLD22}
    assert all(r["h"] == "22" and r["scope"] == "dev" for r in isolated)
    S.registered("L1", S.cfg_of("L1"))  # зарегистрирован — расчёт разрешён


def test_calculation_refused_without_registration_or_after_code_or_card_change(isolated, monkeypatch):
    with pytest.raises(SystemExit):
        S.registered("L1", S.cfg_of("L1"))
    S.register("L1", S.cfg_of("L1"))
    monkeypatch.setattr(S, "code_sha", lambda: "изменён")
    with pytest.raises(SystemExit):
        S.registered("L1", S.cfg_of("L1"))
    monkeypatch.undo()


def test_run_series_refuses_unregistered_before_any_write(isolated, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit):
        fit.run_series("L1", S.cfg_of("L1"), 42, "dev")
    assert not (tmp_path / "out").exists()


def test_params_key_tracks_extra_columns_and_card(isolated, monkeypatch, tmp_path):
    a, b = S.params_sha("L1", S.cfg_of("L1")), S.params_sha("L2", S.cfg_of("L2"))
    assert a != b
    S.CARD.write_text("карточка изменена")
    assert S.params_sha("L1", S.cfg_of("L1")) != a  # Д5: подмена входа при том же id меняет ключ


def test_decide_refuses_without_registration_and_writes_nothing(isolated):
    with pytest.raises(SystemExit):
        chain.decide("L1")
    assert not S.DECISIONS.exists()


def test_decision_once(isolated):
    reg.save_decision(S.DECISIONS, {"id": "L1", "accepted": False})
    assert chain.status("L1") == "не принята" and chain.status("L2") == "к счёту"
    with pytest.raises(SystemExit):
        reg.save_decision(S.DECISIONS, {"id": "L1", "accepted": True})
    with pytest.raises(SystemExit):
        chain.decide("L1")


def test_choice_of_calibration_refuses_frames_after_dev():
    late = [pd.DataFrame({"tp": pd.to_datetime(["2021-12-30", "2022-01-03"])})]
    with pytest.raises(AssertionError):
        chain.rows_dev(late, "T3c13.L1")
    assert "cal.assert_dev(raw)" in inspect.getsource(chain.rows_dev)  # мутант «КЛ по full»: вызов проверки удалён


def test_checks_write_nothing_and_unknown_flags_refused(isolated, tmp_path, capsys):
    S.register("L1", S.cfg_of("L1"))
    snap = sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir())
    assert run.check_card() == 0 and run.check_order() == 0
    assert sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir()) == snap
    S.CARD.write_text("карточка изменена")
    assert run.check_card() == 1
    for bad in (["--help"], [], ["compute"], ["compute", "L3"], ["decide", "L1", "x"]):
        assert run.main(bad) == 2
    assert not S.DECISIONS.exists()
