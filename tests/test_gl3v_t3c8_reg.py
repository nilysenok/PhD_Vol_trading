"""T3, цикл 8: регистрация до счёта, отказ для full без принятия на dev, ключи, отказ неизвестных команд; боевой реестр не затрагивается."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c8 import fit, report, run


def test_register_dev_writes_card_series_raw_and_average_once_and_does_not_touch_real_registry(tmp_path):
    real = reestr.REESTR.stat().st_size
    reg = tmp_path / "R.csv"
    fit.register("dev", ("L1", "P1"), reg)
    ids = [(r["id"], r["h"], r["kind"]) for r in reestr.read(reg)]
    assert ids == [("T3c8.CARD", "22", "reg"), ("T3c8.L1", "22", "reg"), ("T3c8.L1av", "22", "reg"), ("T3c8.P1", "1", "reg"), ("T3c8.P1raw", "1", "reg"), ("T3c8.P1av", "1", "reg")]
    fit.register("dev", ("L1", "P1"), reg)  # повтор — не ошибка и не новые строки
    assert len(reestr.read(reg)) == 6 and reestr.REESTR.stat().st_size == real


def test_registered_refuses_unregistered_or_changed_key(tmp_path):
    reg = tmp_path / "R.csv"
    with pytest.raises(SystemExit):
        fit.registered("T3c8.L1", 22, fit.key_of("L1", "dev"), reg)
    fit.register("dev", ("L1",), reg)
    fit.registered("T3c8.L1", 22, fit.key_of("L1", "dev"), reg)
    with pytest.raises(SystemExit):
        fit.registered("T3c8.L1", 22, fit.key_of("SM", "dev"), reg)  # мутация «ключ другой ступени»
    with pytest.raises(SystemExit):
        fit.registered("T3c8.L1", 1, fit.key_of("L1", "dev"), reg)  # другой горизонт


def test_keys_differ_by_step_scope_and_input_series():
    ks = {(s, sc): fit.key_of(s, sc) for s in fit.STEP for sc in ("dev", "full")}
    assert len(set(ks.values())) == len(ks)
    assert fit.base_sha("L1", "dev") and fit.base_sha("L1", "dev") != fit.base_sha("L1", "full") and fit.base_sha("QO", "dev") == ""  # слой зависит от входных рядов


def test_full_refused_without_dev_acceptance_and_nothing_written(tmp_path, monkeypatch):
    reg = tmp_path / "R.csv"
    monkeypatch.setattr(report, "accepted", lambda: {"L1": False, "SM": True})
    with pytest.raises(SystemExit):
        fit.register("full", ("L1",), reg)
    assert not reg.exists()
    with pytest.raises(SystemExit):
        fit.register("full", ("NOPE",), reg)
    assert not reg.exists()


def test_cli_unknown_command_and_seed_refuse_without_writes(capsys):
    assert run.main(["compute", "L1", "99", "dev"]) == 2 and run.main(["--chek-reg"]) == 2 and run.main([]) == 2
    with pytest.raises(SystemExit):
        fit.run_series("L1", 99, "dev")
