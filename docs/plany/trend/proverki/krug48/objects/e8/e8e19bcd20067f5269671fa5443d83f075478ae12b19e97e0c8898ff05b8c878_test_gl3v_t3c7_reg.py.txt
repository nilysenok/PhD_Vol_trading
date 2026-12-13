"""T3, цикл 7: регистрация до счёта, отказ для full без принятия на dev, ключи; боевой реестр не затрагивается."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c7 import fit, report, run


def test_register_dev_writes_card_series_and_average_once_and_does_not_touch_real_registry(tmp_path):
    real = reestr.REESTR.stat().st_size
    reg = tmp_path / "R.csv"
    fit.register("dev", ("MON",), reg)
    ids = [(r["id"], r["kind"]) for r in reestr.read(reg)]
    assert ids == [("T3c7.CARD", "reg"), ("T3c7.MON", "reg"), ("T3c7.MONav", "reg")]
    fit.register("dev", ("MON",), reg)  # повтор — не ошибка и не новые строки
    assert len(reestr.read(reg)) == 3 and reestr.REESTR.stat().st_size == real


def test_registered_refuses_unregistered_or_changed_key(tmp_path):
    reg = tmp_path / "R.csv"
    with pytest.raises(SystemExit):
        fit.registered("T3c7.MON", fit.key_of("MON", "dev"), reg)
    fit.register("dev", ("MON",), reg)
    fit.registered("T3c7.MON", fit.key_of("MON", "dev"), reg)
    with pytest.raises(SystemExit):
        fit.registered("T3c7.MON", fit.key_of("WD", "dev"), reg)  # мутация «ключ другой ступени»


def test_full_refused_without_dev_acceptance_and_nothing_written(tmp_path, monkeypatch):
    reg = tmp_path / "R.csv"
    monkeypatch.setattr(report, "accepted", lambda: {"MON": False, "WD": True})
    with pytest.raises(SystemExit):
        fit.register("full", ("MON",), reg)
    assert not reg.exists()
    with pytest.raises(SystemExit):
        fit.register("full", ("NOPE",), reg)
    assert not reg.exists()


def test_cli_unknown_command_refuses_without_writes(capsys):
    assert run.main(["compute", "MON", "99", "dev"]) == 2 and run.main(["--chek-reg"]) == 2 and run.main([]) == 2
