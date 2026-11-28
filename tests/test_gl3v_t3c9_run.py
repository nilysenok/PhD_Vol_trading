"""T3, цикл 9 (h22): проверки CLI `--check-reg` и `record` на временном каталоге и временном реестре (боевой реестр не пишется)."""
from __future__ import annotations

import os
import time

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c9 import fit, run


@pytest.fixture()
def env(tmp_path, monkeypatch):
    reg = tmp_path / "REESTR.csv"
    monkeypatch.setattr(reestr, "REESTR", reg)
    monkeypatch.setattr(reestr.read, "__defaults__", (reg,))
    monkeypatch.setattr(fit, "OUT", tmp_path)
    return tmp_path, reg


def _row(i, t):
    return {"kind": "reg", "id": i, "h": "22", "time": t, "scope": "dev", "team": "T3", "cycle": "9", "code_sha": "x", "params_sha": "y"}


def test_check_reg_flags_series_without_registration_and_older_than_registration(env, monkeypatch, capsys):
    tmp, _ = env
    p = tmp / "T3c9.AG.h22.s42.parquet"
    p.write_bytes(b"x")
    monkeypatch.setattr(run, "_own", lambda rows: [_row("T3c9.AG", "2099-01-01T00:00:00")])
    monkeypatch.setattr(run.reestr, "read", lambda *a, **k: [])
    assert run.main(["--check-reg"]) == 1  # регистрация позже файла ряда
    monkeypatch.setattr(run, "_own", lambda rows: [])
    assert run.main(["--check-reg"]) == 1  # регистрации нет
    old = time.time() - 3600
    monkeypatch.setattr(run, "_own", lambda rows: [_row("T3c9.AG", time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(old - 3600)))])
    os.utime(p, (old, old))
    assert run.main(["--check-reg"]) == 0  # ряд записан после регистрации


def test_unknown_commands_refuse_without_write(env):
    tmp, reg = env
    for a in (["compute", "AG", "42"], ["avg", "XX", "dev"], ["control", "ZZ"], ["record", "x"], ["register", "x"], ["--check-card", "x"]):
        assert run.main(a) == 2
    assert not reg.exists() and not list(tmp.iterdir())


def test_full_registration_refused_for_unaccepted_step(env, monkeypatch):
    from models_v2.gl3v.t3c9 import report
    _, reg = env
    monkeypatch.setattr(report, "accepted", lambda: {"AG": False, "MK": True, "LV": False})
    with pytest.raises(SystemExit):
        fit.register("full", ("AG",), reg)
    assert not reg.exists()
    fit.register("full", ("MK",), reg)
    assert {r["id"] for r in reestr.read(reg)} == {"T3c9.MK.full", "T3c9.MKav.full"}
