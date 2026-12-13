"""Р5-C7R: CLI счёта цикла 7 (`t4c7/run.py`) — ворота «регистрация до счёта», запись результатов в реестр, отказ перезаписи, неизвестные аргументы. Боевой реестр и боевой файл единицы тесты не пишут."""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c7 import ladder as LD, reg, run as RUN, run_in as RI, run_unit as RU


@pytest.fixture(autouse=True)
def no_real_writes(monkeypatch, tmp_path):
    """Боевой реестр и боевые единицы — отказ; единицы и B0 цикла 5 — во временном каталоге."""
    real, rec = reestr.register, reestr.record

    def guard(fn, pos):
        def wrapped(*a, **k):
            if Path(k.get("path", a[pos] if len(a) > pos else reestr.REESTR)).resolve() == Path(reestr.REESTR).resolve():
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(reestr, "register", guard(real, 7))
    monkeypatch.setattr(reestr, "record", guard(rec, 2))
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    c5 = tmp_path / "c5.pkl"
    c5.write_bytes(b"x")
    monkeypatch.setattr(RI, "c5_unit", lambda h: c5)
    monkeypatch.setattr(reg, "params_sha", lambda: "P" * 8)
    monkeypatch.setattr(reg, "code_sha", lambda: "C" * 8)


def registered(path, h=1, sp="P" * 8, sc="C" * 8, only=None):
    for i in (only or LD.registered(h)):
        reestr.register(i, "T4", "C7", "dev", sc, sp, "", path, h=h)


def test_gate_refuses_unregistered_changed_sha_and_missing_B0(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    with pytest.raises(C2.NotFrozen, match="не зарегистрировано"):
        RUN.gate(1, p)
    registered(p, only=LD.registered(1)[:-1])
    with pytest.raises(C2.NotFrozen, match="не зарегистрировано"):
        RUN.gate(1, p)                                                                                       # одной пары не хватает — отказ
    q = tmp_path / "Q.csv"
    registered(q)
    RUN.gate(1, q)
    monkeypatch.setattr(reg, "code_sha", lambda: "X" * 8)
    with pytest.raises(C2.NotFrozen, match="изменены после регистрации"):
        RUN.gate(1, q)
    monkeypatch.setattr(reg, "code_sha", lambda: "C" * 8)
    monkeypatch.setattr(reg, "params_sha", lambda: "Y" * 8)
    with pytest.raises(C2.NotFrozen, match="изменены после регистрации"):
        RUN.gate(1, q)
    monkeypatch.setattr(RI, "c5_unit", lambda h: tmp_path / "нет.pkl")
    with pytest.raises(C2.NotFrozen, match="нет единицы"):
        RUN.gate(1, q)


def test_record_writes_each_pair_once_and_skips_known(tmp_path):
    p = tmp_path / "R.csv"
    registered(p)
    assert RUN.record({"B0": 0.3, "ANC": 0.29}, 1, LD.PREFIX[1], path=p) == 2
    assert RUN.record({"B0": 0.3, "ANC": 0.29, "LIN": 0.28}, 1, LD.PREFIX[1], path=p) == 1
    res = {r["id"]: r["qlike_dev"] for r in reestr.read(p) if r["kind"] == "res"}
    assert set(res) == {"T4C7H1.B0", "T4C7H1.ANC", "T4C7H1.LIN"} and float(res["T4C7H1.LIN"]) == 0.28
    with pytest.raises(reestr.RegistryError):                                                                # K1 не зарегистрирована: результат не пишется
        RUN.record({"K1": 0.1}, 1, LD.PREFIX[1], path=p)


def test_unit_is_not_overwritten_and_nothing_is_computed_without_gate(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    monkeypatch.setattr(RI, "load", lambda h: (_ for _ in ()).throw(AssertionError("счёт без ворот")))
    with pytest.raises(C2.NotFrozen):
        RUN.run_unit(1, p)
    registered(p)
    RUN.unit_path(1).write_bytes(b"x")
    with pytest.raises(FileExistsError, match="перезапись отказана"):
        RUN.run_unit(1, p)


def test_run_unit_writes_unit_then_registry_results(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    registered(p)
    u = dict(h=1, scores={"B0": {"d1": 0.31}, "F": {"d1": 0.30}}, c2=None, abl=[])
    monkeypatch.setattr(RI, "load", lambda h: {"h": h})
    monkeypatch.setattr(RU, "Work", lambda h, sha: None)
    monkeypatch.setattr(RU, "compute", lambda ctx, work: u)
    assert RUN.run_unit(1, p) is u and pickle.load(open(RUN.unit_path(1), "rb")) == u
    assert {r["id"] for r in reestr.read(p) if r["kind"] == "res"} == {"T4C7H1.B0", "T4C7H1.F"}


@pytest.mark.parametrize("args", [[], ["gate"], ["gate", "2"], ["unit", "x"], ["full", "1"], ["gate", "1", "--force"], ["--check", "1"]])
def test_unknown_arguments_refuse_without_any_action(args, monkeypatch):
    monkeypatch.setattr(RUN, "run_unit", lambda *a: (_ for _ in ()).throw(AssertionError("запуск")))
    with pytest.raises(SystemExit):
        RUN.main(args)
