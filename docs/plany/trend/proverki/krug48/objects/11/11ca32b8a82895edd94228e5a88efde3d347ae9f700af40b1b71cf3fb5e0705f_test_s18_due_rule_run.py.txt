"""UE, Т-А (процесс `due_rule`): `require` (сторож регистрации до чтения рядов), `run` (отказы до записи, запись, повтор), `check` (только читает), CLI. Только временные корни.
Сценарии `chk_*(M, tmp)` принимают модуль — те же вызываются на мутантах в `test_s18_due_rule_run_mut.py`."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import s18_due_helpers as H

from models_v2.s18 import drg_rule as GR
from models_v2.s18 import due_rule as R

IDS = H.IDS


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


def data(seed=49430, n=700):
    D = H.world(seed, n=n)
    return D | {"tp": D["tp"]}, None


def store_of(D):
    return dict(dates=D["d"].copy(), rv=np.where(np.isfinite(GR.labels(D["d"], D["tp"], D["rv"])["rv_d"]), GR.labels(D["d"], D["tp"], D["rv"])["rv_d"], 0.0))


def swapped(M, name, fn):
    old = getattr(M, name)
    setattr(M, name, fn)
    return old


def chk_require(M, tmp):
    r = H.reg_state(Path(tmp) / "ok")
    assert M.require(M.Paths(r))["ids"] == list(IDS)
    D, _ = data()
    for how in H.BREAKS:
        r = H.reg_state(Path(tmp) / how)
        H.break_state(r, how)
        with pytest.raises(SystemExit, match="регистрац"):
            M.require(M.Paths(r))
        called = []
        old = swapped(M, "load", lambda *a, **k: called.append(1) or (_ for _ in ()).throw(RuntimeError("load до проверки регистрации")))
        try:
            H.must_refuse(lambda: M.run(r, data=None), how)
        finally:
            M.load = old
        assert not called and not M.Paths(r).out.exists(), how
        H.must_refuse(lambda: M.run(r, data=D), how + " с данными")           # с данными тоже: require — первый шаг
        assert not M.Paths(r).out.exists(), how


def chk_run_refusals(M, tmp):
    r = H.reg_state(Path(tmp) / "a")
    D, _ = data()
    bad = {"nan": dict(DRe=np.where(np.arange(700) == 7, np.nan, D["DRe"])), "rg_not_copy": dict(RG=np.where(np.arange(700) == 9, D["RG"] * 1.0000001, D["RG"])),
           "short": dict(W9=D["W9"][:-1]), "neg": dict(W9=np.where(np.arange(700) == 3, -1.0, D["W9"]))}
    for name, kw in bad.items():
        H.must_refuse(lambda: M.run(r, data=D | kw), name)
        assert not M.Paths(r).out.exists(), name
    st = store_of(D)
    st["rv"] = st["rv"].copy()
    i = int(np.flatnonzero(st["rv"] != 0)[5])
    st["rv"][i] = np.nextafter(st["rv"][i], 99.0)
    H.must_refuse(lambda: M.run(r, data=D, store=st), "склад на 1 ulp")
    assert not M.Paths(r).out.exists()
    r2 = H.reg_state(Path(tmp) / "b")
    ps = M.Paths(r2)
    ps.out.mkdir(parents=True)
    fr = M.build(*H.args(D))
    other = fr["UE-x"].copy()
    other.loc[3, "F"] = other.loc[3, "F"] * 2
    other.to_parquet(ps.series["UE-x"], index=False)
    before = H.sha(ps.series["UE-x"])
    with pytest.raises(SystemExit, match="повторная запись"):
        M.run(r2, data=D)
    assert H.sha(ps.series["UE-x"]) == before and sorted(p.name for p in ps.out.iterdir()) == ["UE-x.parquet"] and not ps.passport.exists()


def chk_run_ok(M, tmp):
    r = H.reg_state(Path(tmp) / "a")
    D, _ = data()
    ps = M.Paths(r)
    out = M.run(r, data=D, store=store_of(D))
    assert out["written"] == list(IDS) and ps.passport.exists()
    fr = M.build(*H.args(D))
    for i in IDS:
        assert pd.read_parquet(ps.series[i]).equals(fr[i])
    import json
    pas = json.loads(ps.passport.read_text(encoding="utf-8"))
    assert pas["v"] == "due-series-1" and set(pas["sha256"]["series"]) == set(IDS) and all(pas["sha256"]["series"][i] == H.sha(ps.series[i]) for i in IDS)
    before = {p.name: H.sha(p) for p in ps.out.iterdir()}
    assert M.run(r, data=D)["written"] == [] and {p.name: H.sha(p) for p in ps.out.iterdir()} == before and not list(ps.out.glob("*.tmp"))
    assert M.check(r, D) == []
    r2 = H.reg_state(Path(tmp) / "b")
    p2 = M.Paths(r2)
    p2.out.mkdir(parents=True)
    fr["UE-x"].to_parquet(p2.series["UE-x"], index=False)
    assert M.run(r2, data=D)["written"] == ["UE-c", "UE-k"]


def chk_check(M, tmp):
    r = H.reg_state(Path(tmp) / "a")
    D, _ = data()
    M.run(r, data=D)
    ps = M.Paths(r)
    snap = lambda: {str(p): H.sha(p) for p in Path(r).rglob("*") if p.is_file()}  # noqa: E731
    before = snap()
    assert M.check(r, D) == [] and snap() == before                         # любые файлы корня (не только перечисленные) не тронуты
    real = M.build

    def writing_build(*a, **k):
        ps.ckpt.write_text(ps.ckpt.read_text(encoding="utf-8") + " ", encoding="utf-8")
        return real(*a, **k)
    M.build = writing_build
    try:
        assert any("не только читает" in m for m in M.check(r, D))
    finally:
        M.build = real
    ps.ckpt.write_text(ps.ckpt.read_text(encoding="utf-8").rstrip(), encoding="utf-8")
    f = pd.read_parquet(ps.series["UE-k"])
    f.loc[400, "F"] = f.loc[400, "F"] * 1.0000001
    f.to_parquet(ps.series["UE-k"], index=False)
    assert any("UE-k" in m and "≠" in m for m in M.check(r, D))
    ps.series["UE-c"].unlink()
    assert any("есть только ряды" in m for m in M.check(r, D))


def chk_check_nest(M, tmp):
    D, _ = data()
    assert M.check(Path(tmp) / "empty", D) == [] and not (Path(tmp) / "empty").exists()   # рядов нет → синтетика (данные подменены), вложения выполняются; ничего не создано
    real = M.build
    M.build = lambda *a, **k: real(*a)                                      # сломанный build: β̂ / ĉ / пул подмены игнорируются → вложение нарушено
    try:
        msgs = M.check(Path(tmp) / "empty", D)
    finally:
        M.build = real
    assert any("вложение" in m for m in msgs), msgs
    calls = []
    M.build = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        M.check(Path(tmp) / "empty", D)
    finally:
        M.build = real
    assert len(calls) >= 5                                                   # ряды (2 раза) и вложения β̂ = 0, ĉ = 0, пустой пул — одной функцией build


def chk_cli(M, tmp):
    env = dict(os.environ, W1_ROOT=str(tmp), PYTHONPATH=str(H.ROOT))
    p = subprocess.run([sys.executable, "-W", "ignore", str(M.__file__), "--run"], cwd=H.ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "регистрац" in p.stderr and not (Path(tmp) / "data").exists()
    p = subprocess.run([sys.executable, "-W", "ignore", str(M.__file__)], cwd=H.ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 2 and "использование" in p.stdout


def test_require_refusals_and_run_refuses_before_reading_rv(tmp_path):
    chk_require(R, tmp_path)


def test_run_refuses_before_first_write(tmp_path):
    chk_run_refusals(R, tmp_path)


def test_run_writes_three_series_and_passport_then_idempotent(tmp_path):
    chk_run_ok(R, tmp_path)


def test_check_reads_only_catches_tampering(tmp_path):
    chk_check(R, tmp_path)


def test_check_nest_and_same_build_function(tmp_path):
    chk_check_nest(R, tmp_path)


def test_cli_entry_under_main_guard(tmp_path):
    chk_cli(R, tmp_path)


def test_check_cli_reads_only_on_temp_root(tmp_path, monkeypatch, capsys):
    """`--check` через main(): синтетика подменена (W0w seed 49305 — диапазон автора, здесь не запускается), снимок файлов корня до и после."""
    D, _ = data()
    r = H.reg_state(tmp_path / "r")
    monkeypatch.setenv("W1_ROOT", str(r))
    monkeypatch.setattr(R, "_synthetic", lambda seed=49305: D)
    before = {str(p): H.sha(p) for p in r.rglob("*") if p.is_file()}
    assert R.main(["--check"]) == 0 and "OK" in capsys.readouterr().out
    assert {str(p): H.sha(p) for p in r.rglob("*") if p.is_file()} == before and not (r / "data").exists()
