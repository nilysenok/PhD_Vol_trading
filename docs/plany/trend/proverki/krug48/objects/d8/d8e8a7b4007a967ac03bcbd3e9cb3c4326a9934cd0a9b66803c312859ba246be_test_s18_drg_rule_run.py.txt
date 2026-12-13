"""RG, T1 (K1 `drg_rule`): `require` (сторож регистрации), `run` (отказы до записи, запись, повтор), `check` (только читает), CLI. Только временные корни; боевые файлы не пишутся."""
from __future__ import annotations

import ast
import os
import subprocess
import sys

import numpy as np
import pytest
import s18_drg_helpers as H
import s18_drg_run_helpers as U

from models_v2.s18 import drg_rule as R


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


def patch(mp, M):
    mp.setattr(M, "dx_bad", lambda *a, **k: [])        # счёты DX_T4 реальных рядов (528 / 384 / …) на синтетике не сходятся — проверяются отдельно


def bomb(mp, M, called):
    def f(*a, **k):
        called.append(1)
        raise RuntimeError("load вызван до проверки регистрации")
    mp.setattr(M, "load", f)


def test_require_passes_registered_state_with_tail_rows(tmp_path):
    r = U.reg_state(tmp_path)
    assert R.require(R.Paths(r))["ids"] == list(U.IDS)


@pytest.mark.parametrize("how", U.BREAKS)
def test_require_refuses_and_run_refuses_before_reading_rv(tmp_path, monkeypatch, how):
    r = U.reg_state(tmp_path)
    U.break_state(r, how)
    with pytest.raises(SystemExit, match="регистрац"):
        R.require(R.Paths(r))
    called = []
    bomb(monkeypatch, R, called)
    d, st = U.data(n=100)
    with pytest.raises(SystemExit):
        R.run(r, data=None, store=st)
    assert not called and not R.Paths(r).out.exists()


def test_run_cli_on_empty_root_refuses_before_rv_and_args(tmp_path):
    env = dict(os.environ, W1_ROOT=str(tmp_path))
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.drg_rule", "--run"], cwd=H.ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "регистрац" in p.stderr and not (tmp_path / "data").exists()
    for a in ([], ["--x"]):
        assert subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.drg_rule", *a], cwd=H.ROOT, env=env, capture_output=True, timeout=120).returncode == 2


def run_ok(tmp, mp, M=R, **kw):
    r = U.reg_state(tmp)
    D, st = U.data()
    patch(mp, M)
    return r, D, st, M.run(r, data=D, store=kw.get("store", st))


def test_run_writes_three_series_and_passport_then_idempotent(tmp_path, monkeypatch):
    r, D, st, out = run_ok(tmp_path, monkeypatch)
    ps = R.Paths(r)
    assert out["written"] == list(U.IDS) and ps.passport.exists() and all(ps.series[i].exists() for i in U.IDS)
    import pandas as pd
    fr = R.build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])
    for i in U.IDS:
        assert pd.read_parquet(ps.series[i]).equals(fr[i])
    before = {p.name: U.sha(p) for p in ps.out.iterdir()}
    assert R.run(r, data=D, store=st)["written"] == [] and {p.name: U.sha(p) for p in ps.out.iterdir()} == before
    assert R.check(r, D) == []


def test_run_adds_only_missing_series(tmp_path, monkeypatch):
    r = U.reg_state(tmp_path)
    D, st = U.data()
    patch(monkeypatch, R)
    ps = R.Paths(r)
    ps.out.mkdir(parents=True)
    R.build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])["RG-e"].to_parquet(ps.series["RG-e"], index=False)
    assert R.run(r, data=D, store=st)["written"] == ["RG-r", "RG-s"]


def corrupt_store_bit(D, st):
    st["rv"] = st["rv"].copy()
    i = int(np.flatnonzero(st["rv"] != 0)[5])
    st["rv"][i] = np.nextafter(st["rv"][i], 99.0)


def corrupt_store_drop(D, st):
    i = int(np.flatnonzero(st["rv"] != 0)[5])
    st["dates"], st["rv"] = np.delete(st["dates"], i), np.delete(st["rv"], i)


def corrupt_nan(D, st):
    D["DRe"] = D["DRe"].copy()
    D["DRe"][7] = np.nan


def corrupt_neg(D, st):
    D["DRr"] = D["DRr"].copy()
    D["DRr"][7] = -1.0


@pytest.mark.parametrize("corrupt", [corrupt_store_bit, corrupt_store_drop, corrupt_nan, corrupt_neg])
def test_run_refuses_before_first_write(tmp_path, monkeypatch, corrupt):
    r = U.reg_state(tmp_path)
    D, st = U.data()
    corrupt(D, st)
    patch(monkeypatch, R)
    with pytest.raises(SystemExit):
        R.run(r, data=D, store=st)
    assert not R.Paths(r).out.exists()


def test_run_refuses_foreign_dx_and_divergent_file(tmp_path, monkeypatch):
    r = U.reg_state(tmp_path)
    D, st = U.data()
    patch(monkeypatch, R)
    dx = R.Paths(r).dx
    dx.write_text(dx.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="DX_T4"):
        R.run(r, data=D, store=st)
    assert not R.Paths(r).out.exists()
    r2 = U.reg_state(tmp_path / "b")
    ps = R.Paths(r2)
    ps.out.mkdir(parents=True)
    fr = R.build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])
    other = fr["RG-e"].copy()
    other.loc[3, "F"] = other.loc[3, "F"] * 2
    other.to_parquet(ps.series["RG-e"], index=False)
    before = U.sha(ps.series["RG-e"])
    with pytest.raises(SystemExit, match="повторная запись"):
        R.run(r2, data=D, store=st)
    assert U.sha(ps.series["RG-e"]) == before and sorted(p.name for p in ps.out.iterdir()) == ["RG-e.parquet"]


def test_check_reads_only_and_catches_tampering(tmp_path, monkeypatch):
    r, D, st, _ = run_ok(tmp_path, monkeypatch)
    ps = R.Paths(r)
    assert R.check(r, D) == []
    real_build, ck = R.build, ps.ckpt

    def writing_build(*a):
        ck.write_text(ck.read_text(encoding="utf-8") + " ", encoding="utf-8")
        return real_build(*a)
    monkeypatch.setattr(R, "build", writing_build)
    assert any("не только читает" in m for m in R.check(r, D))
    monkeypatch.setattr(R, "build", real_build)
    import pandas as pd
    f = pd.read_parquet(ps.series["RG-s"])
    f.loc[400, "F"] = f.loc[400, "F"] * 1.0000001
    f.to_parquet(ps.series["RG-s"], index=False)
    assert any("RG-s" in m and "≠" in m for m in R.check(r, D))
    ps.series["RG-r"].unlink()
    assert any("есть только ряды" in m for m in R.check(r, D))


def test_check_without_series_uses_same_build_function(tmp_path, monkeypatch):
    calls = []
    real = R.build
    monkeypatch.setattr(R, "build", lambda *a: calls.append(1) or real(*a))
    D, _ = U.data()
    assert R.check(tmp_path, D) == [] and len(calls) >= 2          # ряды и вложение (DRe = DRr = W9) — одной функцией


def test_synthetic_path_calls_the_same_labels_and_build():
    tree = ast.parse((H.S18 / "drg_syn.py").read_text(encoding="utf-8"))
    called = {(n.func.value.id, n.func.attr) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)}
    assert ("RULE", "build") in called and ("RULE", "labels") in called
    imp = [n for n in ast.walk(ast.parse((H.S18 / "drg_rule.py").read_text(encoding="utf-8"))) if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [(getattr(n, "module", "") or "") + "." + a.name for n in imp for a in n.names] + [a.name for n in imp for a in n.names]
    assert not any(s in x for x in names for s in ("dre_dx", "drg_syn", "drg_eval"))    # путь выпуска без диагностики (№ 119)
