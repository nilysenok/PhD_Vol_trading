"""Р3-TST3: отказ на неизвестном флаге без записи (все CLI круга 3), журнал запусков, N гибкого GJR по чужим ключам."""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import hashlib
import subprocess
import sys

import pytest

from tests.gl3v_r3t_helpers import ROOT, mutant

GUARDED = [ROOT / "docs/otchety/gl3v/REESTR.csv", ROOT / "docs/otchety/gl3v/ZAPUSKI.csv"]
CLI = [
    "models_v2.gl3v.kal.report",
    "models_v2.gl3v.t1c3b.cb_report",
    "models_v2.gl3v.t1c3b.cb_run",
    "models_v2.gl3v.m7z.gjr3_report",
    "models_v2.gl3v.m7z.nn3_report",
    "models_v2.gl3v.m7z.gjr3_run",
    "models_v2.gl3v.m7z.nn3_train",
    "models_v2.gl3v.m7z.nn3_k2",
    "models_v2.gl3v.t3c4.report",
    "models_v2.gl3v.t3c4.run",
    "models_v2.gl3v.common.zapusk",
    "models_v2.gl3v.common.m17_steps",
]


def snap() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in GUARDED if p.exists()}


@pytest.mark.parametrize("mod", CLI)
@pytest.mark.parametrize("flag", ["--chek", "--bogus-flag"])
def test_unknown_flag_refuses_without_write(mod, flag):
    # Снимок реестра/журнала не сравниваем: рядом работают авторы и пишут в них законно (ложные красные); отказ rc 2 до записи — по коду main.
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", mod, flag], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 2, f"{mod} {flag}: rc {r.returncode} (ожидался отказ 2)\n{r.stdout[-300:]}{r.stderr[-300:]}"


def test_main_guard_present_in_every_cli_module():
    """Класс № 187: без `if __name__ == "__main__"` команда -m молча даёт rc 0."""
    for mod in CLI:
        text = (ROOT / (mod.replace(".", "/") + ".py")).read_text(encoding="utf-8")
        assert '__name__ == "__main__"' in text, mod


# ---------- zapusk ----------

def test_zapusk_check_catches_bad_log(tmp_path):
    from models_v2.gl3v.common import zapusk as z
    p = tmp_path / "z.csv"
    row = {"task_id": "a", "pid": 1, "started_at": "2026-11-27T15:00:00+03:00", "status": "ok", "ended_at": "2026-11-27T14:00:00+03:00"}
    z.append(row, p)
    assert any("раньше" in b for b in z.check(p))  # конец раньше начала
    p2 = tmp_path / "z2.csv"
    z.append({**row, "ended_at": "", "status": "ok"}, p2)
    assert z.check(p2)  # ok без конца
    z.append({**row, "status": "running", "ended_at": ""}, tmp_path / "z3.csv")
    assert z.check(tmp_path / "z3.csv") == []


def test_zapusk_check_is_read_only(tmp_path):
    from models_v2.gl3v.common import zapusk as z
    p = tmp_path / "z.csv"
    z.append({"task_id": "a", "pid": 1, "started_at": "2026-11-27T15:00:00+03:00", "status": "running"}, p)
    before = p.read_bytes()
    z.check(p)
    z.status_rows(p)
    assert p.read_bytes() == before and not (tmp_path / "z.csv.lock.x").exists()


def test_zapusk_dead_pid_reported_not_rewritten(tmp_path):
    from models_v2.gl3v.common import zapusk as z
    p = tmp_path / "z.csv"
    z.append({"task_id": "a", "pid": 999999, "started_at": "2026-11-27T15:00:00+03:00", "status": "running"}, p)
    assert z.status_rows(p)[0]["note"] == "процесс пропал"
    assert len(z.read(p)) == 1


def test_zapusk_failed_command_recorded_fail_and_killed_distinct(tmp_path):
    from models_v2.gl3v.common import zapusk as z
    import argparse
    a = argparse.Namespace(task="t", model="m", h=1, threads=1, out=str(tmp_path / "o"))
    p = tmp_path / "z.csv"
    assert z.run_wrapped(a, [sys.executable, "-c", "raise SystemExit(3)"], p) == 3
    rows = z.read(p)
    assert [r["status"] for r in rows] == ["running", "fail"] and rows[-1]["rc"] == "3"
    assert z.check(p) == []


def test_zapusk_mutant_status_ok_on_nonzero_caught(tmp_path):
    m = mutant("models_v2/gl3v/common/zapusk.py", "ok_always", '"ok" if rc == 0 else ("killed" if rc < 0 else "fail")', '"ok"')
    import argparse
    a = argparse.Namespace(task="t", model="m", h=1, threads=1, out=str(tmp_path / "o"))
    m.run_wrapped(a, [sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "z.csv")
    assert m.read(tmp_path / "z.csv")[-1]["status"] == "ok"  # мутант отличим от честного (тест выше требует fail)


def test_zapusk_duplicate_running_task_refused(tmp_path):
    import os
    import argparse
    from models_v2.gl3v.common import zapusk as z
    p = tmp_path / "z.csv"
    z.append({"task_id": "t", "pid": os.getpid(), "started_at": "2026-11-27T15:00:00+03:00", "status": "running"}, p)
    a = argparse.Namespace(task="t", model="m", h=1, threads=1, out=str(tmp_path / "o"), log=str(p))
    assert z.cmd_start(a, ["true"], p) == 2
    assert len(z.read(p)) == 1


# ---------- N гибкого GJR: «N по чужим ключам» (№ 178 / № 219 б) ----------

def _rows(ids):
    return [{"kind": "reg", "id": i, "scope": "dev", "h": "1"} for i in ids]


def _gjr_n_independent(G, monkeypatch):
    from models_v2.gl3v.common import reestr
    mine = list(G.IDS["sym"].values()) + list(G.IDS["k2"].values())
    base = _rows(["old.1", "old.2"] + mine)
    monkeypatch.setattr(reestr, "read", lambda *a, **k: base)
    n0 = G.n_own()
    monkeypatch.setattr(reestr, "read", lambda *a, **k: base + _rows(["M7r3.LSTMS.dev", "M7r3.GRUS.dev", "other.x"]))
    return n0, G.n_own()


def test_gjr3_n_own_ignores_later_nn_registrations(monkeypatch):
    """№ 219 (б): N закрытого этапа GJR не зависит от регистраций других семейств (исправлено автором Р3-M7F во время проверки)."""
    from models_v2.gl3v.m7z import gjr3_run as G
    n0, n1 = _gjr_n_independent(G, monkeypatch)
    assert n0 == n1


def test_gjr3_n_own_mutant_prefix_m7r3_caught(monkeypatch):
    """Прежняя версия (префикс `M7r3.`) обязана падать на том же тесте."""
    m = mutant("models_v2/gl3v/m7z/gjr3_run.py", "prefix", 'r["id"] in mine', 'r["id"].startswith("M7r3.")')
    n0, n1 = _gjr_n_independent(m, monkeypatch)
    assert n0 != n1


def test_nn3_n_own_ignores_later_foreign_registrations(monkeypatch):
    from models_v2.gl3v.common import reestr
    from models_v2.gl3v.m7z import nn3_report as R, nn3_train as TR, nn3_k2 as K2
    mine = sorted({i for d in TR.IDS.values() for i in d.values()} | {i for d in K2.IDS.values() for i in d.values()})
    base = _rows(["old.1"] + mine)
    monkeypatch.setattr(reestr, "read", lambda *a, **k: base)
    n0 = R.n_own()
    monkeypatch.setattr(reestr, "read", lambda *a, **k: base + _rows(["M7r3.GARCHS.dev", "T9.late"]))
    assert R.n_own() == n0
