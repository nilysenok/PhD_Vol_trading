"""Р3-ЖЗ: журнал запусков zapusk — одновременные писатели, падение команды, мёртвый pid, неизвестный флаг, мутанты."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/gl3v/common/zapusk.py"
MUT_DIR = Path(os.environ.get(
    "GL3V_ZAPUSK_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3ZZ"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MUTANTS = {
    "bez_blokirovki": ("        fcntl.flock(lock, fcntl.LOCK_EX)\n", ""),
    "perezapis": ('open(path, "a", newline="", encoding="utf-8")', 'open(path, "w", newline="", encoding="utf-8")'),
}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mutant(tag: str):
    old, new = MUTANTS[tag]
    text = SRC.read_text(encoding="utf-8")
    assert old in text, f"якорь мутанта {tag} устарел"
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    p = MUT_DIR / f"zapusk_{tag}.py"
    p.write_text(text.replace(old, new), encoding="utf-8")
    return load(p, f"zapusk_{tag}")


def row(task, pid, status="running", s="2026-11-27T15:00:00+03:00", e=""):
    return {"task_id": task, "pid": pid, "started_at": s, "git_rev": "abc", "dirty": "нет", "model": "m",
            "h": "1", "resources": "r", "status": status, "out_path": "o", "rc": "", "ended_at": e, "cmd": "c"}


def hammer(z, path, n=16, rounds=12):
    """n потоков одновременно пишут по строке в свежий файл; возвращает число потерянных строк и шапок."""
    lost = 0
    for k in range(rounds):
        p = path / f"z{k}.csv"
        bar = threading.Barrier(n)

        def w(i):
            bar.wait()
            z.append(row(f"t{i}", i + 1), p)
        ts = [threading.Thread(target=w, args=(i,)) for i in range(n)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        text = p.read_text(encoding="utf-8").splitlines()
        lost += (n - len(z.read(p))) + (text.count(",".join(z.HEADER)) - 1)
    return lost


def test_concurrent_writers_all_rows_one_header(tmp_path):
    z = load(SRC, "zapusk_real")
    assert hammer(z, tmp_path) == 0


def blocked_by_lock(z, path):
    """Писатель обязан ждать, пока кто-то держит замок (детерминированно, без гонки потоков)."""
    import fcntl
    done = threading.Event()
    with open(path.with_name(path.name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t = threading.Thread(target=lambda: (z.append(row("a", 1), path), done.set()))
        t.start()
        waited = not done.wait(0.4)
        fcntl.flock(lock, fcntl.LOCK_UN)
    t.join()
    return waited


def test_writer_waits_for_lock(tmp_path):
    assert blocked_by_lock(load(SRC, "zapusk_real7"), tmp_path / "z.csv")


def test_mutant_without_lock_caught(tmp_path):
    z = mutant("bez_blokirovki")
    assert not blocked_by_lock(z, tmp_path / "z.csv"), "мутант без блокировки не пойман"


def test_mutant_overwrite_caught(tmp_path):
    z = mutant("perezapis")
    p = tmp_path / "z.csv"
    z.append(row("a", 1), p)
    z.append(row("b", 2), p)
    z_real = load(SRC, "zapusk_real2")
    p2 = tmp_path / "r.csv"
    z_real.append(row("a", 1), p2)
    z_real.append(row("b", 2), p2)
    assert len(z_real.read(p2)) == 2
    assert len(z.read(p)) < 2, "перезапись вместо добавления не поймана"


def run_start(z, tmp_path, task, cmd):
    log = tmp_path / "z.csv"
    ns = z.argparse.Namespace(task=task, model="m", h=1, threads=1, out=str(tmp_path / "out"))
    assert z.cmd_start(ns, cmd, log) == 0
    for _ in range(100):
        r = z.latest(z.read(log)).get(task)
        if r and r["status"] != "running":
            return r, log
        time.sleep(0.1)
    raise AssertionError("задача не завершилась")


def test_start_ok_and_fail(tmp_path):
    z = load(SRC, "zapusk_real3")
    r, log = run_start(z, tmp_path, "ok1", [sys.executable, "-W", "ignore", "-m", "json.tool", "--help"])
    assert r["status"] == "ok" and r["rc"] == "0" and r["ended_at"]
    r, log = run_start(z, tmp_path, "bad1", [sys.executable, "-m", "net_takogo_modulya_zapusk"])
    assert r["status"] == "fail" and r["rc"] != "0"
    assert len([x for x in z.read(log) if x["task_id"] == "bad1"]) == 2, "running + итог"
    assert z.check(log) == []


def test_dead_pid_marked_lost(tmp_path):
    z = load(SRC, "zapusk_real4")
    p = subprocess.Popen([sys.executable, "-m", "json.tool", "--help"], stdout=subprocess.DEVNULL)
    p.wait()
    log = tmp_path / "z.csv"
    z.append(row("dead", p.pid), log)
    z.append(row("live", os.getpid()), log)
    st = {r["task_id"]: r for r in z.status_rows(log)}
    assert st["dead"]["note"] == "процесс пропал" and st["live"]["note"] == ""


def test_unknown_flag_refused_without_write(tmp_path, monkeypatch):
    z = load(SRC, "zapusk_real5")
    log = tmp_path / "z.csv"
    for argv in (["start", "--bogus", "--task", "a", "--model", "m", "--h", "1", "--threads", "1", "--out", "x",
                  "--log", str(log), "--", "true"],
                 ["start", "--chek"], ["--help-me"]):
        with pytest.raises(SystemExit) as e:
            z.main(argv)
        assert e.value.code == 2
    assert not log.exists() and not (tmp_path / "x").exists()


def test_check_catches_bad_time_and_reads_only(tmp_path):
    z = load(SRC, "zapusk_real6")
    log = tmp_path / "z.csv"
    z.append(row("a", 1, "ok", s="2026-11-27T15:00:00+03:00", e="2026-11-27T14:00:00+03:00"), log)
    z.append(row("b", 2, "running", s="2026-11-27T15:00:00"), log)
    before = log.read_bytes()
    bad = z.check(log)
    assert any("раньше" in b for b in bad) and any("без пояса" in b for b in bad)
    assert log.read_bytes() == before
