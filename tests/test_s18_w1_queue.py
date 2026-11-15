"""W1-QUEUE-T: очередь `w1_queue` — потоки в окружении, отказ при k > 3 (12 ядер / 4 слота), занятые слоты, диск/память, журнал, код возврата. Без тяжёлых запусков: команда — крошечный скрипт в tmp_path.
Пути очереди подменяются на tmp_path; боевой `queue.log` и `.slots` не трогаются. Модуль под тестом — боевой; при `W1_MUT_DIR` — копия `w1_queue.py` оттуда."""
import fcntl
import importlib.util
import json
import os
import sys
from collections import namedtuple
from pathlib import Path

import pytest


def _module():
    d = os.environ.get("W1_MUT_DIR")
    if not d:
        from models_v2.s18 import w1_queue
        return w1_queue
    spec = importlib.util.spec_from_file_location("w1_queue_under_test", Path(d) / "w1_queue.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


Q = _module()
VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TORCH_NUM_THREADS")
GB = 2**30
SCRIPT = ("import json, os, sys, fcntl, pathlib\n"
          "slots = sorted(pathlib.Path(sys.argv[2]).glob('slot*.lock'))\n"
          "busy = []\n"
          "for p in slots:\n"
          "    f = open(p, 'a+')\n"
          "    try:\n        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN)\n    except OSError:\n        busy.append(p.name)\n"
          "pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(env={k: os.environ.get(k) for k in %r}, busy=busy)))\n"
          "sys.exit(int(os.environ.get('W1T_RC', '0')))\n") % (VARS,)


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    monkeypatch.setattr(Q, "BASE", base)
    monkeypatch.setattr(Q, "LOG", base / "queue.log")
    monkeypatch.setattr(Q, "SLOTS", base / ".slots")
    monkeypatch.setattr(Q, "ROOT", tmp_path)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    (tmp_path / "cmd.py").write_text(SCRIPT, encoding="utf-8")
    return dict(base=base, out=tmp_path / "out.json", cmd=[sys.executable, str(tmp_path / "cmd.py"), str(tmp_path / "out.json"), str(base / ".slots")], tmp=tmp_path)


def _res(q):
    return json.loads(q["out"].read_text())


def test_threads_in_environment_and_slot_held_during_run(q):
    assert Q.run("A", 2, 4, 0.0, q["cmd"]) == 0
    r = _res(q)
    assert r["env"] == {v: "2" for v in VARS}
    assert r["busy"] == ["slot0.lock"]                       # слот занят ровно на время процесса
    assert all(s.endswith("свободен") for s in Q.status())


@pytest.mark.parametrize("k", [1, 2, 3])
def test_threads_up_to_three_allowed(q, k):
    assert Q.run("B", k, 4, 0.0, q["cmd"]) == 0 and _res(q)["env"]["OMP_NUM_THREADS"] == str(k)


def test_default_threads_is_one_via_main(q):
    assert Q.main(["run", "--team", "c", "--"] + q["cmd"]) == 0                  # команда в нижнем регистре принимается (.upper())
    assert _res(q)["env"] == {v: "1" for v in VARS}


@pytest.mark.parametrize("k", [4, 5, 12, 0, -1])
def test_refuses_threads_over_three_or_below_one_and_runs_nothing(q, k):
    assert Q.run("A", k, 4, 0.0, q["cmd"]) == 3
    assert not q["out"].exists()


def test_threads_bound_follows_slot_count(q):
    assert Q.run("A", 4, 2, 0.0, q["cmd"]) == 0              # 12 // 2 = 6 потоков на слот
    assert Q.run("A", 7, 2, 0.0, q["cmd"]) == 3


@pytest.mark.parametrize("team,cmd", [("G", None), ("", None), ("A", [])])
def test_refuses_bad_team_or_empty_command(q, team, cmd):
    assert Q.run(team, 1, 4, 0.0, q["cmd"] if cmd is None else cmd) == 3
    assert not q["out"].exists()


def test_exit_code_of_command_is_returned(q, monkeypatch):
    monkeypatch.setenv("W1T_RC", "7")
    assert Q.run("A", 1, 4, 0.0, q["cmd"]) == 7
    assert all(s.endswith("свободен") for s in Q.status())   # слот свободен и при ненулевом rc


def _hold(n):
    Q.SLOTS.mkdir(parents=True, exist_ok=True)
    fs = []
    for i in n:
        f = (Q.SLOTS / ("slot%d.lock" % i)).open("a+")
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fs.append(f)
    return fs


def test_all_slots_busy_wait_exhausted_rc4_and_nothing_runs(q):
    fs = _hold(range(4))
    try:
        assert Q.run("A", 1, 4, 0.3, q["cmd"]) == 4
        assert not q["out"].exists()
        assert sum("занят" in s for s in Q.status()) == 4
        assert "ожидание исчерпано" in Q.LOG.read_text(encoding="utf-8") and "rc 4" in Q.LOG.read_text(encoding="utf-8")
    finally:
        [f.close() for f in fs]


def test_takes_the_only_free_slot(q):
    fs = _hold([0, 1, 2])
    try:
        assert Q.run("A", 1, 4, 0.3, q["cmd"]) == 0
        assert _res(q)["busy"] == ["slot0.lock", "slot1.lock", "slot2.lock", "slot3.lock"]
        assert "слот 3" in Q.LOG.read_text(encoding="utf-8")
    finally:
        [f.close() for f in fs]


def test_slot_count_limits_parallelism(q):
    fs = _hold([0, 1])
    try:
        assert Q.run("A", 1, 2, 0.3, q["cmd"]) == 4          # при --slots 2 слоты 2, 3 не берутся
    finally:
        [f.close() for f in fs]


def test_status_free_and_busy_lines(q):
    assert Q.status() == ["слот %d: свободен" % i for i in range(4)]
    fs = _hold([1])
    try:
        st = Q.status()
        assert st[1].startswith("слот 1: занят") and st[0].endswith("свободен") and st[2].endswith("свободен")
    finally:
        [f.close() for f in fs]


DU = namedtuple("du", "total used free")


@pytest.mark.parametrize("disk_gb,mem_gb,refused", [(39.9, 8, True), (40, 8, False), (100, 2.9, True), (100, 3, False), (10, 1, True)])
def test_refusal_thresholds_disk_40_mem_3(q, monkeypatch, disk_gb, mem_gb, refused):
    monkeypatch.undo()                                       # вернуть боевой refuse_reason, затем подменить только ресурсы
    monkeypatch.setattr(Q, "BASE", q["base"])
    monkeypatch.setattr(Q, "LOG", q["base"] / "queue.log")
    monkeypatch.setattr(Q, "SLOTS", q["base"] / ".slots")
    monkeypatch.setattr(Q, "ROOT", q["tmp"])
    monkeypatch.setattr(Q.shutil, "disk_usage", lambda p: DU(10**13, 0, int(disk_gb * GB)))
    monkeypatch.setattr(Q, "free_mem", lambda: int(mem_gb * GB))
    rc = Q.run("A", 1, 4, 0.0, q["cmd"])
    assert (rc == 3) is refused and q["out"].exists() is (not refused)
    assert ("отказ" in Q.LOG.read_text(encoding="utf-8")) is refused if Q.LOG.exists() else refused is False


def test_log_records_start_end_rc_and_appends(q, monkeypatch):
    Q.run("A", 1, 4, 0.0, q["cmd"])
    monkeypatch.setenv("W1T_RC", "5")
    Q.run("B", 1, 4, 0.0, q["cmd"])
    rows = [l.split("\t") for l in Q.LOG.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and [(r[1], r[3]) for r in rows] == [("A", "старт"), ("A", "конец"), ("B", "старт"), ("B", "конец")]
    assert rows[1][4] == "rc 0" and rows[3][4] == "rc 5" and "cmd.py" in rows[0][5]


def test_refusal_goes_to_log_with_reason(q, monkeypatch):
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "диск: тест")
    assert Q.run("A", 1, 4, 0.0, q["cmd"]) == 3
    assert "отказ: диск: тест" in Q.LOG.read_text(encoding="utf-8") and not q["out"].exists()


def test_main_without_args_and_status_exit_codes(q, capsys):
    assert Q.main([]) == 2 and Q.main(["status"]) == 0
    assert "слот 0: свободен" in capsys.readouterr().out
