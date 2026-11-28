"""Журнал вычислительных запусков gl3-v (Ж-313 п. 11): только добавление строк-событий под fcntl-блокировкой.

Состояние задачи — последняя строка по task_id. Команды: start (фон, nohup-стиль), status, --check (ничего не пишет).
Использование: python3 -W ignore -m models_v2.gl3v.common.zapusk start --task ID --model M --h H --threads N --out PATH -- <команда>
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOG = ROOT / "docs/otchety/gl3v/ZAPUSKI.csv"
HEADER = ["task_id", "pid", "started_at", "git_rev", "dirty", "model", "h", "resources",
          "status", "out_path", "rc", "ended_at", "cmd"]
STATUSES = ("running", "ok", "fail", "killed")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path: Path = LOG) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append(row: dict, path: Path = LOG) -> None:
    """Добавляет одну строку в конец под блокировкой (файл-замок рядом); шапка пишется один раз, под замком."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HEADER)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in HEADER})


def latest(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        out[r["task_id"]] = r
    return out


def alive(pid: int) -> bool:
    r = subprocess.run(["ps", "-p", str(pid), "-o", "pid="], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() != ""


from models_v2.gl3v.common.zapusk_zam import _git, git_rev  # noqa: E402  (абсолютный импорт: тесты грузят файл без пакета; Р4-COV п. 4)


def _resources(threads: int) -> str:
    t = str(threads)
    return f"процессов=1; OMP_NUM_THREADS={t}; NUMBA_NUM_THREADS={t}; TORCH_NUM_THREADS={t}"


def run_wrapped(a, cmd: list[str], path: Path = LOG) -> int:
    """Тело фонового обёртчика: запускает команду, пишет running (pid команды), по завершении — итог."""
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), NUMBA_NUM_THREADS=str(a.threads),
               TORCH_NUM_THREADS=str(a.threads))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.task}.log", "ab") as lg:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lg, stderr=subprocess.STDOUT)
        row = {"task_id": a.task, "pid": p.pid, "started_at": now(), "git_rev": git_rev(cmd),
               "dirty": "да" if _git("status", "--porcelain", "--untracked-files=no") else "нет",
               "model": a.model, "h": a.h, "resources": _resources(a.threads), "status": "running",
               "out_path": str(out), "cmd": " ".join(cmd)}
        append(row, path)
        rc = p.wait()
    row.update(status="ok" if rc == 0 else ("killed" if rc < 0 else "fail"), rc=rc, ended_at=now())
    append(row, path)
    return rc


def cmd_start(a, cmd: list[str], path: Path = LOG) -> int:
    if not cmd:
        print("нет команды после --", file=sys.stderr)
        return 2
    last = latest(read(path)).get(a.task)
    if last and last["status"] == "running" and alive(int(last["pid"])):
        print(f"задача {a.task} уже идёт (pid {last['pid']})", file=sys.stderr)
        return 2
    args = [sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.common.zapusk", "_run", "--task", a.task,
            "--model", a.model, "--h", str(a.h), "--threads", str(a.threads), "--out", a.out, "--log", str(path),
            "--", *cmd]
    subprocess.Popen(args, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        if a.task in latest(read(path)):
            print(f"запущено: {a.task}")
            return 0
        time.sleep(0.1)
    print("строка running не появилась за 10 с", file=sys.stderr)
    return 1


def status_rows(path: Path = LOG) -> list[dict]:
    rows = []
    for r in latest(read(path)).values():
        r = dict(r)
        r["note"] = ""
        if r["status"] == "running" and not alive(int(r["pid"])):
            r["note"] = "процесс пропал"
        rows.append(r)
    return rows


def cmd_status(path: Path = LOG, only_active: bool = True) -> int:
    print("task_id\tpid\tstatus\tstarted_at\tmodel\th\tgit_rev\tdirty\tnote")
    for r in status_rows(path):
        if only_active and r["status"] != "running" and not r["note"]:
            continue
        print("\t".join([r["task_id"], r["pid"], r["status"], r["started_at"], r["model"], r["h"],
                         r["git_rev"][:10], r["dirty"], r["note"]]))
    return 0


def check(path: Path = LOG) -> list[str]:
    """Формат и монотонность времени; ничего не пишет."""
    bad: list[str] = []
    if not Path(path).exists():
        return bad
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        if next(rd, None) != HEADER:
            return ["шапка не совпадает"]
    prev: dict[str, datetime] = {}
    for i, r in enumerate(read(path), start=2):
        try:
            s = datetime.fromisoformat(r["started_at"])
            e = datetime.fromisoformat(r["ended_at"]) if r["ended_at"] else None
            if s.tzinfo is None or (e is not None and e.tzinfo is None):
                bad.append(f"строка {i}: время без пояса")
            if r["status"] not in STATUSES:
                bad.append(f"строка {i}: статус {r['status']!r}")
            if (r["status"] == "running") != (e is None):
                bad.append(f"строка {i}: ended_at не соответствует статусу")
            if e is not None and e < s:
                bad.append(f"строка {i}: ended_at раньше started_at")
            t = e or s
            if r["task_id"] in prev and t < prev[r["task_id"]]:
                bad.append(f"строка {i}: время события раньше предыдущего по {r['task_id']}")
            prev[r["task_id"]] = max(t, prev.get(r["task_id"], t))
            int(r["pid"])
        except (ValueError, KeyError) as ex:
            bad.append(f"строка {i}: {ex}")
    return bad


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, cmd = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(prog="zapusk")
    ap.add_argument("--check", action="store_true")
    sub = ap.add_subparsers(dest="c")
    for name in ("start", "_run"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--h", type=int, required=True)
        p.add_argument("--threads", type=int, required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--log", default=str(LOG))
    st = sub.add_parser("status")
    st.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)  # неизвестный флаг — SystemExit(2) до любой записи
    if a.check:
        bad = check()
        print("\n".join(bad) if bad else "OK")
        return 1 if bad else 0
    if a.c == "start":
        return cmd_start(a, cmd, Path(a.log))
    if a.c == "_run":
        return run_wrapped(a, cmd, Path(a.log))
    if a.c == "status":
        return cmd_status(only_active=not a.all)
    ap.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
