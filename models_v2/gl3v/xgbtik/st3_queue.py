"""Очередь после освобождения процессов: ждёт конца прогонов из `st2.pid` и `krug1.pid` (опрос раз в минуту, их файлы не меняет), затем
по очереди запускает (подпроцессы с ожиданием): T6b,T6v (st2_run, 4×1) → ступени Т4б/Т4 листа 3 (st3_run, 6×1).

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st3_queue > data/regen/gl3v/XGBTIK/logs/st3_queue.log 2>&1 &
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime

from .consts import DIR

LOGS = DIR / "logs"
WAIT = ("st2.pid", "krug1.pid")
CMDS = (["models_v2.gl3v.xgbtik.st2_run", "--stupen", "T6b,T6v", "--workers", "4", "--threads", "1"],
        ["models_v2.gl3v.xgbtik.st3_run", "--stupen", "T4b_2,T4b_3,T4b_4,T6_4b_2,T6_4b_3,T6_4b_4,T4_2,T4_3,T4_4,T6_4_2,T6_4_3,T6_4_4",
         "--workers", "6", "--threads", "1", "--progress", "PROGRESS_st3_ochered.txt"])


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def pids() -> list:
    out = []
    for n in WAIT:
        p = LOGS / n
        if p.exists() and p.read_text().strip().isdigit():
            out.append(int(p.read_text().strip()))
    return out


def log(msg: str) -> None:
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} {msg}", flush=True)


def main() -> None:
    (LOGS / "st3_queue.pid").write_text(f"{os.getpid()}\n")
    wait = pids()
    log(f"жду pid {wait}")
    while any(alive(p) for p in wait):
        time.sleep(60)
    for c in CMDS:
        log("запуск: python3 -m " + " ".join(c))
        r = subprocess.run([sys.executable, "-m"] + c, env={**os.environ, "OMP_NUM_THREADS": "1"})
        log(f"конец (код {r.returncode}): {c[0]}")
    log("КОНЕЦ очереди")


if __name__ == "__main__":
    main()
