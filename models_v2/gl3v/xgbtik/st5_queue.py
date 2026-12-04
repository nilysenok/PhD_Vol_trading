"""Очередь листа 5: ждёт конца прогонов из `krug1.pid` и `st5.pid` (T10_a; чтобы мои процессы не складывались свыше 5; опрос раз в минуту,
чужие pid-файлы не меняет), затем запускает (подпроцессом, с ожиданием) T5b → T6_5b → T10_b на 5×1.

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st5_queue > data/regen/gl3v/XGBTIK/logs/st5_queue.log 2>&1 &
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

from .consts import DIR
from .st3_queue import alive, log  # только вызов функций; файл st3_queue.py не меняется

LOGS = DIR / "logs"
WAIT = ("krug1.pid", "st5.pid")
CMD = ["models_v2.gl3v.xgbtik.st5_run", "--nabor", "b", "--workers", "5", "--threads", "1", "--progress", "PROGRESS_st5_ochered.txt"]


def pids() -> list:
    out = []
    for n in WAIT:
        p = LOGS / n
        if p.exists() and p.read_text().strip().isdigit():
            out.append(int(p.read_text().strip()))
    return out


def main() -> None:
    (LOGS / "st5_queue.pid").write_text(f"{os.getpid()}\n")
    wait = pids()
    log(f"жду pid {wait}")
    while any(alive(p) for p in wait):
        time.sleep(60)
    log("запуск: python3 -m " + " ".join(CMD))
    r = subprocess.run([sys.executable, "-m"] + CMD, env={**os.environ, "OMP_NUM_THREADS": "1"})
    log(f"конец (код {r.returncode}): {CMD[0]}")
    log("КОНЕЦ очереди")


if __name__ == "__main__":
    main()
