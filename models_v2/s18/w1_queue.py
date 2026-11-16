"""W1-QUEUE (Ж-274 п. 5; роль I): общая очередь тяжёлых расчётов волны (> 2 мин CPU или > 2 потоков).
`run --team X [--threads k] [--slots 4] [--wait S] -- <команда ...>`: файловый семафор (flock на `data/regen/harj_struct/W1/.slots/slot<i>.lock`, слот = один процесс; по умолчанию 4 слота при 12 ядрах, k ≤ 12 // слотов = 3);
в окружение — OMP/MKL/OPENBLAS/NUMEXPR/VECLIB/TORCH_NUM_THREADS = k (по умолчанию 1); отказ ДО запуска: свободный диск < 40 ГБ (Ж-147) или свободная память < 3 ГБ (free + inactive + speculative по vm_stat);
журнал `data/regen/harj_struct/W1/queue.log` (время машины, команда, слот, rc; дописывание под flock). Слот освобождается ОС при любом завершении процесса (в т. ч. при убийстве).
`status` — занятые слоты (команда, поток, pid, время взятия). Код возврата `run` = код возврата команды (отказ очереди — 3, ожидание исчерпано — 4).
Запуск: python3 -W ignore -m models_v2.s18.w1_queue run --team A --threads 2 -- python3 -W ignore -m models_v2.s18.w1_stage ... | status"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/regen/harj_struct/W1"
LOG, SLOTS = BASE / "queue.log", BASE / ".slots"
MIN_DISK, MIN_MEM, CORES, N_SLOTS = 40 * 2**30, 3 * 2**30, 12, 4
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TORCH_NUM_THREADS")


def now() -> str:
    return dt.datetime.now().strftime("%d.%m.%Y %H:%M:%S")


def free_mem() -> int:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    pages = sum(int(l.split(":")[1].strip(" .")) for l in out.splitlines() if l.split(":")[0] in ("Pages free", "Pages inactive", "Pages speculative"))
    return pages * page


def refuse_reason(path: Path = ROOT) -> str:
    d, m = shutil.disk_usage(path).free, free_mem()
    return ("диск: свободно %.1f ГБ < 40 ГБ (Ж-147)" % (d / 2**30) if d < MIN_DISK else "") or ("память: свободно %.1f ГБ < 3 ГБ" % (m / 2**30) if m < MIN_MEM else "")


def log(team: str, event: str, slot, rc, cmd: list) -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write("%s\t%s\tслот %s\t%s\trc %s\t%s\n" % (now(), team, slot, event, rc, " ".join(cmd)))


def take_slot(n: int, wait: float):
    SLOTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        for i in range(n):
            f = (SLOTS / ("slot%d.lock" % i)).open("a+")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return i, f
            except OSError:
                f.close()
        if wait and time.time() - t0 > wait:
            return None, None
        time.sleep(2)


def run(team: str, threads: int, n: int, wait: float, cmd: list, wave: str = "W1") -> int:
    from models_v2.s18.w1_reg_w2 import WAVE_TEAMS     # таблица волн: --wave Wk принимает команды волны (общие слоты и журнал с W1)
    real, team = team, ("A" if team and team in WAVE_TEAMS.get(wave, "") else team)
    if team not in tuple("ABCDEF") or not cmd or not 1 <= threads <= CORES // n:
        print("очередь: нужны --team A…F (при --wave Wk — команды волны: W2 G…J, W3 K…N, W4 O), команда после --, 1 ≤ --threads ≤ %d" % (CORES // n))
        return 3
    team = real
    why = refuse_reason()
    if why:
        log(team, "отказ: " + why, "-", 3, cmd)
        print("очередь отказала: " + why)
        return 3
    i, f = take_slot(n, wait)
    if f is None:
        log(team, "ожидание исчерпано", "-", 4, cmd)
        return 4
    f.seek(0)
    f.truncate()
    p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **{v: str(threads) for v in THREAD_VARS}})
    f.write(json.dumps(dict(team=team, pid=p.pid, since=now(), threads=threads, cmd=" ".join(cmd)), ensure_ascii=False))
    f.flush()
    log(team, "старт", i, "-", cmd)
    try:
        rc = p.wait()
    except KeyboardInterrupt:
        p.terminate()
        rc = p.wait()
    f.truncate(0)
    log(team, "конец", i, rc, cmd)
    f.close()
    return rc


def status(n: int = N_SLOTS) -> list:
    rows = []
    for i in range(n):
        p = SLOTS / ("slot%d.lock" % i)
        if not p.exists():
            rows.append("слот %d: свободен" % i)
            continue
        with p.open("a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                rows.append("слот %d: свободен" % i)
            except OSError:
                f.seek(0)
                rows.append("слот %d: занят %s" % (i, f.read().strip() or "(метаданные пишутся)"))
    return rows


def main(argv) -> int:
    if argv[:1] == ["status"]:
        print("\n".join(status()))
        print("ресурсы: диск свободно %.1f ГБ, память свободно %.1f ГБ; отказ: %s" % (shutil.disk_usage(ROOT).free / 2**30, free_mem() / 2**30, refuse_reason() or "нет"))
        return 0
    if argv[:1] == ["run"] and "--" in argv:
        head, cmd = argv[1:argv.index("--")], argv[argv.index("--") + 1:]
        opt = lambda k, d: type(d)(head[head.index(k) + 1]) if k in head else d
        return run(opt("--team", "").upper(), opt("--threads", 1), opt("--slots", N_SLOTS), opt("--wait", 0.0), cmd, opt("--wave", "W1"))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
