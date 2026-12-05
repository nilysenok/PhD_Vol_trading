"""Запуск листа Л3 круга 7: один запуск — 3 процесса × 1 поток; внутри ступени — сначала якоря 2017–2021. Только h5 и h22 (Т20м, Т20мс — только h22).

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st17_run --cep g,m --workers 3 --pidfile data/regen/gl3v/XGBTIK/logs/st17.pid \
      --progress PROGRESS_st17.txt > data/regen/gl3v/XGBTIK/logs/st17.log 2>&1 &

`--stupen A,B` — только эти ступени; `--proverka A,B` — только счёт готовых ячеек (ничего не считает). Готовое (ключ совпал, остатки на месте) пропускается.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data

from . import grid, st6_ostatki as O, st17_stages as S, store
from .consts import ANCHORS, DIR, MATRIX
from .st2_stages import SETKA_T5

DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
PROGRESS = [DIR / "PROGRESS_st17.txt"]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    S.register()
    _W.update(ctx=ctx, threads=threads, panel=pd.read_parquet(MATRIX), grid=grid.read_setka(SETKA_T5))


def _work(task: tuple) -> tuple:
    from .st17_cell import run_stage_cell
    st, t, h, y = task
    try:
        ctx = _W["ctx"]
        key = S.key(ctx, st, t, h, y)  # до расчёта: сводка источника на момент чтения кривых
        rows, meta, res = run_stage_cell(_W["panel"], st, t, h, y, ctx["cols"], _W["grid"], _W["threads"])
        store.save(rows, meta, key)
        O.save(res, st, t, h, y)
        return task, meta["seconds"], None
    except Exception:  # ячейка не должна ронять остальные; текст ошибки — в лог, ячейка остаётся не готовой
        return task, 0.0, traceback.format_exc()


def is_done(st: str, t: str, h: int, y: int, key) -> bool:
    return key is not None and store.is_done(st, t, h, y, key) and O.is_done(st, t, h, y)


def order(stage: str, years) -> list:
    return [(stage, t, h, y) for y in years for h in S.ST17[stage]["hs"] for t in data.TICKERS]


def proverka(stages: list, ctx: dict) -> None:
    """Печатает «готово N из M» по ступеням (все якоря 2017–2025); ничего не считает."""
    for st in stages:
        tasks = order(st, ANCHORS)
        ok = sum(is_done(*tk, S.key(ctx, *tk)) for tk in tasks)
        print(f"{st}: готово {ok} из {len(tasks)}", flush=True)


def run_batch(label: str, tasks: list, ctx: dict, workers: int, threads: int, t0: float) -> None:
    todo, blocked = [], 0
    for tk in tasks:
        key = S.key(ctx, *tk)
        if key is None:
            blocked += 1
        elif not is_done(*tk, key):
            todo.append(tk)
    print(f"{datetime.now():%H:%M:%S} {label}: всего {len(tasks)}, к счёту {len(todo)}, источник не готов {blocked}", flush=True)
    if not todo:
        return
    secs = []
    with mp.get_context("spawn").Pool(workers, _init, (ctx, threads)) as pool:
        for i, (task, sec, err) in enumerate(pool.imap_unordered(_work, todo, chunksize=1), 1):
            if err:
                print(f"ОШИБКА {task}\n{err}", flush=True)
                continue
            secs.append(sec)
            m = sum(secs) / len(secs)
            PROGRESS[0].write_text(f"обновлено {datetime.now():%d.%m.%Y %H:%M:%S}; процессов {workers}; прошло {(time.time() - t0) / 3600:.2f} ч\n"
                                   f"{label}: {i} из {len(todo)}; среднее {m:.0f} с/ячейка; осталось ≈ {(len(todo) - i) * m / workers / 3600:.2f} ч\n")
    print(f"{datetime.now():%H:%M:%S} КОНЕЦ {label}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cep")
    ap.add_argument("--stupen")
    ap.add_argument("--proverka")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st17.txt")
    a = ap.parse_args(argv)
    PROGRESS[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    ctx, t0 = S.make_ctx(data.feature_cols()), time.time()
    if a.proverka:
        return proverka(a.proverka.split(","), ctx)
    names = a.stupen.split(",") if a.stupen else [s for c in a.cep.split(",") for s in S.CHAINS[c]] if a.cep else list(S.ORDER)
    for st in names:
        for yrs in (DEV, REST):
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", order(st, yrs), ctx, a.workers, a.threads, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
