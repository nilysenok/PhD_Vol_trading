"""Запуск листа Л6 круга 7 (Т20в): один запуск — до 3 процессов × 1 поток; внутри ступени — сначала якоря 2017–2021. Только h5 и h22.

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st20_run --cep w100 --workers 3 --pidfile data/regen/gl3v/XGBTIK/logs/st20.pid \
      --progress PROGRESS_st20.txt > data/regen/gl3v/XGBTIK/logs/st20_w100.log 2>&1 &

`--cep w100` (ω = 1: T20v100_5, T12_20v100), `w10` (ω = 0,1: T20v10_5, T12_20v10); `--stupen A,B` — только эти ступени; `--proverka A,B` — только счёт готовых ячеек.
Готовое (ключ совпал, остатки на месте) пропускается. Задание ω = 1 — одна пара (h, якорь) на все 17 бумаг (одна модель), задание ω = 0,1 — одна (бумага, h, якорь).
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

from . import grid, st6_ostatki as O, st20_stages as S, store
from .consts import ANCHORS, DIR, MATRIX
from .st2_stages import SETKA_T5
from .st12_har import components

DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
PROGRESS = [DIR / "PROGRESS_st20.txt"]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    S.register()
    panel = pd.read_parquet(MATRIX)
    _W.update(ctx=ctx, threads=threads, panel=panel, comps=components(panel), grid=grid.read_setka(SETKA_T5), cs=None)


def outs_of(task: tuple) -> list:
    """Бумаги, ячейки которых считает задание (ω = 1 — все 17, иначе одна)."""
    return list(data.TICKERS) if task[1] is None else [task[1]]


def _work(task: tuple) -> tuple:
    from .st20_cell import run_group, setup_all
    st, _, h, y = task
    try:
        ctx = _W["ctx"]
        keys = {t: S.key(ctx, st, t, h, y) for t in outs_of(task)}  # до расчёта: сводка источника на момент чтения кривых
        outs = [t for t in outs_of(task) if not is_done(st, t, h, y, keys[t])]
        if _W["cs"] is None or _W["cs"][0] != (h, y):
            _W["cs"] =((h, y), setup_all(_W["panel"], _W["comps"], h, y, ctx["cols"], data.TICKERS))
        res = run_group(_W["cs"][1], st, h, y, _W["grid"], outs, _W["threads"])
        for t, (rows, meta, ostatki) in res.items():
            store.save(rows, meta, keys[t])
            O.save(ostatki, st, t, h, y)
        return task, max(m["seconds"] for _, m, _ in res.values()), None
    except Exception:  # задание не должно ронять остальные; текст ошибки — в лог, ячейка остаётся не готовой
        return task, 0.0, traceback.format_exc()


def is_done(st: str, t: str, h: int, y: int, key) -> bool:
    return key is not None and store.is_done(st, t, h, y, key) and O.is_done(st, t, h, y)


def order(stage: str, years) -> list:
    """Задания ступени: (ступень, бумага или None для ω = 1, h, якорь)."""
    ts = [None] if S.is_group(stage) else list(data.TICKERS)
    return [(stage, t, h, y) for y in years for h in S.ST20[stage]["hs"] for t in ts]


def proverka(stages: list, ctx: dict) -> None:
    """Печатает «готово N из M» по ступеням (все якоря 2017–2025); ничего не считает."""
    for st in stages:
        cells = [(st, t, h, y) for y in ANCHORS for h in S.ST20[st]["hs"] for t in data.TICKERS]
        ok = sum(is_done(*c, S.key(ctx, *c)) for c in cells)
        print(f"{st}: готово {ok} из {len(cells)}", flush=True)


def run_batch(label: str, tasks: list, ctx: dict, workers: int, threads: int, t0: float) -> None:
    todo, blocked = [], 0
    for tk in tasks:
        keys = [S.key(ctx, tk[0], t, *tk[2:]) for t in outs_of(tk)]
        if None in keys:
            blocked += 1
        elif not all(is_done(tk[0], t, tk[2], tk[3], k) for t, k in zip(outs_of(tk), keys)):
            todo.append(tk)
    print(f"{datetime.now():%H:%M:%S} {label}: заданий {len(tasks)}, к счёту {len(todo)}, источник не готов {blocked}", flush=True)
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
                                   f"{label}: {i} из {len(todo)}; среднее {m:.0f} с/задание; осталось ≈ {(len(todo) - i) * m / workers / 3600:.2f} ч\n")
    print(f"{datetime.now():%H:%M:%S} КОНЕЦ {label}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cep")
    ap.add_argument("--stupen")
    ap.add_argument("--proverka")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st20.txt")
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
