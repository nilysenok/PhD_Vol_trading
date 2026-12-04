"""Запуск ячеек: `python3 -m models_v2.gl3v.xgbtik.run --stupen T3a,T1,T3b,T0 --workers 6 --threads 1`.

Порядок внутри ступени: сначала якоря 2017–2021 (все бумаги и горизонты), затем 2022–2025. Готовые ячейки (ключ совпал)
пропускаются. PROGRESS.txt обновляется после каждой ячейки. Фильтры `--tiker`, `--h`, `--yakor` — для проб.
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

from . import grid, store
from .consts import ANCHORS, DIR, HORIZONS, MATRIX, SETKA, STAGES, stage_spec

PROGRESS = DIR / "PROGRESS.txt"
_W: dict = {}


def _keys(stage: str, ticker: str, h: int, year: int, ctx: dict) -> str:
    return store.cell_key(ctx["matrix"], ctx["setka"], ctx["code"], ctx["specs"][stage], ticker, h, year)


def tasks(stages: list, tickers: list, hs, years) -> list:
    out = []
    for st in stages:
        names = ["ALL"] if STAGES[st][1] else tickers
        for phase in ([y for y in years if y <= 2021], [y for y in years if y > 2021]):
            out += [(st, t, h, y) for y in phase for h in hs for t in names]
    return out


def _init(ctx: dict, threads: int) -> None:
    _W.update(ctx=ctx, threads=threads, panel=pd.read_parquet(MATRIX), grid=grid.read_setka())


def _work(task: tuple) -> tuple:
    from .cell import run_cell
    st, tk, h, y = task
    try:
        ctx = _W["ctx"]
        rows, meta = run_cell(_W["panel"], st, tk, h, y, ctx["cols"], _W["grid"], n_jobs=_W["threads"])
        store.save(rows, meta, _keys(st, tk, h, y, ctx))
        return task, meta["seconds"], None
    except Exception:  # ячейка не должна ронять остальные; текст ошибки — в лог, ячейка остаётся не готовой
        return task, 0.0, traceback.format_exc()


def _progress(stages: list, total: dict, done: dict, secs: dict, workers: int, t0: float) -> None:
    allsec = [s for v in secs.values() for s in v]
    lines = [f"обновлено {datetime.now():%d.%m.%Y %H:%M:%S}; процессов {workers}; в этом запуске прошло {(time.time() - t0) / 3600:.2f} ч"]
    eta = 0.0
    for st in stages:
        rem = total[st] - done[st]
        mean = (sum(secs[st]) / len(secs[st])) if secs[st] else ((sum(allsec) / len(allsec)) * (17 if STAGES[st][1] else 1) if allsec else float("nan"))
        e = rem * mean / workers / 3600
        eta += 0 if e != e else e
        lines.append(f"{st}: готово {done[st]} из {total[st]}; среднее {mean:.0f} с/ячейка; осталось ≈ {e:.1f} ч"
                     + ("" if secs[st] else " (оценка по другим ступеням)"))
    lines.append(f"всего осталось ≈ {eta:.1f} ч (грубая оценка: среднее по уже посчитанным, без поправки на рост обучающей выборки)")
    PROGRESS.write_text("\n".join(lines) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tiker")
    ap.add_argument("--h")
    ap.add_argument("--yakor")
    ap.add_argument("--pidfile")
    a = ap.parse_args(argv)
    if a.pidfile:
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    from models_v2.gl3v.common import data
    stages = a.stupen.split(",")
    tickers = a.tiker.split(",") if a.tiker else list(data.TICKERS)
    hs = [int(x) for x in a.h.split(",")] if a.h else list(HORIZONS)
    years = [int(x) for x in a.yakor.split(",")] if a.yakor else list(ANCHORS)
    cols = data.feature_cols()
    ctx = {"matrix": store.sha_file(MATRIX), "setka": store.sha_file(SETKA), "code": store.code_sha(), "cols": cols,
           "specs": {s: stage_spec(s, cols) for s in stages}}
    todo_all = tasks(stages, tickers, hs, years)
    total = {s: sum(1 for t in todo_all if t[0] == s) for s in stages}
    todo = [t for t in todo_all if not store.is_done(*t, _keys(*t, ctx))]
    done = {s: total[s] - sum(1 for t in todo if t[0] == s) for s in stages}
    secs = {s: [] for s in stages}
    t0 = time.time()
    _progress(stages, total, done, secs, a.workers, t0)
    with mp.get_context("spawn").Pool(a.workers, _init, (ctx, a.threads)) as pool:
        for task, sec, err in pool.imap_unordered(_work, todo, chunksize=1):
            if err:
                print(f"ОШИБКА {task}\n{err}", flush=True)
                continue
            done[task[0]] += 1
            secs[task[0]].append(sec)
            print(f"{datetime.now():%H:%M:%S} готово {task} {sec:.0f} с", flush=True)
            _progress(stages, total, done, secs, a.workers, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
