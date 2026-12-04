"""Запуск ступеней со скользящим окном: `python3 -m models_v2.gl3v.xgbtik.st3_run --stupen T4a_2,T4a_3,T6_4a_2 --workers 2 --threads 1`.

Ступени идут по очереди; внутри — сначала якоря 2017–2021, затем 2022–2025. Готовые ячейки (ключ совпал) пропускаются. Ступень Т6_4х_W
не стартует, пока не готовы все 17 ячеек источника каждой пары (h, Y) её задач. Прогресс — PROGRESS_st3.txt.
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

from . import grid, run, store, st3_stages as S
from .consts import ANCHORS, DIR, HORIZONS, MATRIX, SETKA

PROGRESS_FILE = [DIR / "PROGRESS_st3.txt"]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    S.register()
    _W.update(ctx=ctx, threads=threads, panel=pd.read_parquet(MATRIX), grid=grid.read_setka(SETKA))


def _work(task: tuple) -> tuple:
    from .st3_cell import run_stage_cell
    st, tk, h, y = task
    try:
        ctx = _W["ctx"]
        key = S.key(ctx, st, tk, h, y)  # до расчёта: сводка источника на момент чтения кривых
        rows, meta = run_stage_cell(_W["panel"], st, tk, h, y, ctx["cols"], _W["grid"], _W["threads"])
        store.save(rows, meta, key)
        return task, meta["seconds"], None
    except Exception:
        return task, 0.0, traceback.format_exc()


def source_missing(stage: str, todo: list) -> list:
    """Пары (h, Y) задач Т6-ступени, у которых источник не готов."""
    if S.ST3[stage][2] is None:
        return []
    return sorted({(h, y) for _, _, h, y in todo if S.source_digest(stage, h, y) is None})


def _progress(stages: list, total: dict, done: dict, secs: dict, workers: int, t0: float) -> None:
    lines = [f"обновлено {datetime.now():%d.%m.%Y %H:%M:%S}; процессов {workers}; в этом запуске прошло {(time.time() - t0) / 3600:.2f} ч"]
    for st in stages:
        rem, mean = total[st] - done[st], (sum(secs[st]) / len(secs[st]) if secs[st] else float("nan"))
        lines.append(f"{st}: готово {done[st]} из {total[st]}; среднее {mean:.0f} с/ячейка; осталось ≈ {rem * mean / workers / 3600:.2f} ч")
    PROGRESS_FILE[0].write_text("\n".join(lines) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tiker")
    ap.add_argument("--h")
    ap.add_argument("--yakor")
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st3.txt")  # отдельный файл прогресса для очереди (два запуска одновременно)
    a = ap.parse_args(argv)
    PROGRESS_FILE[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    from models_v2.gl3v.common import data
    stages = a.stupen.split(",")
    tickers = a.tiker.split(",") if a.tiker else list(data.TICKERS)
    hs = [int(x) for x in a.h.split(",")] if a.h else list(HORIZONS)
    years = [int(x) for x in a.yakor.split(",")] if a.yakor else list(ANCHORS)
    ctx = S.make_ctx(data.feature_cols())
    total, done, secs, t0 = {}, {}, {s: [] for s in stages}, time.time()
    for st in stages:
        all_t = run.tasks([st], tickers, hs, years)
        todo = [t for t in all_t if not store.is_done(*t, S.key(ctx, *t))] if not source_missing(st, all_t) else all_t
        total[st], done[st] = len(all_t), len(all_t) - len(todo)
    _progress(stages, total, done, secs, a.workers, t0)
    for st in stages:
        all_t = run.tasks([st], tickers, hs, years)
        miss = source_missing(st, all_t)
        if miss:
            print(f"ПРОПУСК {st}: источник {S.ST3[st][2]} не готов для пар (h, Y): {miss}", flush=True)
            continue
        todo = [t for t in all_t if not store.is_done(*t, S.key(ctx, *t))]
        done[st] = total[st] - len(todo)
        with mp.get_context("spawn").Pool(a.workers, _init, (ctx, a.threads)) as pool:
            for task, sec, err in pool.imap_unordered(_work, todo, chunksize=1):
                if err:
                    print(f"ОШИБКА {task}\n{err}", flush=True)
                    continue
                done[st] += 1
                secs[st].append(sec)
                print(f"{datetime.now():%H:%M:%S} готово {task} {sec:.0f} с", flush=True)
                _progress(stages, total, done, secs, a.workers, t0)
        print(f"КОНЕЦ {st}: {done[st]} из {total[st]}", flush=True)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
