"""Запуск ступеней листа 5: `python3 -m models_v2.gl3v.xgbtik.st5_run --nabor a|b|v --workers 3 --threads 1` или `--stupen T10_a,T5b,...`.

Набор a — T10_a; b — T5b, T6_5b, T10_b (122 признака); v — T5v, T6_5v, T10_v (234). Ступени идут по очереди; внутри — сначала якоря 2017–2021,
затем 2022–2025 (как у прежних запусков). Готовые ячейки (ключ совпал) пропускаются. Ступень с источником не стартует, пока не готовы 17 ячеек
источника каждой пары (h, Y) её задач. Прогресс — PROGRESS_st5.txt (`--progress`).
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

from . import grid, run, store, st2_stages as S2, st5_stages as S
from .consts import ANCHORS, DIR, HORIZONS, MATRIX
from .st2_stages import SETKA_T5

PROGRESS_FILE = [DIR / "PROGRESS_st5.txt"]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    S.register()
    _W.update(ctx=ctx, threads=threads, panel=pd.read_parquet(MATRIX), grid=grid.read_setka(SETKA_T5))


def _work(task: tuple) -> tuple:
    from . import st2_cell, st5_cell
    st, tk, h, y = task
    try:
        ctx = _W["ctx"]
        key = S.key(ctx, st, tk, h, y)  # до расчёта: сводка источника на момент чтения кривых
        fn = st5_cell.run_stage_cell if st in S.ST5 else st2_cell.run_stage_cell
        rows, meta = fn(_W["panel"], st, tk, h, y, ctx["cols"], _W["grid"], _W["threads"])
        store.save(rows, meta, key)
        return task, meta["seconds"], None
    except Exception:
        return task, 0.0, traceback.format_exc()


def source_missing(stage: str, todo: list) -> list:
    """Пары (h, Y) задач, у которых источник не готов (для ступени со своей настройкой — пусто)."""
    src = S.source_of(stage)
    if src is None:
        return []
    dig = S.source_digest if stage in S.ST5 else S2.source_digest
    return sorted({(h, y) for _, _, h, y in todo if dig(stage, h, y) is None})


def _progress(stages: list, total: dict, done: dict, secs: dict, workers: int, t0: float) -> None:
    lines = [f"обновлено {datetime.now():%d.%m.%Y %H:%M:%S}; процессов {workers}; в этом запуске прошло {(time.time() - t0) / 3600:.2f} ч"]
    for st in stages:
        rem, mean = total[st] - done[st], (sum(secs[st]) / len(secs[st]) if secs[st] else float("nan"))
        lines.append(f"{st}: готово {done[st]} из {total[st]}; среднее {mean:.0f} с/ячейка; осталось ≈ {rem * mean / workers / 3600:.2f} ч")
    PROGRESS_FILE[0].write_text("\n".join(lines) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    ap.add_argument("--nabor", choices=["a", "b", "v"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tiker")
    ap.add_argument("--h")
    ap.add_argument("--yakor")
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st5.txt")
    a = ap.parse_args(argv)
    if bool(a.stupen) == bool(a.nabor):
        ap.error("нужен ровно один из --stupen / --nabor")
    PROGRESS_FILE[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    from models_v2.gl3v.common import data
    stages = a.stupen.split(",") if a.stupen else S.stages_for(a.nabor)
    tickers = a.tiker.split(",") if a.tiker else list(data.TICKERS)
    hs = [int(x) for x in a.h.split(",")] if a.h else list(HORIZONS)
    years = [int(x) for x in a.yakor.split(",")] if a.yakor else list(ANCHORS)
    ctx = S2.make_ctx(data.feature_cols())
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
            print(f"ПРОПУСК {st}: источник {S.source_of(st)} не готов для пар (h, Y): {miss}", flush=True)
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
