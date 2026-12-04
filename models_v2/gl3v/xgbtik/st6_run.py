"""Запуск листа 6 (карточка, запись 04.12.2026 18:03). Без аргументов — весь план: Т12_a → остатки Т2в → Т11_8 → Т11_12 (3 процесса × 1 поток):

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st6_run --pidfile data/regen/gl3v/XGBTIK/logs/st6.pid > data/regen/gl3v/XGBTIK/logs/st6.log 2>&1 &

Частично: `--stupen T12_a,T11_8` (только эти ступени) и/или `--ostatki T6_5a,T10_a,…` (только остатки). Внутри ступени сначала якоря 2017–2021, затем 2022–2025.
Задачи: gain (total_gain T6_5a якоря Y−1 — для отбора Т11), curve (кривая Т11 на отобранном наборе), final (ячейка ступени + остатки валидации), ost (пересчёт остатков
готовой ступени). Готовое (ключ совпал) пропускается; задача, чьи входы не готовы, пропускается с сообщением. Прогресс — PROGRESS_st6.txt.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data

from . import grid, st6_cell as C, st6_ostatki as O, st6_stages as S, store
from .consts import ANCHORS, DIR, HORIZONS, MATRIX
from .st2_stages import SETKA_T5

OST_DEFAULT = ("T6_5a", "T10_a", "T12_a", "T6a", "T3a", "T6_4a_3")
DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
PROGRESS = [DIR / "PROGRESS_st6.txt"]
_W: dict = {}


def _jwrite(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False))
    tmp.replace(path)


def task_key(task: tuple, ctx: dict):
    kind, stage, t, h, y = task
    if kind == "gain":
        return S.gain_key(ctx, t, h, y)
    if kind == "curve":
        return S.curve_key(ctx, stage, t, h, y)
    return S.key(ctx, stage, t, h, y) if kind == "final" else O.key(stage, t, h, y)


def task_done(task: tuple, key) -> bool:
    kind, stage, t, h, y = task
    if kind == "final":
        return store.is_done(stage, t, h, y, key)
    if kind == "ost":
        return O.is_done(stage, t, h, y)
    p = S.gain_path(t, h, y) if kind == "gain" else S.curve_path(stage, t, h, y)
    return (S.jread(p) or {}).get("key") == key


def _init(ctx: dict, threads: int) -> None:
    from .st6_stages import register
    register()
    _W.update(ctx=ctx, threads=threads, panel=pd.read_parquet(MATRIX), grid=grid.read_setka(SETKA_T5))


def _work(task: tuple) -> tuple:
    kind, stage, t, h, y = task
    try:
        ctx, th, panel, g = _W["ctx"], _W["threads"], _W["panel"], _W["grid"]
        key = task_key(task, ctx)  # до расчёта: сводки входов на момент чтения
        if kind == "gain":
            body = C.gain_cell(panel, t, h, y, ctx["cols"], g, th)
            _jwrite(S.gain_path(t, h, y), {**body, "key": key})
        elif kind == "curve":
            body = C.curve_cell(panel, t, h, y, S.cols_for(stage, h, y, ctx["cols"]), g, th)
            _jwrite(S.curve_path(stage, t, h, y), {"stage": stage + "_kriv", **body, "key": key})
        elif kind == "final":
            rows, meta, res = C.run_final(panel, stage, t, h, y, ctx["cols"], g, th)
            store.save(rows, meta, key)
            O.save(res, stage, t, h, y)
            body = meta
        else:
            O.save(O.recompute(panel, stage, t, h, y, ctx["cols"]), stage, t, h, y)
            body = {"seconds": 0}
        return task, body.get("seconds", 0), None
    except Exception:
        return task, 0.0, traceback.format_exc()


def order(kind: str, stages, years) -> list:
    return [(kind, s, t, h, y) for s in stages for y in years for h in HORIZONS for t in data.TICKERS]


def run_batch(label: str, tasks: list, ctx: dict, workers: int, threads: int, t0: float) -> None:
    todo, blocked = [], 0
    for tk in tasks:
        key = task_key(tk, ctx)
        if key is None:
            blocked += 1
        elif not task_done(tk, key):
            todo.append(tk)
    print(f"{datetime.now():%H:%M:%S} {label}: всего {len(tasks)}, к счёту {len(todo)}, входы не готовы {blocked}", flush=True)
    secs = []
    if not todo:
        return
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


def run_stage(stage: str, ctx: dict, workers: int, threads: int, t0: float) -> None:
    k = S.ST6[stage]
    for yrs in (DEV, REST):
        if k is not None:
            run_batch(f"{stage} gain {yrs[0]}-{yrs[-1]}", order("gain", [None], [y - 1 for y in yrs if y > S.FIRST]), ctx, workers, threads, t0)
            run_batch(f"{stage} curve {yrs[0]}-{yrs[-1]}", order("curve", [stage], [y for y in yrs if y > S.FIRST]), ctx, workers, threads, t0)
        run_batch(f"{stage} final {yrs[0]}-{yrs[-1]}", order("final", [stage], yrs), ctx, workers, threads, t0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    ap.add_argument("--ostatki")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st6.txt")
    a = ap.parse_args(argv)
    PROGRESS[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    ctx, t0 = S.make_ctx(data.feature_cols()), time.time()
    plan = [("stupen", "T12_a"), ("ostatki", ",".join(OST_DEFAULT)), ("stupen", "T11_8"), ("stupen", "T11_12")]
    if a.stupen or a.ostatki:
        plan = [("stupen", s) for s in (a.stupen or "").split(",") if s] + ([("ostatki", a.ostatki)] if a.ostatki else [])
    for kind, what in plan:
        if kind == "stupen":
            run_stage(what, ctx, a.workers, a.threads, t0)
        else:
            for yrs in (DEV, REST):
                run_batch(f"ostatki {yrs[0]}-{yrs[-1]}", order("ost", what.split(","), yrs), ctx, a.workers, a.threads, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
