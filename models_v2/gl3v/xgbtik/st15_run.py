"""Запуск ячеек круга 7, лист Л1 (Т19у, Т19о): до 2 процессов × 1 поток; внутри ступени — сначала якоря 2017–2021, затем 2022–2025; готовое (ключ совпал) пропускается.

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st15_run --workers 2 --progress PROGRESS_st15.txt > data/regen/gl3v/XGBTIK/logs/st15.log 2>&1 &
  python3 -m models_v2.gl3v.xgbtik.st15_run --proverka        (только число готовых ячеек и остатков; ничего не считает)

Только h5 и h22. Ячейки и остатки пишутся в `cells/<ступень>/` и `ostatki/<ступень>/` (как у st14_run). `--stupen A,B` — только эти ступени.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
import traceback
from datetime import datetime

import pandas as pd

from models_v2.gl3v.common import data

from . import grid, st6_ostatki as O, st15_gen, st15_stages as S, store
from .consts import ANCHORS, DIR, MATRIX
from .st2_stages import SETKA_T5

DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    S.register()
    _W.update(ctx=ctx, panel=pd.read_parquet(MATRIX), gen={h: st15_gen.load(h) for h in S.HS})


def _work(task: tuple) -> tuple:
    from .st15_cell import o_cell, u_cell
    st, t, h, y = task
    try:
        ctx = _W["ctx"]
        key = S.key(ctx, st, t, h, y)
        if S.ST15[st]["kind"] == "u":
            rows, meta, res = u_cell(_W["panel"], st, t, h, y, ctx["cols"])
        else:
            rows, meta, res = o_cell(st, t, h, y, _W["gen"][h])
        store.save(rows, meta, key)
        O.save(res, st, t, h, y)
        return task, meta["seconds"], None
    except Exception:
        return task, 0.0, traceback.format_exc()


def is_done(st: str, t: str, h: int, y: int, key) -> bool:
    return key is not None and store.is_done(st, t, h, y, key) and O.is_done(st, t, h, y)


def order(stage: str, years) -> list:
    return [(stage, t, h, y) for y in years for h in S.HS for t in data.TICKERS]


def make_ctx() -> dict:
    gen = {h: st15_gen.digest(st15_gen.load(h)) for h in S.HS}
    return S.make_ctx(data.feature_cols(), gen)


def proverka(ctx: dict, names: list) -> None:
    for st in names:
        tasks = order(st, ANCHORS)
        ok = sum(is_done(*tk, S.key(ctx, *tk)) for tk in tasks)
        print(f"{st}: готово {ok} из {len(tasks)} (ячейки и остатки)")


def run_batch(label: str, tasks: list, ctx: dict, workers: int, progress, t0: float) -> None:
    todo = [tk for tk in tasks if not is_done(*tk, S.key(ctx, *tk))]
    print(f"{datetime.now():%H:%M:%S} {label}: всего {len(tasks)}, к счёту {len(todo)}", flush=True)
    if not todo:
        return
    secs = []
    with mp.get_context("spawn").Pool(workers, _init, (ctx, 1)) as pool:
        for i, (task, sec, err) in enumerate(pool.imap_unordered(_work, todo, chunksize=1), 1):
            if err:
                print(f"ОШИБКА {task}\n{err}", flush=True)
                continue
            secs.append(sec)
            progress.write_text(f"обновлено {datetime.now():%d.%m.%Y %H:%M:%S}; процессов {workers}; прошло {(time.time() - t0) / 3600:.2f} ч\n"
                                f"{label}: {i} из {len(todo)}; среднее {sum(secs) / len(secs):.1f} с/ячейка\n")
    print(f"{datetime.now():%H:%M:%S} КОНЕЦ {label}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--progress", default="PROGRESS_st15.txt")
    ap.add_argument("--proverka", action="store_true")
    a = ap.parse_args(argv)
    S.register()
    names = a.stupen.split(",") if a.stupen else list(S.ORDER)
    ctx, t0 = make_ctx(), time.time()
    if a.proverka:
        return proverka(ctx, names)
    for st in names:
        for yrs in (DEV, REST):
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", order(st, yrs), ctx, a.workers, DIR / a.progress, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
