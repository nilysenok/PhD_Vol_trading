"""Запуск К8-Л3 (ступени `st27_stages`): цепочки k12, kv, ku (опора П1) и kp12, kpv, kpu (опора П2); процессы × 1 поток; сначала якоря 2017–2021 ВСЕХ ступеней цепочки, затем 2022–2025.

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st27_run --cep k12 --workers 4 --pidfile data/regen/gl3v/XGBTIK/log_k8/k12.pid --progress PROGRESS_st27_k12.txt \
      > data/regen/gl3v/XGBTIK/log_k8/k12.log 2>&1 &
  python3 -m models_v2.gl3v.xgbtik.st27_run --proverka --cep k12,kv,ku      (только число готовых ячеек и остатков; ничего не считает)

Цепочки: k12 = T25k_0 → T25k12_5 → T12_25k12 (h 1, 5, 22); kv = T25kv100_5 → T12_25kv100 (h 5, 22; одно задание — одна пара (h, якорь) на все 17 бумаг); ku = T25ku25 (h 5, 22; после k12).
`--stupen A,B` — только эти ступени. Готовое (ключ совпал, остатки на месте) пропускается; ячейка, чей вход не готов, — с сообщением. Ячейки — `cells/<ступень>/`, остатки — `ostatki/<ступень>/`.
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

from . import grid, st6_ostatki as O, st27_stages as S, store
from .consts import ANCHORS, DIR, MATRIX
from .st2_stages import SETKA_T5

DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
PROGRESS = [DIR / "PROGRESS_st27.txt"]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    from .st27_cell import base_comps
    S.register()
    panel = pd.read_parquet(MATRIX)
    _W.update(ctx=ctx, threads=threads, panel=panel, comps=base_comps(panel), grid=grid.read_setka(SETKA_T5), full={}, cs=None)


def full_of(stage: str, h: int) -> pd.DataFrame:
    """Панель с компонентами и рядом опоры варианта ступени (кэш процесса по (вариант, h))."""
    from .st27_cell import prepare
    k = (S.variant_of(stage), h)
    if k not in _W["full"]:
        _W["full"][k] = prepare(_W["panel"], _W["comps"], *k)
    return _W["full"][k]


def outs_of(task: tuple) -> list:
    """Бумаги, ячейки которых считает задание (общие деревья — все 17, иначе одна)."""
    return list(data.TICKERS) if task[1] is None else [task[1]]


def _work(task: tuple) -> tuple:
    from .st27_cell import own_cell, run_group, setup_all, u_cell
    st, _, h, y = task
    try:
        ctx, kind = _W["ctx"], S.ST27[st]["kind"]
        keys = {t: S.key(ctx, st, t, h, y) for t in outs_of(task)}  # до расчёта: сводка источника на момент чтения кривых
        outs = [t for t in outs_of(task) if not is_done(st, t, h, y, keys[t])]
        full = full_of(st, h)
        if kind in ("gtune", "gmulti"):
            if _W["cs"] is None or _W["cs"][0] != (st, h, y):
                _W["cs"] = ((st, h, y), setup_all(full, st, h, y, ctx["cols"], data.TICKERS))
            res = run_group(_W["cs"][1], st, h, y, _W["grid"], outs, _W["threads"])
        elif kind == "u":
            res = {t: u_cell(full, st, t, h, y, ctx["cols"]) for t in outs}
        else:
            res = {t: own_cell(full, st, t, h, y, ctx["cols"], _W["grid"], _W["threads"]) for t in outs}
        for t, (rows, meta, ostatki) in res.items():
            store.save(rows, meta, keys[t])
            O.save(ostatki, st, t, h, y)
        return task, max(m["seconds"] for _, m, _ in res.values()), None
    except Exception:  # задание не роняет остальные; текст ошибки — в лог, ячейка остаётся не готовой
        return task, 0.0, traceback.format_exc()


def is_done(st: str, t: str, h: int, y: int, key) -> bool:
    return key is not None and store.is_done(st, t, h, y, key) and O.is_done(st, t, h, y)


def order(stage: str, years) -> list:
    """Задания ступени: (ступень, бумага или None у общих деревьев, h, якорь)."""
    ts = [None] if S.ST27[stage]["kind"] in ("gtune", "gmulti") else list(data.TICKERS)
    return [(stage, t, h, y) for y in years for h in S.ST27[stage]["hs"] for t in ts]


def proverka(stages: list, ctx: dict) -> None:
    """Печатает «готово N из M» по ступеням (якоря 2017–2025); ничего не считает."""
    for st in stages:
        cells = [(st, t, h, y) for y in ANCHORS for h in S.ST27[st]["hs"] for t in data.TICKERS]
        print(f"{st}: готово {sum(is_done(*c, S.key(ctx, *c)) for c in cells)} из {len(cells)}", flush=True)


def run_batch(label: str, tasks: list, ctx: dict, workers: int, threads: int, t0: float) -> None:
    todo, blocked = [], 0
    for tk in tasks:
        keys = [S.key(ctx, tk[0], t, *tk[2:]) for t in outs_of(tk)]
        if None in keys:
            blocked += 1
        elif not all(is_done(tk[0], t, tk[2], tk[3], k) for t, k in zip(outs_of(tk), keys)):
            todo.append(tk)
    print(f"{datetime.now():%H:%M:%S} {label}: заданий {len(tasks)}, к счёту {len(todo)}, вход не готов {blocked}", flush=True)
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


def stages_of(a) -> list:
    if a.stupen:
        return a.stupen.split(",")
    return [s for c in a.cep.split(",") for s in S.CHAINS[c]] if a.cep else list(S.ORDER)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cep")
    ap.add_argument("--stupen")
    ap.add_argument("--proverka", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st27.txt")
    a = ap.parse_args(argv)
    PROGRESS[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).parent.mkdir(parents=True, exist_ok=True)
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    ctx, t0, names = S.make_ctx(data.feature_cols()), time.time(), stages_of(a)
    if a.proverka:
        return proverka(names, ctx)
    for yrs in (DEV, REST):
        for st in names:
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", order(st, yrs), ctx, a.workers, a.threads, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
