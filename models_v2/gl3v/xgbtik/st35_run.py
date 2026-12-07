"""Запуск К11-Л2 (ступени `st35_stages`): опоры по имени (--opora a,b,…); процессы × 1 поток; сначала якоря 2017–2021 ВСЕХ ступеней, затем 2022–2025. Готовое (ключ совпал, остатки на месте) пропускается.

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st35_run --opora lpc62g --gody dev --workers 8 --progress PROGRESS_st35_x.txt > data/regen/gl3v/XGBTIK/log_k11/x.log 2>&1 &
  python3 -m models_v2.gl3v.xgbtik.st35_run --opora lpc62g,st --proverka    (готово N из M по ступеням; ничего не считает; код возврата 1, если что-то не готово)
  python3 -m models_v2.gl3v.xgbtik.st35_run --gotovye                       (опоры, чьи ряды на диске и сверены с .sha256: «имя имя …»)

Порядок ступеней опоры (`st35_stages.stages_of_opora`): T28o_0; общие деревья (vt); деревья своей бумаги (bt); производные общие (dv: T28ov25…100) и своей бумаги (db: T28ob25…100).
Производные — одно задание на (опора, h, якорь) у общих деревьев и на бумагу у своих: деревья переобучаются один раз, доли — пересчёт; ячейка с неготовым источником — «вход не готов».
Ячейки — `cells/<ступень>/`, остатки — `ostatki/<ступень>/`.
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

from . import grid, st6_ostatki as OST, st35_opora as OP, st35_stages as S, store
from .consts import ANCHORS, DIR, MATRIX
from .st2_stages import SETKA_T5
from .st29_run import DEV, REST, is_done, order, outs_of

PROGRESS = [DIR / "PROGRESS_st35.txt"]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    from .st27_cell import base_comps
    S.register()
    panel = pd.read_parquet(MATRIX)
    _W.update(ctx=ctx, threads=threads, panel=panel, comps=base_comps(panel), grid=grid.read_setka(SETKA_T5), full={}, cs=None)


def full_of(stage: str, h: int) -> pd.DataFrame:
    """Панель с компонентами, рядом опоры и `bm` (кэш процесса по (опора, h))."""
    k = (S.opora_of(stage), h)
    if k not in _W["full"]:
        _W["full"][k] = OP.prepare(_W["panel"], _W["comps"], k[0], h)
    return _W["full"][k]


def stages_of_task(st: str) -> list:
    """Ступени, которые считает задание с представителем st: у производной — вся семья долей, иначе одна."""
    return S.family(st) if S.is_derived(st) else [st]


def order_d(st: str, years) -> list:
    """Задания производной семьи: общие деревья — одно на (h, якорь), свои — на бумагу."""
    ts = [None] if S.ST35[st]["fam"] == "v" else list(data.TICKERS)
    return [(st, t, h, y) for y in years for h in S.ST35[st]["hs"] for t in ts]


def tasks_of(st: str, years) -> list:
    return order_d(st, years) if S.is_derived(st) else order(st, years)


def task_keys(tk: tuple, ctx: dict) -> dict:
    return {(s, t): S.key(ctx, s, t, tk[2], tk[3]) for s in stages_of_task(tk[0]) for t in outs_of(tk)}


def task_todo(tk: tuple, keys: dict) -> list:
    """Бумаги задания, у которых не все ступени семьи готовы."""
    return [t for t in outs_of(tk) if not all(is_done(s, t, tk[2], tk[3], keys[(s, t)]) for s in stages_of_task(tk[0]))]


def _work(task: tuple) -> tuple:
    from .st29_group import setup_all
    from .st32_cell import own_cell, run_group
    from . import st35_derive as D
    st, _, h, y = task
    try:
        ctx, sp = _W["ctx"], S.ST35[st]
        keys = task_keys(task, ctx)  # до расчёта: сводка источника на момент чтения кривых
        outs = task_todo(task, keys)
        full, res = full_of(st, h), {}
        if sp["kind"] == "d":
            by = D.common_cells(full, sp["o"], h, y, ctx["cols"], outs) if sp["fam"] == "v" else {t: D.own_cells(full, sp["o"], t, h, y, ctx["cols"]) for t in outs}
            for t, cells in by.items():
                for s, (rows, meta, ost) in cells.items():
                    store.save(rows, meta, keys[(s, t)])
                    OST.save(ost, s, t, h, y)
            return task, max((m["seconds"] for c in by.values() for _, m, _ in c.values()), default=0.0), None
        if sp["kind"] in ("gtune", "gmulti"):
            if _W["cs"] is None or _W["cs"][0] != (st, h, y):
                _W["cs"] = ((st, h, y), setup_all(full, st, h, y, ctx["cols"], data.TICKERS))
            res = run_group(full, _W["cs"][1], st, h, y, _W["grid"], outs, _W["threads"])
        else:
            res = {t: own_cell(full, st, t, h, y, ctx["cols"], _W["grid"], _W["threads"]) for t in outs}
        for t, (rows, meta, ostatki) in res.items():
            store.save(rows, meta, keys[(st, t)])
            OST.save(ostatki, st, t, h, y)
        return task, max((m["seconds"] for _, m, _ in res.values()), default=0.0), None
    except Exception:  # задание не роняет остальные; текст ошибки — в лог, ячейка остаётся не готовой
        return task, 0.0, traceback.format_exc()


def proverka(stages: list, ctx: dict) -> bool:
    """Печатает «готово N из M» по ступеням (якоря 2017–2025); ничего не считает; True, если готово всё."""
    allok = True
    for st in stages:
        cells = [(st, t, h, y) for y in ANCHORS for h in S.ST35[st]["hs"] for t in data.TICKERS]
        ok = [c for c in cells if S.key(ctx, c[0], c[1], c[2], c[3]) is not None and is_done(*c, S.key(ctx, c[0], c[1], c[2], c[3]))]
        allok &= len(ok) == len(cells)
        print(f"{st}: готово {len(ok)} из {len(cells)}", flush=True)
    return allok


def run_batch(label: str, tasks: list, ctx: dict, workers: int, threads: int, t0: float) -> None:
    todo, blocked = [], 0
    for tk in tasks:
        keys = task_keys(tk, ctx)
        if None in keys.values():
            blocked += 1
        elif task_todo(tk, keys):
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


def reps(stages: list) -> list:
    """Ступени-представители заданий: у семьи долей — первая; остальные ступени — как есть."""
    seen, out = set(), []
    for s in stages:
        k = S.family_key(s)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opora")
    ap.add_argument("--gotovye", action="store_true")
    ap.add_argument("--stupen")
    ap.add_argument("--tolko-nol", action="store_true")
    ap.add_argument("--gody", choices=["dev", "rest", "vse"], default="vse", help="якоря 2017–2021 / 2022–2025 / оба (сначала первые)")
    ap.add_argument("--proverka", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st35.txt")
    a = ap.parse_args(argv)
    if a.gotovye:
        print(" ".join(o for o in OP.NAMES if all(OP.ready(o, h) for h in (1, 5, 22))))
        return
    names = (a.opora or "").split(",")
    if not a.opora or any(n not in OP.NAMES for n in names):
        raise SystemExit(f"--opora: имена из {OP.NAMES}")
    PROGRESS[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).parent.mkdir(parents=True, exist_ok=True)
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    stages = a.stupen.split(",") if a.stupen else [s for o in names for s in S.stages_of_opora(o, not a.tolko_nol and o in OP.TREES)]
    ctx, t0 = S.make_ctx(data.feature_cols(), sorted({S.opora_of(s) for s in stages})), time.time()
    if a.proverka:
        raise SystemExit(0 if proverka(stages, ctx) else 1)
    for yrs in {"dev": (DEV,), "rest": (REST,), "vse": (DEV, REST)}[a.gody]:
        for st in reps(stages):
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", tasks_of(st, yrs), ctx, a.workers, a.threads, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
