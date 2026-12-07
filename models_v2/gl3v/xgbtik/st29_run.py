"""Запуск К9-Л2 (ступени `st29_stages`): опора по имени (--opora k | g | m), цепочки по связям q и c; процессы × 1 поток; сначала якоря 2017–2021 ВСЕХ ступеней, затем 2022–2025.

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st29_run --opora k --cep kq12 --workers 4 --pidfile data/regen/gl3v/XGBTIK/log_k9/kq12.pid --progress PROGRESS_st29_kq12.txt \
      > data/regen/gl3v/XGBTIK/log_k9/kq12.log 2>&1 &
  python3 -m models_v2.gl3v.xgbtik.st29_run --opora k --proverka      (число готовых ячеек по ступеням опоры; ничего не считает)

Цепочки опоры s (`st29_stages.CHAINS`): s0 = T26s_0; sq12 / sc12 = T26sz12_5 → T12_26sz12; sqv / scv = T26szv100_5 → T12_26szv100; squ / scu = T26szu25 (после sz12). Без `--cep` — все по порядку карточки.
`--stupen A,B` — только эти ступени. Готовое (ключ совпал, остатки на месте) пропускается; ячейка, чей вход не готов, — с сообщением. Ячейки — `cells/<ступень>/`, остатки — `ostatki/<ступень>/`.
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

from . import grid, st6_ostatki as O, st29_opora as OP, st29_stages as S, store
from .consts import ANCHORS, DIR, MATRIX
from .st2_stages import SETKA_T5

DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
PROGRESS = [DIR / "PROGRESS_st29.txt"]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    from .st27_cell import base_comps
    S.register()
    panel = pd.read_parquet(MATRIX)
    _W.update(ctx=ctx, threads=threads, panel=panel, comps=base_comps(panel), grid=grid.read_setka(SETKA_T5), full={}, cs=None)


def full_of(stage: str, h: int) -> pd.DataFrame:
    """Панель с компонентами, рядом опоры и начальным приближением `bm` (кэш процесса по (опора, связь, h))."""
    k = (S.opora_of(stage), S.link_of(stage), h)
    if k not in _W["full"]:
        _W["full"][k] = OP.prepare(_W["panel"], _W["comps"], k[0], k[1], h)
    return _W["full"][k]


def outs_of(task: tuple) -> list:
    """Бумаги, ячейки которых считает задание (общие деревья — все 17, иначе одна)."""
    return list(data.TICKERS) if task[1] is None else [task[1]]


def _work(task: tuple) -> tuple:
    from .st29_cell import own_cell, u_cell
    from .st29_group import run_group, setup_all
    st, _, h, y = task
    try:
        ctx, kind = _W["ctx"], S.ST29[st]["kind"]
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
        return task, max(m["seconds"] for _, m, _ in res.values()) if res else 0.0, None
    except Exception:  # задание не роняет остальные; текст ошибки — в лог, ячейка остаётся не готовой
        return task, 0.0, traceback.format_exc()


def is_done(st: str, t: str, h: int, y: int, key) -> bool:
    return key is not None and store.is_done(st, t, h, y, key) and O.is_done(st, t, h, y)


def order(stage: str, years) -> list:
    """Задания ступени: (ступень, бумага или None у общих деревьев, h, якорь)."""
    ts = [None] if S.ST29[stage]["kind"] in ("gtune", "gmulti") else list(data.TICKERS)
    return [(stage, t, h, y) for y in years for h in S.ST29[stage]["hs"] for t in ts]


def proverka(stages: list, ctx: dict) -> None:
    """Печатает «готово N из M» по ступеням (якоря 2017–2025) и число ячеек без обучающих строк (`no_train`); ничего не считает."""
    for st in stages:
        cells = [(st, t, h, y) for y in ANCHORS for h in S.ST29[st]["hs"] for t in data.TICKERS]
        ok = [c for c in cells if is_done(*c, S.key(ctx, *c))]
        nt = sum(bool(json.loads(store.paths(*c)[1].read_text()).get("no_train")) for c in ok)
        print(f"{st}: готово {len(ok)} из {len(cells)}; без обучающих строк (опора без деревьев) {nt}", flush=True)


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
    return [s for c in a.cep.split(",") for s in S.CHAINS[c]] if a.cep else S.stages_of_opora(a.opora)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opora", required=True, choices=list(OP.OPORY))
    ap.add_argument("--cep")
    ap.add_argument("--stupen")
    ap.add_argument("--gody", choices=["dev", "rest", "vse"], default="vse", help="якоря 2017–2021 / 2022–2025 / оба (сначала первые)")
    ap.add_argument("--proverka", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st29.txt")
    a = ap.parse_args(argv)
    PROGRESS[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).parent.mkdir(parents=True, exist_ok=True)
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    ctx, t0, names = S.make_ctx(data.feature_cols(), (a.opora,)), time.time(), stages_of(a)
    bad = [s for s in names if S.opora_of(s) != a.opora]
    if bad:
        raise SystemExit(f"ступени {bad} не относятся к опоре {a.opora}")
    if a.proverka:
        return proverka(names, ctx)
    for yrs in {"dev": (DEV,), "rest": (REST,), "vse": (DEV, REST)}[a.gody]:
        for st in names:
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", order(st, yrs), ctx, a.workers, a.threads, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
