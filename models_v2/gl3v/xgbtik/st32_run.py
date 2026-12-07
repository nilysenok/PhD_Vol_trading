"""Запуск К10-Л2 (ступени `st32_stages`): опоры по имени (--opora a,b,…), цепочки; процессы × 1 поток; сначала якоря 2017–2021 ВСЕХ ступеней, затем 2022–2025.

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st32_run --opora lp62g --cep lp62g12 --workers 4 --pidfile data/regen/gl3v/XGBTIK/log_k10/x.pid --progress PROGRESS_st32_x.txt \
      > data/regen/gl3v/XGBTIK/log_k10/x.log 2>&1 &
  python3 -m models_v2.gl3v.xgbtik.st32_run --opora lp62g,st --proverka     (число готовых ячеек по ступеням; ничего не считает; --tolko-nol — только T27o_0)
  python3 -m models_v2.gl3v.xgbtik.st32_run --vybrana                       (имя опоры из строки «для деревьев выбрана» файла krug_10/OPORY_K10_dev.csv)

Цепочки опоры o (`st32_stages.CHAINS`): o0 = T27o_0; o12 = T27o12_5 → T12_27o12; ov = T27ov100_5 → T12_27ov100; ou = T27ou25. Без `--cep` — все ступени опоры по порядку (`--tolko-nol` — только T27o_0).
Готовое (ключ совпал, остатки на месте) пропускается; ячейка, чей вход не готов, — с сообщением. Ячейки — `cells/<ступень>/`, остатки — `ostatki/<ступень>/`. Диспетчер заданий — `st29_run` (order, is_done).
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data

from . import grid, st6_ostatki as OST, st32_opora as OP, st32_stages as S, store
from .consts import ANCHORS, DIR, DOC, MATRIX
from .st2_stages import SETKA_T5
from .st29_run import DEV, REST, is_done, order, outs_of

PROGRESS = [DIR / "PROGRESS_st32.txt"]
OPORY_CSV = DOC / "krug_10" / "OPORY_K10_dev.csv"
_W: dict = {}


def vybrana(path=OPORY_CSV) -> str | None:
    """Имя опоры из строки «для деревьев выбрана» (разделитель «,» или «:»); файла или строки нет — None."""
    if not Path(path).exists():
        return None
    for r in csv.reader(open(path, newline="", encoding="utf-8")):
        m = re.match(r"\s*для деревьев выбрана\s*[:,]?\s*(.*)", ",".join(r))
        if m:
            name = m.group(1).split(",")[0].strip().strip('"«»: ')
            return name if name in OP.OPORY12 else None
    return None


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


def _work(task: tuple) -> tuple:
    from .st29_cell import u_cell
    from .st29_group import setup_all
    from .st32_cell import own_cell, run_group
    st, _, h, y = task
    try:
        ctx, kind = _W["ctx"], S.ST32[st]["kind"]
        keys = {t: S.key(ctx, st, t, h, y) for t in outs_of(task)}  # до расчёта: сводка источника на момент чтения кривых
        outs = [t for t in outs_of(task) if not is_done(st, t, h, y, keys[t])]
        full = full_of(st, h)
        if kind in ("gtune", "gmulti"):
            if _W["cs"] is None or _W["cs"][0] != (st, h, y):
                _W["cs"] = ((st, h, y), setup_all(full, st, h, y, ctx["cols"], data.TICKERS))
            res = run_group(full, _W["cs"][1], st, h, y, _W["grid"], outs, _W["threads"])
        elif kind == "u":
            res = {t: u_cell(full, st, t, h, y, ctx["cols"]) for t in outs}
        else:
            res = {t: own_cell(full, st, t, h, y, ctx["cols"], _W["grid"], _W["threads"]) for t in outs}
        for t, (rows, meta, ostatki) in res.items():
            store.save(rows, meta, keys[t])
            OST.save(ostatki, st, t, h, y)
        return task, max(m["seconds"] for _, m, _ in res.values()) if res else 0.0, None
    except Exception:  # задание не роняет остальные; текст ошибки — в лог, ячейка остаётся не готовой
        return task, 0.0, traceback.format_exc()


def proverka(stages: list, ctx: dict) -> None:
    """Печатает «готово N из M» по ступеням (якоря 2017–2025) и число ячеек без обучающих строк (`no_train`); ничего не считает."""
    for st in stages:
        cells = [(st, t, h, y) for y in ANCHORS for h in S.ST32[st]["hs"] for t in data.TICKERS]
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


def stages_of(a, names: list) -> list:
    if a.stupen:
        return a.stupen.split(",")
    if a.cep:
        return [s for c in a.cep.split(",") for s in S.CHAINS[c]]
    return [s for o in names for s in S.stages_of_opora(o, not a.tolko_nol)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opora")
    ap.add_argument("--vybrana", action="store_true")
    ap.add_argument("--cep")
    ap.add_argument("--stupen")
    ap.add_argument("--tolko-nol", action="store_true")
    ap.add_argument("--gody", choices=["dev", "rest", "vse"], default="vse", help="якоря 2017–2021 / 2022–2025 / оба (сначала первые)")
    ap.add_argument("--proverka", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--progress", default="PROGRESS_st32.txt")
    a = ap.parse_args(argv)
    if a.vybrana:
        v = vybrana()
        print(v or "")
        sys.exit(0 if v else 2)
    names = (a.opora or "").split(",")
    if not a.opora or any(n not in OP.OPORY for n in names):
        raise SystemExit(f"--opora: имена из {OP.OPORY}")
    PROGRESS[0] = DIR / a.progress
    if a.pidfile:
        Path(a.pidfile).parent.mkdir(parents=True, exist_ok=True)
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    stages, t0 = stages_of(a, names), time.time()
    bad = [s for s in stages if S.opora_of(s) not in names]
    if bad:
        raise SystemExit(f"ступени {bad} не относятся к опорам {names}")
    ctx = S.make_ctx(data.feature_cols(), sorted({S.opora_of(s) for s in stages}))
    if a.proverka:
        return proverka(stages, ctx)
    for yrs in {"dev": (DEV,), "rest": (REST,), "vse": (DEV, REST)}[a.gody]:
        for st in stages:
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", order(st, yrs), ctx, a.workers, a.threads, t0)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
