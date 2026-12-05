"""Запуск сверки IRAO новой версии: ячейки T18gp12_5d → T12_18gp12_d (список PARY.csv; ступени `st21_stages`).

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st21_run --workers 3 --pidfile data/regen/gl3v/XGBTIK/logs/st21.pid > data/regen/gl3v/XGBTIK/logs/st21.log 2>&1 &
  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st21_run --proverka          (пересчёт нескольких ячеек кодом st21 и побитная сверка с хранимыми)
  python3 -m models_v2.gl3v.xgbtik.st21_run --proverka-gotovo                      (сколько ячеек и остатков готово у каждой ступени)

Ячейка считается заново ТОЛЬКО там, где обучение изменилось: у бумаг из списка (IRAO) всегда; у остальных — при смене общей точки (точка, n_estimators) у T12_18gp12_d. Иначе файлы
(прогнозы, остатки) копируются из T18gp12_5 / T12_18gp12 побайтно; json — те же поля, кроме stage, key и пометок copied_from, excl. Копия допустима, только если ячейка базы имеет
текущий ключ st14 и её остатки готовы (иначе — пересчёт). Готовое (ключ st21 совпал) пропускается. Порядок: ступень настройки, затем итоговая; внутри — якоря 2017–2021, затем остальные.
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

from . import grid, st6_ostatki as O, st14_stages as S14, st21_stages as S, store
from .consts import ANCHORS, CELLS, HORIZONS, MATRIX
from .st2_stages import SETKA_T5
from .st6_pick import pick_multi
from .st7_cell import load_per_year
from .st13_excl import pairs_of, tickers
from .st13_run import _put

DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    S.register()
    _W.update(ctx=ctx, ctx14=S14.make_ctx(ctx["cols"]), threads=threads, panel=pd.read_parquet(MATRIX), grid=grid.read_setka(SETKA_T5))


def base_ready(base: str, t: str, h: int, y: int, ctx14: dict, root: Path = CELLS) -> bool:
    k = S14.key(ctx14, base, t, h, y, root)
    return k is not None and store.is_done(base, t, h, y, k, root) and O.is_done(base, t, h, y, root)


def decide(stage: str, t: str, h: int, y: int, ctx14: dict, g: list, root: Path = CELLS) -> str:
    """'calc' — ячейка меняется (или копировать нельзя); 'copy' — байты базы."""
    sp = S.ST21[stage]
    if t in tickers(pairs_of(sp["excl"])) or not base_ready(sp["base"], t, h, y, ctx14, root):
        return "calc"
    if sp["kind"] == "multi":
        pt, n, _ = pick_multi(load_per_year(sp["source"], h, y, g, root))
        m = json.loads(store.paths(sp["base"], t, h, y, root)[1].read_text())
        if (m["point"], m["n_estimators"]) != (pt, n):
            return "calc"
    return "copy"


def copy_cell(stage: str, t: str, h: int, y: int, key: str, root: Path) -> None:
    """Ячейка и остатки базы → ступень st21 (новые stage, key; пометки copied_from, excl). Ключ остатков зависит от json ячейки — она пишется первой."""
    base, excl = S.ST21[stage]["base"], S.ST21[stage]["excl"]
    _put(store.paths(base, t, h, y, root), store.paths(stage, t, h, y, root), lambda m: {**m, "stage": stage, "key": key, "copied_from": base, "excl": excl})
    _put(O.paths(base, t, h, y, root), O.paths(stage, t, h, y, root), lambda m: {**m, "stage": stage, "key": O.key(stage, t, h, y, root)})


def _work(task: tuple) -> tuple:
    from .st21_cell import run_stage_cell
    st, t, h, y = task
    try:
        ctx, t0 = _W["ctx"], time.time()
        key = S.key(ctx, st, t, h, y)  # до расчёта: сводка источника на момент чтения кривых
        if decide(st, t, h, y, _W["ctx14"], _W["grid"]) == "copy":
            copy_cell(st, t, h, y, key, CELLS)
            return task, "copy", time.time() - t0, None
        rows, meta, res = run_stage_cell(_W["panel"], st, t, h, y, ctx["cols"], _W["grid"], _W["threads"])
        store.save(rows, meta, key)
        O.save(res, st, t, h, y)
        return task, "calc", meta["seconds"], None
    except Exception:
        return task, "", 0.0, traceback.format_exc()


def order(stage: str, years) -> list:
    aff = set(tickers(pairs_of(S.ST21[stage]["excl"])))
    ts = sorted(data.TICKERS, key=lambda t: t not in aff)
    return [(stage, t, h, y) for y in years for h in HORIZONS for t in ts]


def is_done(st: str, t: str, h: int, y: int, key) -> bool:
    return key is not None and store.is_done(st, t, h, y, key) and O.is_done(st, t, h, y)


def run_batch(label: str, tasks: list, ctx: dict, workers: int, threads: int) -> dict:
    todo, blocked = [], 0
    for tk in tasks:
        key = S.key(ctx, *tk)
        if key is None:
            blocked += 1
        elif not is_done(*tk, key):
            todo.append(tk)
    print(f"{datetime.now():%H:%M:%S} {label}: всего {len(tasks)}, к счёту {len(todo)}, источник не готов {blocked}", flush=True)
    cnt = {"copy": 0, "calc": 0}
    if todo:
        with mp.get_context("spawn").Pool(workers, _init, (ctx, threads)) as pool:
            for task, mode, sec, err in pool.imap_unordered(_work, todo, chunksize=1):
                if err:
                    print(f"ОШИБКА {task}\n{err}", flush=True)
                    continue
                cnt[mode] += 1
    print(f"{datetime.now():%H:%M:%S} КОНЕЦ {label}: скопировано {cnt['copy']}, пересчитано {cnt['calc']}", flush=True)
    return cnt


def gotovo(ctx: dict) -> int:
    """Число недостающих ячеек (ячейка с текущим ключом и остатки) по обеим ступеням; печатает «готово N из M»."""
    miss = 0
    for st in S.ORDER:
        tasks = [(st, t, h, y) for y in ANCHORS for h in HORIZONS for t in data.TICKERS]
        ok = sum(is_done(*tk, S.key(ctx, *tk)) for tk in tasks)
        print(f"{st}: готово {ok} из {len(tasks)} (ячейки и остатки)", flush=True)
        miss += len(tasks) - ok
    return miss


def proverka(ctx: dict, picks: list) -> int:
    """Пересчёт ячеек (ступень, бумага, h, якорь) кодом st21 и сверка с хранимыми: прогнозы, остатки, точка, n, s², опора — без расхождений."""
    from .st21_cell import run_stage_cell
    _init(ctx, 1)
    bad = 0
    for st, t, h, y in picks:
        rows, meta, res = run_stage_cell(_W["panel"], st, t, h, y, ctx["cols"], _W["grid"], 1)
        old_r = pd.read_parquet(store.paths(st, t, h, y, CELLS)[0])
        old_m = json.loads(store.paths(st, t, h, y, CELLS)[1].read_text())
        old_e = pd.read_parquet(O.paths(st, t, h, y, CELLS)[0])
        ok = (rows.equals(old_r) and res.equals(old_e) and all(meta.get(k) == old_m.get(k) for k in ("point", "n_estimators", "qlike_val", "s2_tr", "s2_val", "har_final", "har_tune")))
        print(f"{st} {t} h{h} Y{y}: {'совпало побитно' if ok else 'РАСХОДИТСЯ'}; копия: {old_m.get('copied_from')}", flush=True)
        bad += not ok
    return bad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--proverka", action="store_true")
    ap.add_argument("--proverka-gotovo", action="store_true")
    a = ap.parse_args(argv)
    if a.pidfile:
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    ctx = S.make_ctx(data.feature_cols())
    if a.proverka_gotovo:
        raise SystemExit(gotovo(ctx))
    if a.proverka:
        tk = data.TICKERS
        raise SystemExit(proverka(ctx, [("T18gp12_5d", tk[0], 1, 2019), ("T18gp12_5d", "IRAO", 5, 2018), ("T12_18gp12_d", tk[3], 22, 2021), ("T12_18gp12_d", "IRAO", 1, 2020),
                                        ("T12_18gp12_d", tk[8], 5, 2025), ("T12_18gp12_d", tk[0], 22, 2017), ("T12_18gp12_d", tk[5], 22, 2018)]))
    for st in S.ORDER:
        for yrs in (DEV, REST):
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", order(st, yrs), ctx, a.workers, a.threads)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
