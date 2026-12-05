"""Запуск сверки X-017: ячейки T17o_5d → T12_17o_d (список PARY.csv) и T17o_5d5 → T12_17o_d5 (PARY_5SKACHKOV.csv).

  OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st13_run --pidfile data/regen/gl3v/XGBTIK/logs/st13.pid > data/regen/gl3v/XGBTIK/logs/st13.log 2>&1 &
  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st13_run --proverka        (пересчёт нескольких «чужих» ячеек и сверка с копиями)

Ячейка считается заново ТОЛЬКО там, где обучение изменилось: у бумаг из списка (IRAO) всегда; у остальных — при смене общей точки (точка, n_estimators) у ступени общего выбора.
Иначе файлы (прогнозы, остатки) копируются из T17o_5 / T12_17o побайтно; json — те же поля, кроме stage, key и пометки copied_from. Копия допустима, только если ячейка базы
имеет текущий ключ st12 (иначе — пересчёт). Готовое (ключ st13 совпал) пропускается. Порядок: сначала ячейки со сменой, внутри ступени — якоря 2017–2021, затем остальные.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data

from . import grid, st6_ostatki as O, st12_stages as S12, st13_stages as S, store
from .consts import ANCHORS, CELLS, HORIZONS, MATRIX
from .st2_stages import SETKA_T5
from .st6_pick import pick_multi
from .st7_cell import load_per_year
from .st13_excl import pairs_of, tickers

DEV, REST = [y for y in ANCHORS if y <= 2021], [y for y in ANCHORS if y > 2021]
_W: dict = {}


def _init(ctx: dict, threads: int) -> None:
    S.register()
    from . import st13_cell  # noqa: F401  (подмена st12_cell._setup в этом процессе)
    _W.update(ctx=ctx, ctx12=S12.make_ctx(ctx["cols"]), threads=threads, panel=pd.read_parquet(MATRIX), grid=grid.read_setka(SETKA_T5))


def decide(stage: str, t: str, h: int, y: int, ctx12: dict, g: list, root: Path = CELLS) -> str:
    """'calc' — ячейка меняется (или копировать нельзя); 'copy' — байты базы."""
    sp = S.ST13[stage]
    if t in tickers(pairs_of(sp["excl"])):
        return "calc"
    k12 = S12.key(ctx12, sp["base"], t, h, y, root)
    if k12 is None or not (store.is_done(sp["base"], t, h, y, k12, root) and O.is_done(sp["base"], t, h, y, root)):
        return "calc"
    if sp["kind"] == "multi":
        pt, n, _ = pick_multi(load_per_year(sp["source"], h, y, g, root))
        m = json.loads(store.paths(sp["base"], t, h, y, root)[1].read_text())
        if (m["point"], m["n_estimators"]) != (pt, n):
            return "calc"
    return "copy"


def _put(src: tuple, dst: tuple, edit) -> None:
    """parquet — побайтно, json — с правкой `edit`; json пишется последним (признак готовности)."""
    dst[0].parent.mkdir(parents=True, exist_ok=True)
    dst[1].unlink(missing_ok=True)
    shutil.copyfile(src[0], dst[0])
    tmp = dst[1].with_suffix(".tmp")
    tmp.write_text(json.dumps(edit(json.loads(src[1].read_text())), ensure_ascii=False))
    tmp.replace(dst[1])


def copy_cell(stage: str, t: str, h: int, y: int, key: str, root: Path) -> None:
    """Ячейка и остатки базы → ступень st13 (новые stage, key; пометка copied_from). Ключ остатков зависит от json ячейки — она пишется первой."""
    base, excl = S.ST13[stage]["base"], S.ST13[stage]["excl"]
    _put(store.paths(base, t, h, y, root), store.paths(stage, t, h, y, root), lambda m: {**m, "stage": stage, "key": key, "copied_from": base, "excl": excl})
    _put(O.paths(base, t, h, y, root), O.paths(stage, t, h, y, root), lambda m: {**m, "stage": stage, "key": O.key(stage, t, h, y, root)})


def _work(task: tuple) -> tuple:
    from .st13_cell import run_stage_cell
    st, t, h, y = task
    try:
        ctx, t0 = _W["ctx"], time.time()
        key = S.key(ctx, st, t, h, y)
        if decide(st, t, h, y, _W["ctx12"], _W["grid"]) == "copy":
            copy_cell(st, t, h, y, key, CELLS)
            return task, "copy", time.time() - t0, None
        rows, meta, res = run_stage_cell(_W["panel"], st, t, h, y, ctx["cols"], _W["grid"], _W["threads"])
        store.save(rows, meta, key)
        O.save(res, st, t, h, y)
        return task, "calc", meta["seconds"], None
    except Exception:
        return task, "", 0.0, traceback.format_exc()


def order(stage: str, years) -> list:
    aff = set(tickers(pairs_of(S.ST13[stage]["excl"])))
    ts = sorted(data.TICKERS, key=lambda t: t not in aff)
    return [(stage, t, h, y) for y in years for h in HORIZONS for t in ts]


def run_batch(label: str, tasks: list, ctx: dict, workers: int, threads: int) -> dict:
    todo, blocked = [], 0
    for tk in tasks:
        key = S.key(ctx, *tk)
        if key is None:
            blocked += 1
        elif not (store.is_done(*tk, key) and O.is_done(*tk)):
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


def proverka(ctx: dict, picks: list) -> int:
    """Пересчёт ячеек (ступень, бумага, h, якорь) кодом st13 и сверка с хранимыми: прогнозы, остатки, точка, n, кривая валидации — без расхождений."""
    from .st13_cell import run_stage_cell
    _init(ctx, 1)
    bad = 0
    for st, t, h, y in picks:
        rows, meta, res = run_stage_cell(_W["panel"], st, t, h, y, ctx["cols"], _W["grid"], 1)
        old_r = pd.read_parquet(store.paths(st, t, h, y, CELLS)[0])
        old_m = json.loads(store.paths(st, t, h, y, CELLS)[1].read_text())
        old_e = pd.read_parquet(O.paths(st, t, h, y, CELLS)[0])
        ok = (rows.equals(old_r) and res.equals(old_e) and all(meta.get(k) == old_m.get(k) for k in ("point", "n_estimators", "qlike_val", "s2_tr", "s2_val", "har_final")))
        print(f"{st} {t} h{h} Y{y}: {'совпало побитно' if ok else 'РАСХОДИТСЯ'}; копия: {old_m.get('copied_from')}", flush=True)
        bad += not ok
    return bad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cep", choices=sorted(S.CHAINS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pidfile")
    ap.add_argument("--proverka", action="store_true")
    a = ap.parse_args(argv)
    if a.pidfile:
        Path(a.pidfile).write_text(f"{os.getpid()}\n")
    S.register()
    ctx = S.make_ctx(data.feature_cols())
    if a.proverka:
        tk = data.TICKERS
        raise SystemExit(proverka(ctx, [("T17o_5d", tk[0], 1, 2019), ("T17o_5d", tk[5], 22, 2023), ("T17o_5d5", tk[9], 5, 2017), ("T12_17o_d", tk[3], 5, 2021),
                                        ("T12_17o_d5", tk[12], 22, 2025)]))
    for st in (S.CHAINS[a.cep] if a.cep else S.ORDER):
        for yrs in (DEV, REST):
            run_batch(f"{st} {yrs[0]}-{yrs[-1]}", order(st, yrs), ctx, a.workers, a.threads)
    print("КОНЕЦ", flush=True)


if __name__ == "__main__":
    main()
