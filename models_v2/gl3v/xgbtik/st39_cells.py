"""Лист ИТ-Л3: ячейки якоря 2026 версии (общие деревья 17 бумаг на опоре `lxc62g`; обучение — строки с целью до 01.01.2026) в `period2/cells/`, остатки — `period2/ostatki/`, total_gain — `period2/gains/`.

Цепочка как в круге 11 (`st35_run._work`; код круга 10/11 вызывается, не копируется): `T28lxc62gvt_5` (gtune: кривые валидации по n; валидация — 2025 год) → `T12_28lxc62gvt` (gmulti: общий выбор точки и n по кривым якорей
2017…2026 — `pick_multi`) → доли `T28lxc62gv{25,50,75,100}` (`st35_derive.common_cells`: запрет поправки на выходных, остатки валидации). Версия по горизонтам — из `VYBOR_K11.csv` (читает `st39_period`, здесь не вписана).
Входы деревьев якоря 2026 — 12 собственных признаков по total_gain T6_5a якоря 2025 (`st14_stages.cols_for`): файлы gains якоря 2025 считает `gains_2025` штатным `st6_cell.gain_cell` на ПРЕЖНЕЙ матрице (обучение t⁺ раньше 01.01.2025, строки те же).
Кэш: ключ ячейки = sha расширенной матрицы + sha ряда опоры period2 + sha кода (st32 + st35 + эти файлы) + параметры; ячейки якорей 2017–2025 копируются из `cells/` как есть (ключи прежние) — чтобы штатные читатели
(`ocenka.read_stage`, `st6_ostatki`) и кривые источника работали с одним каталогом. Прежние файлы не меняются.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import grid as GR, st6_cell as C6, st6_ostatki as OST, st6_stages as S6, st35_stages as S, st35_opora as OP, store, windows
from .consts import CELLS, HORIZONS, MATRIX
from .st2_stages import SETKA_T5
from .st39_data import MATRIX_P2, P2, P2_CELLS
from .st39_opora import NAME

YEAR = 2026
OLD_YEARS = tuple(range(2017, YEAR))
CHAIN = ("T28lxc62gvt_5", "T12_28lxc62gvt")
FAMILY = tuple(f"T28lxc62gv{u}" for u in (25, 50, 75, 100))
STAGES = CHAIN + FAMILY
TARGETS = ("rv", "y", "tdate")  # у прежних ячеек якоря 2025 цели строк конца декабря пусты, на матрице period2 заданы: сверка — где прежняя цель задана
CODE = ("st39_cells.py", "st39_data.py", "st39_opora.py")


def code39() -> str:
    pkg, h = Path(__file__).resolve().parent, hashlib.sha256()
    for n in CODE:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def make_ctx(all_cols: list) -> dict:
    """Контекст ключей для period2: матрица и ряд опоры — из `period2/`, код — st32 + st35 + st39."""
    from .st34_ryad import R31
    base = S.make_ctx(all_cols, [])
    opora = {f"{NAME}_h{h}": store.sha_file(R31.path(NAME, h, P2)) for h in HORIZONS}
    return {**base, "matrix": store.sha_file(MATRIX_P2), "code": hashlib.sha256((S.code_sha() + code39()).encode()).hexdigest(), "opora": opora}


def copy_old(stages=STAGES, years=OLD_YEARS, hs=HORIZONS, dst_root: Path = P2_CELLS) -> int:
    """Копирует готовые ячейки (parquet + json) и остатки якорей 2017–2025 ступеней в `period2/` (или в `dst_root`); уже скопированное совпадает по sha — не перезаписывается. Возвращает число файлов."""
    n = 0
    for st in stages:
        for t in data.TICKERS:
            for h in hs:
                for y in years:
                    for src, dst in ((store.paths(st, t, h, y, CELLS), store.paths(st, t, h, y, dst_root)), (OST.paths(st, t, h, y, CELLS), OST.paths(st, t, h, y, dst_root))):
                        for a, b in zip(src, dst):
                            if not a.exists():
                                raise FileNotFoundError(f"нет готового файла {a}")
                            if b.exists() and store.sha_file(a) == store.sha_file(b):
                                continue
                            b.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(a, b)
                            n += 1
    return n


def gain_task(task: tuple) -> tuple:
    """(бумага, h) → total_gain T6_5a якоря 2025 (штатный `gain_cell`, прежняя матрица и ячейки T6_5a) в `period2/gains/`; ключ — `st6_stages.gain_key`."""
    import json
    import traceback
    t, h = task
    try:
        cols = data.feature_cols()
        body = C6.gain_cell(pd.read_parquet(MATRIX), t, h, YEAR - 1, cols, GR.read_setka(SETKA_T5), 1, CELLS)
        key = S6.gain_key(S6.make_ctx(cols), t, h, YEAR - 1, CELLS)
        p = S6.gain_path(t, h, YEAR - 1, P2_CELLS)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**body, "key": key}, ensure_ascii=False))
        return task, None
    except Exception:
        return task, traceback.format_exc()


def check_train(cs: dict, h: int, year: int) -> None:
    """Страховка якоря: у каждой бумаги цель строк итоговой модели раньше 01.01.year, строк настройки — раньше 01.01.(year−1), валидация — год year−1 с целью раньше 01.01.year; иначе AssertionError."""
    jy, jv = np.datetime64(windows.jan1(year)), np.datetime64(windows.jan1(year - 1))
    for t, c in cs.items():
        tp, d = c.df[f"tp{h}"].to_numpy(), c.df["date"].to_numpy()
        assert (tp[c.fin] < jy).all(), f"{t} h{h}: цель строки итоговой модели не раньше 01.01.{year}"
        assert (tp[c.tr] < jv).all(), f"{t} h{h}: цель строки настройки не раньше 01.01.{year - 1}"
        assert ((d[c.va] >= jv) & (d[c.va] < jy) & (tp[c.va] < jy)).all(), f"{t} h{h}: валидация вне года {year - 1}"


def run_chain(full: pd.DataFrame, h: int, year: int, ctx: dict, root: Path, threads: int, tickers=None, log=print) -> None:
    """Цепочка якоря `year` для одного h: готовое (ключ совпал и остатки на месте) пропускается."""
    from .st29_group import setup_all
    from .st29_run import is_done
    from .st32_cell import run_group
    from . import st35_derive as D
    tickers = list(tickers or data.TICKERS)
    t5 = GR.read_setka(SETKA_T5)
    keys = lambda st: {t: S.key(ctx, st, t, h, year, root) for t in tickers}  # noqa: E731
    for st in CHAIN:
        k = keys(st)
        if None in k.values():
            raise ValueError(f"{st} h{h}: вход не готов (gains якоря {year - 1} или ячейки источника)")
        if all(_done(st, t, h, year, k[t], root) for t in tickers):
            continue
        cs = setup_all(full, st, h, year, ctx["cols"], tickers, root)
        check_train(cs, h, year)
        for t, (rows, meta, ost) in run_group(full, cs, st, h, year, t5, tickers, threads, root).items():
            store.save(rows, meta, k[t], root)
            OST.save(ost, st, t, h, year, root)
        log(f"h{h} {st}: готово")
    ks = {s: keys(s) for s in FAMILY}
    if all(_done(s, t, h, year, ks[s][t], root) for s in FAMILY for t in tickers):
        return
    for t, cells in D.common_cells(full, NAME, h, year, ctx["cols"], tickers, root, True, tickers).items():
        for s, (rows, meta, ost) in cells.items():
            store.save(rows, meta, ks[s][t], root)
            OST.save(ost, s, t, h, year, root)
    log(f"h{h} производные {FAMILY[0]}…{FAMILY[-1]}: готово")


def _done(st: str, t: str, h: int, y: int, key, root: Path) -> bool:
    return key is not None and store.is_done(st, t, h, y, key, root) and OST.is_done(st, t, h, y, root)


def chain_task(task: tuple) -> tuple:
    """Задание процесса: (h, потоки) → цепочка якоря 2026. Возвращает (задание, текст ошибки | None)."""
    import traceback
    h, threads = task
    try:
        S.register()
        from .st27_cell import base_comps
        panel = pd.read_parquet(MATRIX_P2)
        full = OP.prepare(panel, base_comps(panel), NAME, h, P2)
        run_chain(full, h, YEAR, make_ctx(data.feature_cols()), P2_CELLS, threads)
        return task, None
    except Exception:
        return task, traceback.format_exc()


def reproduce(year: int, h: int, tmp: Path, threads: int = 1, ref: Path = CELLS) -> dict:
    """Известный ответ пути period2: якорь `year` (≤ 2025) пересчитан на расширенной матрице и ряде опоры period2 в каталоге `tmp` (готовые якоря 2017…year−1 и gains года year−1 — копии прежних)
    и сверен с прежними ячейками побитно по всем столбцам (прогноз `yhat`, s², ключи строк; цели `rv`, `y`, `tdate` — там, где прежняя цель задана: у строк конца декабря 2025 она была пуста). Возвращает {ступень: (ячеек, совпало побитно)}."""
    import shutil as sh
    from .st27_cell import base_comps
    S.register()
    root = tmp / "cells"
    copy_old(CHAIN, tuple(range(2017, year)), (h,), root)
    for t in data.TICKERS:
        src, dst = S6.gain_path(t, h, year - 1, ref), S6.gain_path(t, h, year - 1, root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sh.copy2(src, dst)
    panel = pd.read_parquet(MATRIX_P2)
    run_chain(OP.prepare(panel, base_comps(panel), NAME, h, P2), h, year, make_ctx(data.feature_cols()), root, threads, log=lambda *_: None)
    out = {}
    for st in STAGES:
        same = 0
        for t in data.TICKERS:
            a, b = (pd.read_parquet(store.paths(st, t, h, year, r)[0]) for r in (ref, root))
            same += int(len(a) == len(b) and a.columns.equals(b.columns) and all(a[c].equals(b[c]) if c not in TARGETS else a[c].dropna().equals(b[c][a[c].notna()]) for c in a.columns))
        out[st] = (len(data.TICKERS), same)
    return out


def ready(ctx: dict, root: Path = P2_CELLS) -> tuple:
    """(готово, нужно) ячеек якоря 2026 по 6 ступеням × 17 бумаг × 3 h."""
    S.register()
    need = [(s, t, h) for s in STAGES for t in data.TICKERS for h in HORIZONS]
    return sum(_done(s, t, h, YEAR, S.key(ctx, s, t, h, YEAR, root), root) for s, t, h in need), len(need)
