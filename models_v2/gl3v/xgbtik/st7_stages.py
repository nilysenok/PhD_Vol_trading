"""Ступени листа Т-ступени-7 (карточка, запись 04.12.2026 18:42 «до счёта Т13»): опора — линейная HAR своей бумаги (base_margin).

T13_0 — одна опора без деревьев (ŷ = опора). T13_a — 23 собственных, сетка K = 8, настройка на ячейке. T6_13_a — общий выбор по кривым T13_a (год Y−1).
T13_5a — сетка Т5 (34 точки), настройка на ячейке. T12_13_a — общий выбор по кривым T13_5a якорей 2017…Y (как Т12_a). base_score = 0.
Ключ ячейки = sha матрицы, sha файла сетки, sha кода (прежние четыре файла + st7_stages/st7_cell/st7_har/st2_cell/st6_pick), параметры ступени
(входы, опора, источник, сводка ключей ячеек источника: T6_13_a — якорь Y, T12_13_a — якоря 2017…Y). Файлы прежних ступеней не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st7_har import HAR

# ступень -> (вид, сетка, источник кривых валидации)
ST7 = {"T13_0": ("zero", "K8", None), "T13_a": ("tune", "K8", None), "T6_13_a": ("common", "K8", "T13_a"),
       "T13_5a": ("tune", "K34", None), "T12_13_a": ("multi", "K34", "T13_5a")}
ORDER = tuple(ST7)
FIRST = 2017
CODE_FILES = ("st7_stages.py", "st7_cell.py", "st7_har.py", "st2_cell.py", "st6_pick.py")


def register() -> None:
    """Имена ступеней листов 2–7 и пять форм — в общие словари ТЕКУЩЕГО процесса (файлы прежних модулей не меняются)."""
    from . import st6_stages
    st6_stages.register()
    for s in ST7:
        consts.STAGES[s] = ("OWN", False, None)


def cols_of(all_cols: list) -> list:
    return consts.stage_cols("T3a", all_cols)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_years(stage: str, year: int) -> list:
    return [year] if ST7[stage][0] == "common" else list(range(FIRST, year + 1))


def source_digest(stage: str, h: int, year: int, root: Path = CELLS):
    """Сводка ключей ячеек источника (все бумаги, нужные якоря); None, если хоть одна не готова."""
    src, parts = ST7[stage][2], []
    for a in source_years(stage, year):
        for t in data.TICKERS:
            js = store.paths(src, t, h, a, root)[1]
            if not (store.paths(src, t, h, a, root)[0].exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов."""
    kind, gname, src = ST7[stage]
    dg = source_digest(stage, h, year, root) if src else None
    if src and dg is None:
        return None
    return {"stage": stage, "kind": kind, "cols": cols_of(all_cols), "grid": gname, "har": list(HAR), "base_score": 0.0,
            "source": src, "source_digest": dg}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grids {имя: sha}, code, cols (234). None — источник не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grids"][ST7[stage][1]], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols,
            "grids": {"K8": store.sha_file(consts.SETKA), "K34": store.sha_file(SETKA_T5)}}
