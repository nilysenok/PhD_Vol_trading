"""Ступени листа Л6 круга 7 (карточка, запись «блок X-021 … до счёта круга 7»): Т20в — деревья бумаги учатся на своих строках (вес 1) и строках остальных 16 бумаг (вес ω).

Имена латиницей: T20v10_5 / T12_20v10 (ω = 0,1: 17 моделей на якорь и горизонт, по одной на бумагу) и T20v100_5 / T12_20v100 (ω = 1: одна модель на якорь и горизонт на все 17 бумаг).
Основа — T18gp12 (`BASE_STAGE`): вход деревьев (12 отобранных + w0 + m0), опора каждой бумаги (1, ln d0, ln w0, ln m0, sn0, v0 с границами; пол) и её окна — как в ячейках T18gp12;
base_margin каждой строки — опора ЕЁ бумаги, признаки бумаг не нормируются. Точка сетки Т5 — 32 (одна, `POINT`); число деревьев — пять прежних значений NS.
T20vX_5 — кривые валидации на ячейке (по строкам своей бумаги); T12_20vX — общий выбор n по кривым якорей 2017…Y всех бумаг (`st6_pick.pick_multi`), итоговая модель на final_train.
В обучение попадают строки всех бумаг только с датой цели раньше первого дня прогнозного (валидационного) года — маски `windows.split` каждой бумаги.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (st14 + st20_*), параметры (спека st14 основы + ω, точка, n, список бумаг пула, сводка ключей источника).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store, st14_stages
from .consts import CELLS, NS
from .st2_stages import SETKA_T5

BASE_STAGE = "T18gp12_5"  # входы, опора, окна
POINT = 32  # точка сетки Т5
FIRST = 2017
ST20 = {"T20v100_5": {"kind": "tune", "omega": 1.0, "source": None, "hs": (5, 22)},
        "T12_20v100": {"kind": "multi", "omega": 1.0, "source": "T20v100_5", "hs": (5, 22)},
        "T20v10_5": {"kind": "tune", "omega": 0.1, "source": None, "hs": (5, 22)},
        "T12_20v10": {"kind": "multi", "omega": 0.1, "source": "T20v10_5", "hs": (5, 22)}}
CHAINS = {"w100": ("T20v100_5", "T12_20v100"), "w10": ("T20v10_5", "T12_20v10")}
ORDER = CHAINS["w100"] + CHAINS["w10"]
CODE_FILES = ("st20_stages.py", "st20_cell.py")


def register() -> None:
    """Имена ступеней круга 6 и листа Л6 — в словари ТЕКУЩЕГО процесса; формы включать ПОСЛЕ этого вызова."""
    st14_stages.register()
    for s in ST20:
        consts.STAGES[s] = ("P14", False, None)


def grid_of(t5: list) -> list:
    """Сетка ступеней листа — одна точка (номер 0 = точка 32 сетки Т5); по ней хранятся кривые и читаются источником."""
    return [t5[POINT]]


def is_group(stage: str) -> bool:
    """Одна модель на все бумаги (ω = 1): ячейки 17 бумаг считаются одним заданием."""
    return ST20[stage]["omega"] == 1.0


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(st14_stages.code_sha().encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def digest(stage: str, h: int, years, root: Path = CELLS):
    """Сводка ключей ячеек 17 бумаг ступени за якоря years; None, если хоть одна не готова."""
    parts = []
    for a in years:
        for t in data.TICKERS:
            pq, js = store.paths(stage, t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{stage}:{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если вход (total_gain, ячейки источника) не готов."""
    sp = ST20[stage]
    base = st14_stages.spec(BASE_STAGE, all_cols, h, year, root)
    if base is None:
        return None
    src = digest(sp["source"], h, range(FIRST, year + 1), root) if sp["source"] else "own"
    if src is None:
        return None
    return {**base, "stage": stage, "kind": sp["kind"], "source": sp["source"], "source_digest": src, "ns": list(NS), "omega": sp["omega"], "point": POINT,
            "pool": list(data.TICKERS), "weights": "1 своя бумага, omega остальные; base_margin — опора своей бумаги", "pool_rows": "цель строки раньше первого дня года модели"}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code (`code_sha`), cols (234). None — вход не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
