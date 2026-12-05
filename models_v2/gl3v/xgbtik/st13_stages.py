"""Сверка X-017 (карточка, запись «блок X-017: сверка с исключением задетых пар IRAO — до счёта»): Т17о с исключением задетых пар из обучения.

Имена в коде: T17o_5d → T12_17o_d (список PARY.csv) и T17o_5d5 → T12_17o_d5 (список PARY_5SKACHKOV.csv); в карточке — Т12-17о-д и Т12-17о-д5. База — T17o_5 → T12_17o (st12): опора
«o» (1, ln d0, ln w0, ln m0, sn0, v0), деревья — 25 входов, сетка Т5, кривые на ячейке, общий выбор по всем прошлым валидациям. Отличие одно: строки обучения со
списочной парой (бумага, дата t, h) исключены из оценки опоры, обучения деревьев (модель настройки и итоговая) и s² обучающей части; строки валидации и прогноза не меняются.
Это не круг и не кандидат: в выбор картин А и Б ступени не входят (`otchet_odnost.SPRAVKA`). Ключ ячейки = ключ st12 + имя списка и sha множества пар + код st13; источник
общего выбора — T17o_5d / T17o_5d5. Файлы прежних ступеней не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, st12_stages as S12, store
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st10_har import M_DAYS, W_DAYS
from .st12_har import SN_FALLBACK, VOL_DAYS
from .st13_excl import digest, pairs_of

VAR = "o"
ST13 = {"T17o_5d": {"kind": "tune", "excl": "PARY", "source": None, "base": "T17o_5"},
        "T12_17o_d": {"kind": "multi", "excl": "PARY", "source": "T17o_5d", "base": "T12_17o"},
        "T17o_5d5": {"kind": "tune", "excl": "PARY5", "source": None, "base": "T17o_5"},
        "T12_17o_d5": {"kind": "multi", "excl": "PARY5", "source": "T17o_5d5", "base": "T12_17o"}}
for _s, _sp in ST13.items():
    _sp["var"] = VAR
ORDER = tuple(ST13)
CHAINS = {"d": ("T17o_5d", "T12_17o_d"), "d5": ("T17o_5d5", "T12_17o_d5")}
FIRST = 2017
CODE_FILES = S12.CODE_FILES + ("st13_stages.py", "st13_cell.py", "st13_excl.py")


def register() -> None:
    """Имена ступеней st13 (и круга 5, прежних) — в словари ТЕКУЩЕГО процесса; формы включает st11_forms в команде, ПОСЛЕ этого вызова."""
    S12.register()
    for s in ST13:
        consts.STAGES[s] = ("P25", False, None)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_digest(stage: str, h: int, year: int, root: Path = CELLS):
    """Сводка ключей ячеек источника (17 бумаг, якоря 2017…Y); None, если хоть одна не готова."""
    parts = []
    for a in range(FIRST, year + 1):
        for t in data.TICKERS:
            pq, js = store.paths(ST13[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов."""
    sp = ST13[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    if sp["source"] and dg is None:
        return None
    return {"stage": stage, "kind": sp["kind"], "cols": S12.cols_of(all_cols), "grid": "K34", "var": VAR, "base": S12.BASE[VAR], "windows": [1, W_DAYS, M_DAYS, VOL_DAYS],
            "sn_fallback": SN_FALLBACK, "floor": None, "base_score": 0.0, "source": sp["source"], "source_digest": dg, "excl": sp["excl"],
            "excl_pairs": digest(pairs_of(sp["excl"]))}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code, cols (234). None — источник не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
