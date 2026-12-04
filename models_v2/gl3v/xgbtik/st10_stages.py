"""Ступени круга 3 (карточка, запись «до счёта круга 3 (Т15)»): опора на компонентах дня t (d0 = rv_t, w0, m0; Т15й — ещё j0 = jump_t / rv_t).

T15_0 / T15j_0 — одна опора без деревьев (справка, в выбор картин не входит). T15_5 / T15j_5 — деревья на 25 входах (23 собственных + w0 + m0), сетка Т5
(34 точки, кривые на ячейке). T12_15 / T12_15j — общий выбор точки по кривым T15_5 / T15j_5 якорей 2017…Y (как T12_13_a). base_score = 0.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + CODE_FILES), параметры ступени (входы, опора, окна компонент, источник и
сводка ключей ячеек источника). Файлы прежних ступеней не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st10_har import EXTRA, M_DAYS, W_DAYS

# ступень -> параметры: вид (zero / tune / multi), опора со скачком, источник кривых валидации
ST10 = {"T15_0": {"kind": "zero", "jump": False, "source": None}, "T15_5": {"kind": "tune", "jump": False, "source": None},
        "T12_15": {"kind": "multi", "jump": False, "source": "T15_5"},
        "T15j_0": {"kind": "zero", "jump": True, "source": None}, "T15j_5": {"kind": "tune", "jump": True, "source": None},
        "T12_15j": {"kind": "multi", "jump": True, "source": "T15j_5"}}
CHAINS = {"a": ("T15_0", "T15_5", "T12_15"), "j": ("T15j_0", "T15j_5", "T12_15j")}
ORDER = CHAINS["a"] + CHAINS["j"]
FIRST = 2017
N_INPUTS = 25
CODE_FILES = ("st10_stages.py", "st10_cell.py", "st10_har.py", "st7_har.py", "st7_cell.py", "st2_cell.py", "st6_pick.py", "st6_ostatki.py")


def register() -> None:
    """Имена ступеней круга 3 (и прежних листов) — в словари ТЕКУЩЕГО процесса; формы включает st9_forms в команде, ПОСЛЕ этого вызова."""
    from . import otchet_vybor, st8_stages
    st8_stages.register()
    otchet_vybor.N_BY_KIND.setdefault("P25", N_INPUTS)
    for s in ST10:
        consts.STAGES[s] = ("P25", False, None)


def cols_of(all_cols: list) -> list:
    """Входы деревьев: 23 собственных (порядок файла признаков) + w0 + m0 = 25."""
    own = consts.stage_cols("T3a", all_cols)
    bad = [c for c in EXTRA if c in all_cols]
    if bad:
        raise ValueError(f"имена {bad} уже есть среди признаков матрицы")
    return own + list(EXTRA)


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
            pq, js = store.paths(ST10[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов."""
    sp = ST10[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    if sp["source"] and dg is None:
        return None
    return {"stage": stage, "kind": sp["kind"], "cols": cols_of(all_cols), "grid": "K34", "jump": sp["jump"], "base": ["d0", "w0", "m0"],
            "windows": [1, W_DAYS, M_DAYS], "base_score": 0.0, "source": sp["source"], "source_digest": dg}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code, cols (234). None — источник не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
