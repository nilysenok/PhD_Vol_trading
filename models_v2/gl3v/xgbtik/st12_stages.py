"""Ступени круга 5 (карточка, запись «до счёта круга 5 (Т17)»): опора Т16с (1, ln d0, ln w0, ln m0, sn0) с одним добавлением.

Имена в коде латиницей: T17l, T17p, T17o (в карточке — Т17л, Т17п, Т17о): l — ln d1 и ln d2 (RV дней t−1, t−2); p — пол 1-го процентиля для d0, w0, m0 и цели оценки опоры;
o — v0, всплеск объёма дня t. T17x_0 — одна опора без деревьев (справка, в выбор картин не входит). T17x_5 — деревья, сетка Т5 (34 точки, кривые на ячейке).
T12_17x — общий выбор по кривым T17x_5 якорей 2017…Y (как T12_16s). Деревья — 25 входов (23 собственных + w0 + m0, как у Т15 / Т16с). base_score = 0.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + CODE_FILES), параметры ступени (входы, опора, окна, пол, источник и сводка ключей
ячеек источника). Файлы прежних ступеней не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st10_har import M_DAYS, W_DAYS
from .st12_har import FLOOR_PCT, SN_FALLBACK, VARS, VOL_DAYS

TREE_EXTRA = ("w0", "m0")  # добавка к 23 собственным входам деревьев — у всех трёх ступеней одна
BASE = {"l": ["d0", "w0", "m0", "sn0", "d1", "d2"], "p": ["d0", "w0", "m0", "sn0"], "o": ["d0", "w0", "m0", "sn0", "v0"]}
ST12: dict = {}
for _v in VARS:
    ST12[f"T17{_v}_0"] = {"kind": "zero", "var": _v, "source": None}
    ST12[f"T17{_v}_5"] = {"kind": "tune", "var": _v, "source": None}
    ST12[f"T12_17{_v}"] = {"kind": "multi", "var": _v, "source": f"T17{_v}_5"}
CHAINS = {v: (f"T17{v}_0", f"T17{v}_5", f"T12_17{v}") for v in VARS}
ORDER = tuple(s for v in VARS for s in CHAINS[v])
FIRST = 2017
N_INPUTS = 25
CODE_FILES = ("st12_stages.py", "st12_cell.py", "st12_har.py", "st10_har.py", "st7_har.py", "st7_cell.py", "st2_cell.py", "st6_pick.py", "st6_ostatki.py")


def register() -> None:
    """Имена ступеней круга 5 (и прежних, кругов 3–4) — в словари ТЕКУЩЕГО процесса; формы включает st11_forms в команде, ПОСЛЕ этого вызова."""
    from . import otchet_vybor, st11_stages
    st11_stages.register()
    otchet_vybor.N_BY_KIND.setdefault("P25", N_INPUTS)
    for s in ST12:
        consts.STAGES[s] = ("P25", False, None)


def cols_of(all_cols: list) -> list:
    """Входы деревьев: 23 собственных (порядок файла признаков) + w0 + m0 = 25."""
    own = consts.stage_cols("T3a", all_cols)
    bad = [c for c in TREE_EXTRA if c in all_cols]
    if bad:
        raise ValueError(f"имена {bad} уже есть среди признаков матрицы")
    return own + list(TREE_EXTRA)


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
            pq, js = store.paths(ST12[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов."""
    sp = ST12[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    if sp["source"] and dg is None:
        return None
    floor = {"pct": FLOOR_PCT, "of": "d0 обучающих строк модели", "target": "ln(max(RV, пол) + EPS) только в оценке опоры"} if sp["var"] == "p" else None
    return {"stage": stage, "kind": sp["kind"], "cols": cols_of(all_cols), "grid": "K34", "var": sp["var"], "base": BASE[sp["var"]],
            "windows": [1, W_DAYS, M_DAYS, VOL_DAYS], "sn_fallback": SN_FALLBACK, "floor": floor, "base_score": 0.0, "source": sp["source"],
            "source_digest": dg}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code, cols (234). None — источник не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
