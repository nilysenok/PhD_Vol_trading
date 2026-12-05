"""Ступени листа Л3 круга 7 (карточка, запись «блок X-021 … до счёта круга 7»): Т20г, Т20м, Т20мс. Имена латиницей: T20g_5 / T12_20g, T20m_5 / T12_20m, T12_20ms.

Основа везде — T18gp12 (опора 1, ln d0, ln w0, ln m0, sn0, v0 с границами; пол; 12 отобранных признаков + w0 + m0; сетка Т5; общий выбор по всем прошлым валидациям): входы деревьев,
опора, окна — из `st14_stages` / `st14_cell` (ступень-основа `BASE_STAGE`).
Т20г: точки Т5 32, 9, 24, 3 × gamma {0; 2; 5; 10}; номер сочетания = 4·(номер точки в POINTS) + (номер gamma в GAMMAS); кривые на ячейке (T20g_5), общий выбор (T12_20g).
Кривые gamma = 0 берутся из готовых ячеек T18gp12_5 (то же обучение, те же входы), не пересчитываются; gamma > 0 — обучение. Т20м: Т18гп12 с monotone_constraints = +1 по признакам
уровня волатильности (LEVEL), прочие 0; сетка Т5 целиком; h22. Т20мс: ½ ŷ T12_18gp12 + ½ ŷ T12_20m (для форм, линейных по s², это ½ ln F + ½ ln F), h22.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (st14 + st17_*), параметры (спека st14 основы + gamma, точки, n, монотонность, сводка ключей источников).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store, st14_stages
from .consts import CELLS, NS
from .st2_stages import SETKA_T5

BASE_STAGE = "T18gp12_5"  # входы, опора, окна, кривые gamma = 0
POINTS = (32, 9, 24, 3)
GAMMAS = (0.0, 2.0, 5.0, 10.0)
LEVEL = ("rv", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "bv", "w0", "m0")  # уровень волатильности (карточка Т20м)
FIRST = 2017
ST17 = {"T20g_5": {"kind": "tuneg", "source": None, "mono": False, "hs": (5, 22)},
        "T12_20g": {"kind": "multi", "source": "T20g_5", "mono": False, "hs": (5, 22)},
        "T20m_5": {"kind": "tunem", "source": None, "mono": True, "hs": (22,)},
        "T12_20m": {"kind": "multi", "source": "T20m_5", "mono": True, "hs": (22,)},
        "T12_20ms": {"kind": "ms", "source": None, "mono": False, "hs": (22,)}}
PARTS_MS = ("T12_18gp12", "T12_20m")
CHAINS = {"g": ("T20g_5", "T12_20g"), "m": ("T20m_5", "T12_20m", "T12_20ms")}
ORDER = CHAINS["g"] + CHAINS["m"]
CODE_FILES = ("st17_stages.py", "st17_cell.py")


def register() -> None:
    """Имена ступеней круга 6 и листа Л3 — в словари ТЕКУЩЕГО процесса; формы включать ПОСЛЕ этого вызова."""
    st14_stages.register()
    for s in ST17:
        consts.STAGES[s] = ("P14", False, None)


def combos(t5: list, points=None, gammas=None) -> list:
    """Т20г: [(параметры с gamma, номер точки в сетке Т5)] в порядке len(gammas)·k + j (k — точка из `points`, j — gamma из `gammas`); по умолчанию POINTS и GAMMAS."""
    points, gammas = POINTS if points is None else points, GAMMAS if gammas is None else gammas
    return [({**t5[p], "gamma": float(g)}, p) for p in points for g in gammas]


def is_g(stage: str) -> bool:
    """Ступень Т20г (кривые по сочетаниям точка × gamma): T20g_5 и её общий выбор."""
    return ST17[ST17[stage]["source"] or stage]["kind"] == "tuneg"


def grid_of(stage: str, t5: list) -> list:
    """Список параметров, по номерам которого хранятся кривые ступени и источника (Т20г — 16 сочетаний, Т20м — вся сетка Т5)."""
    return [c[0] for c in combos(t5)] if is_g(stage) else list(t5)


def mono_vec(cols: list) -> tuple:
    """+1 у признаков уровня волатильности среди входов деревьев, 0 у прочих (порядок как у входов)."""
    return tuple(1 if c in LEVEL else 0 for c in cols)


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
    sp = ST17[stage]
    base = st14_stages.spec(BASE_STAGE, all_cols, h, year, root)
    if base is None:
        return None
    if sp["kind"] == "tuneg":
        src = digest(BASE_STAGE, h, [year], root)
    elif sp["kind"] == "multi":
        src = digest(sp["source"], h, range(FIRST, year + 1), root)
    elif sp["kind"] == "ms":
        src = [digest(p, h, [year], root) for p in PARTS_MS]
        src = None if None in src else "|".join(src)
    else:
        src = "own"
    if src is None:
        return None
    mono = mono_vec(base["cols"]) if sp["mono"] else None
    g = is_g(stage)
    return {**base, "stage": stage, "kind": sp["kind"], "source": sp["source"], "source_digest": src, "ns": list(NS), "mono": mono, "level": list(LEVEL),
            "points": list(POINTS) if g else None, "gammas": list(GAMMAS) if g else None, "gamma0_reuse": BASE_STAGE if sp["kind"] == "tuneg" else None}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code (`code_sha`), cols (234). None — вход не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
