"""Сверка IRAO новой версии (X-021 п. 2; карточка, абзац «Сверка IRAO новой версии»; не круг, в выбор не входит): T12_18gp12 с исключением задетых пар из обучения.

Имена в коде: T18gp12_5d — настройка (кривые на ячейке, сетка Т5; источник общей точки), T12_18gp12_d — итоговая ступень (в карточке Т12-18гп12-д). База — T18gp12_5 / T12_18gp12 (st14):
опора gp (1, ln d0, ln w0, ln m0, sn0, v0 с границами v0 и полом d0 обучающих строк), деревья — 12 отобранных входов + w0 + m0 (у якоря 2017 — 25). Отличие одно: строки обучения со списочной парой
(бумага, дата t, h) из `PARY.csv` (`st13_excl`) исключены из МНК опоры, пола, границ v0, fallback (среднего ln RV), деревьев (настройки и итоговых) и s² обучающей части; строки валидации и прогноза
не меняются. Отбор входов деревьев (total_gain моделей T6_5a якоря Y−1) не меняется. Ключ ячейки = ключ st14 + имя списка и sha множества пар + код st21; источник общего выбора — T18gp12_5d.
Прежние файлы не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st6_stages import gains_digest
from .st10_har import M_DAYS, W_DAYS
from .st12_har import FLOOR_PCT, SN_FALLBACK, VOL_DAYS
from .st13_excl import digest, pairs_of
from . import st14_stages as S14

FIRST = S14.FIRST
ST21 = {"T18gp12_5d": {"kind": "tune", "var": "gp", "sel": True, "source": None, "base": "T18gp12_5", "excl": "PARY"},
        "T12_18gp12_d": {"kind": "multi", "var": "gp", "sel": True, "source": "T18gp12_5d", "base": "T12_18gp12", "excl": "PARY"}}
ORDER = tuple(ST21)
CHAINS = {"d": ORDER}
CODE_FILES = S14.CODE_FILES + ("st21_stages.py", "st21_cell.py", "st13_excl.py")


def register() -> None:
    """Имена ступеней st21 (и прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms в команде, ПОСЛЕ этого вызова."""
    S14.register()
    for s in ST21:
        consts.STAGES[s] = ("P14", False, None)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы деревьев — те же, что у базы (отбор по total_gain T6_5a якоря Y−1 списком не меняется)."""
    return S14.cols_for(ST21[stage]["base"], h, year, all_cols, root)


def source_digest(stage: str, h: int, year: int, root: Path = CELLS):
    """Сводка ключей ячеек источника (17 бумаг, якоря 2017…Y); None, если хоть одна не готова."""
    parts = []
    for a in range(FIRST, year + 1):
        for t in data.TICKERS:
            pq, js = store.paths(ST21[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник или total_gain не готовы."""
    sp = ST21[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    gd = gains_digest(h, year, root) if year > FIRST else None
    if (sp["source"] and dg is None) or (year > FIRST and gd is None):
        return None
    floor = {"pct": FLOOR_PCT, "of": "d0 обучающих строк модели (без исключённых пар)", "target": "ln(max(RV, пол) + EPS) только в оценке опоры"}
    bounds = "v0 строк валидации и прогноза ограничен [min, max] v0 обучающих строк модели без исключённых пар (своя бумага, свой якорь); обучение не меняется"
    return {"stage": stage, "kind": sp["kind"], "cols": cols_for(stage, h, year, all_cols, root), "grid": "K34", "var": sp["var"], "base": S14.BASE,
            "windows": [1, W_DAYS, M_DAYS, VOL_DAYS], "sn_fallback": SN_FALLBACK, "floor": floor, "v0_bounds": bounds, "base_score": 0.0, "k_sel": S14.K_SEL,
            "gains_digest": gd, "source": sp["source"], "source_digest": dg, "excl": sp["excl"], "excl_pairs": digest(pairs_of(sp["excl"]))}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code, cols (234). None — источник или total_gain не готовы."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
