"""Ступени круга 7, лист Л4 (карточка, запись «блок X-021 … до счёта круга 7»): Т20л (степенная опора с окном 5,5 года) и Т20ок (опора Т18gp12 с окном 5,5 года).

Имена в коде латиницей: T20l, T20ok (в карточке — Т20л, Т20ок). T20x_0 — одна опора без деревьев (справка, в выбор не входит); T20x_5 — деревья, сетка Т5 (34 точки, кривые на ячейке);
T12_20x — общий выбор по кривым T20x_5 якорей 2017…Y (`st6_pick.pick_multi`). Деревья — как у T18gp12: 12 отобранных признаков + w0 + m0 (`st14_stages.cols_for`), расширяющееся окно,
base_score = 0, base_margin = опора. Только h5 и h22. Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + CODE_FILES), параметры ступени
(входы, опора, окно, пол, границы, источник и сводка ключей источника, сводка total_gain). Прежние файлы не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store, st14_stages as S14
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st6_stages import gains_digest
from .st10_har import M_DAYS, W_DAYS
from .st12_har import FLOOR_PCT, SN_FALLBACK, VOL_DAYS
from .st18_har import JCOLS, LAM, WINDOW_MONTHS

HORIZONS = (5, 22)
FIRST = 2017
BASE_STAGE = "T18gp12_5"  # образец состава деревьев (отбор признаков по total_gain моделей T6_5a якоря Y−1)
VARIANTS = ("l", "ok")
ST18: dict = {}
for _v in VARIANTS:
    ST18[f"T20{_v}_0"] = {"kind": "zero", "var": _v, "source": None}
    ST18[f"T20{_v}_5"] = {"kind": "tune", "var": _v, "source": None}
    ST18[f"T12_20{_v}"] = {"kind": "multi", "var": _v, "source": f"T20{_v}_5"}
CHAINS = {v: (f"T20{v}_0", f"T20{v}_5", f"T12_20{v}") for v in VARIANTS}
ORDER = ("T20l_0", "T20ok_0", "T20l_5", "T12_20l", "T20ok_5", "T12_20ok")  # порядок листа: справки, затем Т20л, затем Т20ок
CODE_FILES = ("st18_stages.py", "st18_cell.py", "st18_har.py") + S14.CODE_FILES + ("st14_stages.py",)


def register() -> None:
    """Имена ступеней круга 7 (и прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms в команде, ПОСЛЕ этого вызова."""
    S14.register()
    for s in ST18:
        consts.STAGES[s] = ("P14", False, None)


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы деревьев — как у T18gp12 якоря year."""
    if stage not in ST18:
        raise KeyError(stage)
    return S14.cols_for(BASE_STAGE, h, year, all_cols, root)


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
            pq, js = store.paths(ST18[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def base_spec(var: str) -> dict:
    """Описание опоры варианта для ключа: любое число здесь меняет ключ."""
    win = {"months": WINDOW_MONTHS, "start": "первый день периода модели (1 января Y — итог, Y−1 — настройка) минус months; строки обучения с датой t не раньше"}
    if var == "l":
        return {"type": "power", "lam": LAM, "regs": ["d0", "w0", "m0", *JCOLS], "windows": [1, W_DAYS, M_DAYS], "window": win, "min_rows": 10,
                "filter": "прогноз вне [min, max] цели RV^λ пригодных строк окна или не конечный -> среднее цели; затем ^(1/λ), ln(max(F, EPS))"}
    return {"type": "log_gp", "base": ["d0", "w0", "m0", "sn0", "v0"], "windows": [1, W_DAYS, M_DAYS, VOL_DAYS], "sn_fallback": SN_FALLBACK, "window": win,
            "floor": {"pct": FLOOR_PCT, "of": "d0 строк окна"}, "v0_bounds": "[min, max] v0 строк окна; строки валидации и прогноза ограничены"}


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник или total_gain не готовы."""
    sp = ST18[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    gd = gains_digest(h, year, root) if year > FIRST else None
    if (sp["source"] and dg is None) or (year > FIRST and gd is None):
        return None
    return {"stage": stage, "kind": sp["kind"], "cols": cols_for(stage, h, year, all_cols, root), "grid": "K34", "base": base_spec(sp["var"]), "base_score": 0.0,
            "k_sel": S14.K_SEL, "gains_digest": gd, "source": sp["source"], "source_digest": dg}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code, cols (234). None — источник или total_gain не готовы."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
