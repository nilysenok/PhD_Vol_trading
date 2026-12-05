"""Ступени круга 7, лист Л5 (карточка, запись «блок X-021 … до счёта круга 7»): Т20ц — опора и деревья учатся на ln СРЕДНЕГО RV дней t+1…t+h.

Имя в коде латиницей: T20c (в карточке — Т20ц; T20c_0 — Т20ц-0, T20c_5 — Т20ц-5, T12_20c — Т12-20ц). T20c_0 — одна опора без деревьев (справка, в выбор не входит); T20c_5 — деревья, сетка Т5
(34 точки, кривые на ячейке); T12_20c — общий выбор по кривым T20c_5 якорей 2017…Y (`st6_pick.pick_multi`). Опора и деревья — как у Т18gp12 (опора 1, ln d0, ln w0, ln m0, sn0, v0 с границами,
пол; 12 отобранных признаков + w0 + m0; расширяющееся окно; base_score = 0, base_margin = опора), но цель обучения — ln(среднее RV дней t+1…t+h + EPS) (`st19_target`); прогноз RV дня t+h —
ŷ* = ŷ + средний остаток ln(RV_{t+h} + EPS) − ŷ обучающей части. Только h5 и h22. Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + CODE_FILES), параметры
ступени (входы, цель, поправка, опора, пол, границы, источник и сводка ключей источника, сводка total_gain). Прежние файлы не меняются.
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
from .st12_har import FLOOR_PCT, SN_FALLBACK, VOL_DAYS
from .st10_har import M_DAYS, W_DAYS

HORIZONS = (5, 22)
FIRST = 2017
BASE_STAGE = "T18gp12_5"  # образец состава деревьев (отбор признаков по total_gain моделей T6_5a якоря Y−1)
ST19: dict = {"T20c_0": {"kind": "zero", "source": None}, "T20c_5": {"kind": "tune", "source": None}, "T12_20c": {"kind": "multi", "source": "T20c_5"}}
CHAIN = ("T20c_0", "T20c_5", "T12_20c")
ORDER = CHAIN  # порядок листа: справка, затем кривые, затем общий выбор
CODE_FILES = ("st19_stages.py", "st19_cell.py", "st19_target.py") + S14.CODE_FILES + ("st14_stages.py",)
TARGET = {"train": "ln(среднее RV дней t+1…t+h + EPS), h дней известны до первого дня прогнозного периода (tp_h раньше него)",
          "bias": "ŷ* = ŷ + среднее (ln(RV_{t+h} + EPS) − ŷ) по обучающим строкам модели с RV_{t+h} > 0; s², остатки и метрики — по ln RV дня t+h"}


def register() -> None:
    """Имена ступеней круга 7 (и прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms в команде, ПОСЛЕ этого вызова."""
    S14.register()
    for s in ST19:
        consts.STAGES[s] = ("P14", False, None)


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы деревьев — как у T18gp12 якоря year."""
    if stage not in ST19:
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
            pq, js = store.paths(ST19[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def base_spec() -> dict:
    """Описание опоры для ключа (как у Т18gp12, цель — средняя RV): любое число здесь меняет ключ."""
    return {"type": "log_gp", "base": S14.BASE, "windows": [1, W_DAYS, M_DAYS, VOL_DAYS], "sn_fallback": SN_FALLBACK, "floor": {"pct": FLOOR_PCT, "of": "d0 обучающих строк модели"},
            "v0_bounds": "[min, max] v0 обучающих строк модели; строки валидации и прогноза ограничены"}


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник или total_gain не готовы."""
    sp = ST19[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    gd = gains_digest(h, year, root) if year > FIRST else None
    if (sp["source"] and dg is None) or (year > FIRST and gd is None):
        return None
    return {"stage": stage, "kind": sp["kind"], "cols": cols_for(stage, h, year, all_cols, root), "grid": "K34", "base": base_spec(), "target": TARGET, "base_score": 0.0,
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
