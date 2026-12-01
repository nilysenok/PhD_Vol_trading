"""UPR11 (лист Р12-UPR11, Ж-327, толкование (138)): упрощение простых версий HAR-J h1 и h5. Базы, ступени по осям, ворота, меры сложности, пути, sha кода и карточки.

Базы (не меняются): h1 — `T1S5.h1.Z.K1E1`, h5 — `T1S7.h5.Z.E2P6` + КЛ1. Выбор — только dev (t⁺ ≤ 31.12.2021) (70); full — ворота выбранной ступени, не выбор.
Ворота (138): (1) потеря М17 dev против базы ≤ 3,0 % (точечно); (2) М17 full кандидата ≤ цели (h1 0,480; h5 0,740); (3) реальное сокращение по (43). Скачки обязательны в каждой ступени.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr8 import spec as S8

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/UPR11"
OUT = ROOT / "data/regen/gl3v/UPR11"
CARD = DOCS / "UPR11_CARD.md"
REGISTRY = reestr.REESTR  # тесты подменяют путь; все обращения к реестру листа — через `registry()`
PFX, CYCLE, TEAM = "UPR11", "UPR11", "UPR"
CELLS = {"HJ1": 1, "HJ5": 5}
DEV_YEARS, FULL_YEARS = tuple(range(2017, 2022)), tuple(range(2017, 2026))

LOSS_MAX_PCT = 3.0  # ворота (1): слова владельца Ж-327 «до 3 % на dev»
TARGET = {"HJ1": 0.480, "HJ5": 0.740}  # ворота (2): цель на full
MIN_CUT_PCT = 10.0  # ворота (3): хотя бы одна мера меньше не менее чем на 10 %
GROW_TOL_PCT = 2.0  # … а рост остальных мер не больше 2 %
MEASURES = ("params", "estimates", "reest", "window")  # меры (43)/(138): параметры, оценки за dev (параметры × переоценки), переоценки за dev, длина самого длинного окна признаков, дней
BASE_KL = {"HJ1": "KL0", "HJ5": "KL1"}
BASE = {c: S8.BASE[c] for c in CELLS}  # HJ1: HSpec(1, d_wm, pool, 0, K1, lnJ, jump, k = 2); HJ5: HSpec(5, sum, grp, 6, —, lnJ, jump, k = 1)
COMBO = ("C1", "C2")

# ступень: id -> (ось, пояснение, изменения поверх базы). Оси: R — реже переоценка; W — без недельной / месячной компоненты; P — общие свободные члены (число групп); S — h5 в структуре h1.
CAND = {
    "HJ1": {"R3": ("R", "переобучение раз в 3 года (якоря 2017, 2020, 2023)", {"k": 3}),
            "R9": ("R", "один раз на старте (якорь 2017, дальше модель не обновляется)", {"k": 9}),
            "DW": ("W", "без месячной компоненты: d и w раздельно + ln J", {"rv": "d_w"}),
            "DJ": ("W", "без недельной и месячной: только d + ln J", {"rv": "d"})},
    "HJ5": {"P4": ("P", "4 групповых свободных члена вместо 6", {"ng": 4}),
            "P3": ("P", "3 групповых свободных члена", {"ng": 3}),
            "P1": ("P", "один общий свободный член", {"het": "pool", "ng": 0}),
            "R2": ("R", "переобучение раз в 2 года (якоря 2017, 2019, 2021)", {"k": 2}),
            "R9": ("R", "один раз на старте (якорь 2017)", {"k": 9}),
            "DW": ("W", "без месячной компоненты: один коэффициент у ln RV^d + ln RV^w, + ln J", {"rv": "sum_dw"}),
            "DJ": ("W", "без недельной и месячной: только d + ln J", {"rv": "d"}),
            "S1": ("S", "структура h1: d и w + m раздельно, общий свободный член, σ̂²/2 внутри (КЛ-слоя нет), переобучение раз в 2 года",
                   {"rv": "d_wm", "het": "pool", "ng": 0, "sig": True, "k": 2})}}
COMBO_AXES = {"HJ1": ("R", "W"), "HJ5": ("P", "R", "W")}  # ось S меняет те же поля, что P, R, W, — в сочетания не входит
CODE_FILES = ("spec.py", "harj.py", "gates.py", "lad.py", "run.py", "series.py", "report.py")
EXT = ("upr8/harj.py", "upr8/evalr.py", "upr8/spec.py", "t1s7/calc.py", "t1s7/spec.py", "t1s3/s3_calc.py", "t1s5/calc.py", "t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1s2/s2_calc.py",
       "kal/calc.py", "kal/pit.py", "kal/evalu.py", "kal/spec.py", "common/data.py", "common/wf.py", "common/m17.py", "common/m17_table.py", "common/evalq.py", "common/reestr.py",
       "stat/boot.py", "stat/core.py", "stat/series.py")


def registry() -> Path:
    return REGISTRY


def hmap() -> dict:
    return dict(CELLS)


def cell_h(cell: str) -> int:
    return CELLS[cell]


def rid(cell: str, k: str) -> str:
    return f"{PFX}.{cell}.{k}"


def ids_of(cell: str) -> list:
    return list(CAND[cell]) + list(COMBO)


def axis_of(cell: str, k: str) -> str:
    return CAND[cell][k][0]


def cfg_of(cell: str, ks) -> object:
    """Спецификация ступени или сочетания: база с изменениями (`dataclasses.replace`), порядок — как в списке."""
    up: dict = {}
    for k in ks:
        up.update(CAND[cell][k][2])
    return replace(BASE[cell], **up)


def kls_of(cfg) -> tuple:
    """Допустимые КЛ кандидата: при σ̂²/2 внутри модели (K1) слоя калибровки нет (как у базы h1); иначе — варианты правила (24) на собственном ряде (37)."""
    return ("KL0",) if cfg.sig else ("KL1", "KL2", "KL3", "KL6", "KL6b")


def series_path(cell: str, k: str, stage: str) -> Path:
    return OUT / f"{PFX}.{cell}.{k}.{stage}.parquet"  # stage — dev | full: окно в имени файла (класс № 223 а)


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES if (d / n).exists()).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


# ---- меры сложности (43), (138) -----------------------------------------------------------------------------------------------------------------------------------
def n_intercepts(sp) -> int:
    return {"pool": 1, "fe": 17, "grp": sp.ng}[sp.het]


def n_params(sp, kl: str) -> int:
    """Наклоны + свободные члены + σ̂² (K1) + параметр калибровки (КЛ0 — нет)."""
    from .harj import SLOPES  # noqa: PLC0415
    return SLOPES[sp.rv] + int(sp.jump) + n_intercepts(sp) + int(sp.sig) + (0 if kl == "KL0" else 1)


def complexity(sp, kl: str) -> dict:
    """Меры ступени: параметры; оценки по бумагам (свободные члены бумаги или группы; наклоны общие); переоценки за dev и за full; оценки за dev = параметры × переоценки; окно признаков, дней."""
    from . import harj  # noqa: PLC0415
    p = n_params(sp, kl)
    re_dev, re_full = len(harj.anchors_in(sp.k, DEV_YEARS)), len(harj.anchors_in(sp.k, FULL_YEARS))
    return {"params": p, "per_ticker": n_intercepts(sp), "reest": re_dev, "reest_full": re_full, "estimates": p * re_dev, "window": harj.WINDOW[sp.rv], "kl": kl,
            "slopes": harj.SLOPES[sp.rv] + int(sp.jump), "sig": int(sp.sig)}
