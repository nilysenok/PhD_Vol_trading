"""UPR8 (лист Р8-UPR, Ж-324 п. 11): минимально достаточные спецификации и устойчивость самостоятельных моделей. Состав ступеней, базовые спецификации, идентификаторы, пути, sha кода и карточки.

Клетки: HAR-J h1, h5, h22; XGBoost h1, h5, h22; LightGBM h5. Карточка до счёта — `docs/otchety/gl3v/UPR8/UPR8_CARD.md` (ступени, критерии, ожидания). Выбор — только dev (t⁺ ≤ 31.12.2021) (70);
full — просмотр принятых (71). Ступень — «изменения поверх базы клетки»; лестница измерения идёт до первого не прошедшего (50). Закрытые модули импортируются, не правятся.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from models_v2.gl3v.t2s5 import calc as xcalc
from models_v2.gl3v.t3s4 import fit as lfit

from . import gbm, harj

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/UPR8"
OUT = ROOT / "data/regen/gl3v/UPR8"
CARD = DOCS / "UPR8_CARD.md"
PFX, CYCLE, TEAM = "UPR8", "UPR8", "UPR"
SEEDS = (42, 43, 44)
DEV_YEARS, ADD_YEARS = tuple(range(2017, 2022)), tuple(range(2022, 2026))
LIM_PCT = 1.0  # граница (42б): порог потери по бумагам, годам и кризисному окну
MIN_TICKERS, MIN_YEARS = 14, 4  # устойчивость: бумаг из 17 и лет из 5 с потерей ≤ LIM_PCT
CRISIS = {"2020-02…04": ("2020-02-01", "2020-04-30"), "2022-02…03": ("2022-02-01", "2022-03-31")}
GATE_WINDOW = "2020-02…04"  # решающее окно (dev); 2022-02…03 — просмотр на full (71)
MIN_CUT_PCT = 10.0  # реальное сокращение: хотя бы одна мера сложности меньше не менее чем на 10 %
GROW_TOL_PCT = 2.0  # ни одна мера не растёт больше чем на 2 % (шум числа деревьев/листьев при ES)

CELLS = {"HJ1": ("harj", 1), "HJ5": ("harj", 5), "HJ22": ("harj", 22), "XG1": ("xgb", 1), "XG5": ("xgb", 5), "XG22": ("xgb", 22), "LG5": ("lgb", 5)}
NAME = {"HJ": "HAR-J", "XG": "XGBoost", "LG": "LightGBM"}

# базовая спецификация клетки = спецификация действующей рекомендованной (R10); у бустингов — три зерна (61), у HAR-J — один ряд
BASE = {"HJ1": harj.HSpec(1, "d_wm", "pool", 0, True, "lnJ", True, 2),  # T1S5.h1.Z.K1E1
        "HJ5": harj.HSpec(5, "sum", "grp", 6, False, "lnJ", True, 1),  # T1S7.h5.Z.E2P6
        "HJ22": harj.HSpec(22, "dwm", "fe", 0, False, "share22", True, 1),  # T1c10.J1b
        "XG1": gbm.XCfg(1, "ALL", 4, 764, 120, 1, "json", SEEDS),  # T2S5.D4 (рекомендованная T2S5.S1 — её зерно 42)
        "XG5": gbm.XCfg(5, "F7", 1, 200, None, 1, "h0", SEEDS),  # T2S5.K2
        "XG22": gbm.XCfg(22, "F1", 3, 51, None, 2, "json", SEEDS),  # T2S4.D3 (рекомендованная T2S4.Kc — её зерно 42)
        "LG5": gbm.LCfg(250, "fit", 2, "F15", SEEDS)}  # T3S4.h5.K2 (рекомендованная T3S4.h5.S1 — её зерно 42)
# ступени: id -> (измерение, пояснение, изменения поверх базы). Порядок объявления внутри измерения = порядок проверки (от простого к более простому)
CAND = {"HJ1": {},
        "HJ5": {"N2": ("RV", "без дневного члена: β(ln RV^w + ln RV^m) + γ ln J (общий коэффициент w, m)", {"rv": "wm"}),
                "P5": ("GRP", "5 групповых свободных членов вместо 6", {"ng": 5}),
                "P4": ("GRP", "4 групповых свободных члена", {"ng": 4})},
        "HJ22": {"E1": ("RV", "общий коэффициент у ln RV^w + ln RV^m (дневной отдельно)", {"rv": "d_wm"}),
                 "E2": ("RV", "общий коэффициент у ln RV^d + ln RV^w + ln RV^m", {"rv": "sum"}),
                 "N1": ("DAILY", "без дневного члена: ln RV^w, ln RV^m раздельно + доля скачка", {"rv": "w_m"}),
                 "N2": ("DAILY", "без дневного члена, общий коэффициент у ln RV^w + ln RV^m", {"rv": "wm"}),
                 "P6": ("GRP", "6 групповых свободных членов вместо 17", {"het": "grp", "ng": 6}),
                 "P3": ("GRP", "3 групповых свободных члена", {"het": "grp", "ng": 3})},
        "XG1": {"I120": ("FEAT", "120 входов из 234: верхние по total_gain модели якоря (по обучению якоря)", {"topk": 120}),
                "I60": ("FEAT", "60 входов по total_gain", {"topk": 60}),
                "I30": ("FEAT", "30 входов по total_gain", {"topk": 30}),
                "I15": ("FEAT", "15 входов по total_gain", {"topk": 15}),
                "L8": ("LEAVES", "не более 8 листьев в дереве (lossguide, глубина 4)", {"leaves": 8}),
                "L6": ("LEAVES", "не более 6 листьев в дереве", {"leaves": 6}),
                "G100": ("TREES", "100 деревьев без ES вместо 120", {"fixed": 100}),
                "G90": ("TREES", "90 деревьев без ES", {"fixed": 90})},
        "XG5": {"I6": ("FEAT", "6 входов из 7 по total_gain (пни)", {"topk": 6}),
                "I5": ("FEAT", "5 входов по total_gain", {"topk": 5}),
                "I4": ("FEAT", "4 входа по total_gain", {"topk": 4}),
                "I3": ("FEAT", "3 входа по total_gain", {"topk": 3}),
                "G200": ("TREES", "ровно 200 деревьев без ES (обучение на всех закрытых парах, без блока ES)", {"fixed": 200, "cap": 200}),
                "G150": ("TREES", "ровно 150 деревьев без ES", {"fixed": 150, "cap": 150})},
        "XG22": {"L6": ("LEAVES", "не более 6 листьев в дереве (lossguide, глубина 3)", {"leaves": 6}),
                 "L5": ("LEAVES", "не более 5 листьев в дереве", {"leaves": 5}),
                 "T45": ("TREES", "потолок ES 45 деревьев вместо 51", {"cap": 45})},
        "LG5": {"I12": ("FEAT", "12 входов из 15 по gain модели якоря (по обучению якоря)", {"topk": 12}),
                "I10": ("FEAT", "10 входов по gain", {"topk": 10}),
                "I8": ("FEAT", "8 входов по gain", {"topk": 8}),
                "GF200": ("TREES", "200 деревьев вместо 250 (без ES)", {"n": 200}),
                "GF175": ("TREES", "175 деревьев", {"n": 175}),
                "L6": ("LEAVES", "num_leaves 6 вместо 8", {"leaves": 6}),
                "L4": ("LEAVES", "num_leaves 4", {"leaves": 4})}}
DIMS = {"HJ5": ("RV", "GRP"), "HJ22": ("RV", "DAILY", "GRP"), "XG1": ("FEAT", "LEAVES", "TREES"), "XG5": ("FEAT", "TREES"), "XG22": ("LEAVES", "TREES"),"LG5": ("FEAT", "TREES", "LEAVES")}
FAMILY = {"RV": "RV", "DAILY": "RV"}  # измерения одной семьи не сочетаются: берётся простейшая принятая вершина семьи
SIDE_NOTE = {"HJ1": "новых непроверенных осей нет: E2 (общий коэффициент d + w + m) — S7, граница против точной 1,03 %; K1, E1, R1, свободный член, скачок — S2…S5",
             "XG1": "", "XG5": "", "XG22": "", "LG5": "", "HJ5": "", "HJ22": ""}
MAX_STEPS = {k: len(v) + 2 for k, v in CAND.items()}  # ступени + сочетания (K_m ≤ 2 попытки): верхняя оценка числа регистраций до счёта

CODE_FILES = ("spec.py", "harj.py", "gbm.py", "evalr.py", "lad.py", "run.py")
EXT = ("t1s7/calc.py", "t1c10/c10_feat.py", "t1c10/c10_eng.py", "t1s3/s3_calc.py", "t1s5/calc.py", "t1/engine.py", "t1/feat.py", "t1/fit.py", "t2s5/calc.py", "t2/steps.py", "t2/ctx.py",
       "t3s4/fit.py", "t3s3/fit.py", "t3/eng.py", "t2s4/sel.py", "t2s4/reg.py", "kal/calc.py", "kal/pit.py", "kal/evalu.py", "kal/spec.py", "common/data.py", "common/wf.py", "common/m17.py",
       "common/m17_table.py", "common/evalq.py", "stat/boot.py", "stat/core.py", "stat/series.py")


def hmap() -> dict:
    return {c: v[1] for c, v in CELLS.items()}


def rid(cell: str, k: str) -> str:
    return f"{PFX}.{cell}.{k}"


def cell_h(cell: str) -> int:
    return CELLS[cell][1]


def ladder(cell: str, dim: str) -> list:
    return [k for k, v in CAND[cell].items() if v[0] == dim]


def cfg_of(cell: str, k: str):
    """Спецификация ступени k: база с изменениями (`dataclasses.replace`)."""
    from dataclasses import replace
    return replace(BASE[cell], **CAND[cell][k][2])


def series_path(cell: str, k: str, stage: str, seed: int) -> Path:
    return OUT / f"{PFX}.{cell}.{k}_{stage}_s{seed}.parquet"


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES if (d / n).exists()).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


# ---- сложность (43): параметры и меры HAR-J — функции спецификации; у бустингов — из мета моделей -------------------------------------------------------------------------
def n_slopes(sp: harj.HSpec) -> int:
    return {"dwm": 3, "d_wm": 2, "sum": 1, "w_m": 2, "wm": 1}[sp.rv] + int(sp.jump)


def n_intercepts(sp: harj.HSpec) -> int:
    return {"pool": 1, "fe": 17, "grp": sp.ng}[sp.het]


def n_params(sp: harj.HSpec, kl: str) -> int:
    """Наклоны + свободные члены + σ̂² (K1) + параметр калибровки (КЛ0 — нет)."""
    return n_slopes(sp) + n_intercepts(sp) + int(sp.sig) + (0 if kl == "KL0" else 1)


def n_features(sp: harj.HSpec) -> int:
    return {"dwm": 3, "d_wm": 2, "sum": 1, "w_m": 2, "wm": 1}[sp.rv] + int(sp.jump)


def n_inputs(cell: str, cfg) -> int:
    """Число входов версии (бустинги: группа или topk)."""
    kind = CELLS[cell][0]
    if kind == "xgb":
        return min(xcalc.n_inputs(gbm.t2cfg(cfg)), cfg.topk or 10 ** 6)
    return min(lfit.SIZE[cfg.cols], cfg.topk or 10 ** 6)
