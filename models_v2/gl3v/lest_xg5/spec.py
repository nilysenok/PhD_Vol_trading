"""Лестница XG5 (XGBoost h = 5, критерий В2; карточка `docs/plany/lestnicy/XG5/LESTNICA.md`): состав ступеней, ключ сложности, пороги, пути, sha кода и карточки.

Пороги устойчивости В2 читаются из `upr8/spec.py` (`LIM_PCT`, `MIN_TICKERS`, `MIN_YEARS`, `CRISIS`, `GATE_WINDOW`), не копируются. Ворота цели = 0,97 × цель из `COVERAGE/TSELI_12.csv`
(строка XGBoost, h = 5). Пороги В3 (справочно, карточка разд. 4) — числа карточки. Закрытые модули только импортируются.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.upr8 import spec as U

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
CARD = ROOT / "docs/plany/lestnicy/XG5/LESTNICA.md"
REZ = ROOT / "docs/plany/lestnicy/XG5/rezultat"
OUT = ROOT / "data/regen/gl3v/LEST/XG5"
TSELI = ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv"
H, CELL, PFX, TEAM, CYCLE = 5, "XG5", "LAD.XG5", "LAD", "LAD.XG5"
K0, K1 = "К0", "К1"  # кириллическая К, как в карточке (разд. 6, 10)
VARIANTS = (K0, K1)
KL_OF = {K0: "KL0", K1: "KL1"}
SEEDS3 = (42, 43, 44)
DEV_YEARS, ADD_YEARS, LAST_YEAR = U.DEV_YEARS, U.ADD_YEARS, 2025  # 2026 не открывается
LIM_PCT, MIN_TICKERS, MIN_YEARS, CRISIS, GATE_WINDOW = U.LIM_PCT, U.MIN_TICKERS, U.MIN_YEARS, U.CRISIS, U.GATE_WINDOW
GATE_BUFFER = 0.97  # буфер 3 % к цели (Ж-341)
B3_FAIL_PCT, B3_MAX_TICKERS = 4.5, 3  # справочный В3 (карточка, разд. 4): провал > 4,5 %; 0 годов, не более 3 бумаг из 17; кризис не провал
JUMP = "jump"
JUMP_FAMILY = ("jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22")  # «компонента скачков» у бустинга: любой вход семейства jump* (толкование расчётчика, раскрыто в отчёте)


@dataclass(frozen=True)
class Step:
    """Ступень: id, входы, число деревьев (ES-потолок `cap` или `fixed` без ES), зёрна, период переобучения (лет), контроль (без скачка), существующий ряд (I4, I5)."""
    id: str
    cols: tuple
    cap: int
    fixed: int | None
    seeds: tuple
    refit: int
    existing: bool = False

    @property
    def has_jump(self) -> bool:
        return any(c in JUMP_FAMILY for c in self.cols)


F4 = ("rv_d0", "rv_w0", "rv_m0", JUMP)
STEPS = {
    "XL1": Step("XL1", ("rv_w0",), 200, None, (42,), 2),
    "XL2": Step("XL2", ("rv_d0", "rv_w0", "rv_m0"), 200, None, (42,), 2),
    "XL3": Step("XL3", F4, 100, 100, (42,), 2),
    "XL4": Step("XL4", F4, 200, None, (42,), 2),
    "XL5": Step("XL5", F4, 200, None, SEEDS3, 2),
    "XL6": Step("XL6", F4, 200, None, SEEDS3, 1),
    "I4": Step("I4", F4, 200, None, SEEDS3, 1, True),  # 4 входа по total_gain; состав проверяется по мета ряда (скачок на каждом якоре)
    "I5": Step("I5", F4 + ("<5-й по total_gain>",), 200, None, SEEDS3, 1, True),
}
UPR8_ID = {"I4": "UPR8.XG5.I4", "I5": "UPR8.XG5.I5"}
ORDER_CARD = ["XL3", "XL4", "XL5", "XL6", "I4", "I5"]  # допущенные к выбору (со скачком), снизу вверх; XL1, XL2 — контроль без скачка


def key(step: Step, kappa: int) -> tuple:
    """Ключ сложности карточки (n, L, E, период, κ); меньше — проще. L = 2 × число деревьев (потолок); E = якорей dev × зёрна × обучений на якорь;
    период — реже проще (поэтому −refit); обучений на якорь: 1 (у I4, I5 — 2: отбор входов и итоговая)."""
    anchors = len({U.DEV_YEARS[0] + (y - U.DEV_YEARS[0]) // step.refit * step.refit for y in U.DEV_YEARS})
    per = 2 if step.existing else 1
    return (len(step.cols), 2 * (step.fixed or step.cap), anchors * len(step.seeds) * per, -step.refit, kappa)


def ladder() -> list:
    """Варианты (шаг, К0/К1) допущенных ступеней по ключу карточки, снизу вверх; XL1, XL2 (без скачка) — контроль, в список не входят."""
    items = [(s, v) for s in ORDER_CARD for v in VARIANTS]
    return sorted(items, key=lambda sv: key(STEPS[sv[0]], VARIANTS.index(sv[1])))


def rid(step: str, variant: str) -> str:
    return f"{PFX}.{step}.{variant}"


def reg_ids() -> list:
    """14 id регистрации: XL1…XL6 × К0/К1 и К0 у I4, I5."""
    return [rid(s, v) for s in ("XL1", "XL2", "XL3", "XL4", "XL5", "XL6") for v in VARIANTS] + [rid("I4", K0), rid("I5", K0)]


def series_path(step: str, stage: str, seed: int) -> Path:
    return OUT / f"LEST.XG5.{step}_{stage}_s{seed}.parquet"


def target() -> float:
    """Цель XGBoost h = 5 из `COVERAGE/TSELI_12.csv` (десятичная запятая)."""
    with open(TSELI, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Модель"] == "XGBoost" and r["h"] == f"h={H}":
                return float(r["Цель"].replace(",", "."))
    raise LookupError("нет строки XGBoost h=5 в TSELI_12.csv")


def gate() -> float:
    return round(GATE_BUFFER * target(), 6)


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


CODE_FILES = ("spec.py", "series.py", "decide.py", "frames.py")
EXT = ("upr8/evalr.py", "upr8/spec.py", "t2s5/calc.py", "t2/steps.py", "t2/ctx.py", "t2s4/sel.py", "kal/calc.py", "kal/pit.py", "common/m17.py", "common/m17_table.py", "common/evalq.py",
       "common/m17_extra.py", "stat/core.py", "stat/series.py", "common/data.py")


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256()
    for n in CODE_FILES:
        h.update(f"{n}:".encode() + (d / n).read_bytes())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()
