"""Р2-U: перечень ячеек упрощения. Кандидаты объявлены до счёта full (docs/cikly/k2_n3.md, разд. 1; толкование (15)):
по одному кандидату на ячейку — вариант с наименьшим числом параметров, прошедший правило (10) на dev по записанным рядам."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "data/regen/gl3v"
OUT = R / "U"
DOCS = ROOT / "docs/otchety/gl3v/U"
CYCLE = "U"
SEEDS = (42, 43, 44)
HS = (1, 5, 22)
FULL_YEARS = tuple(range(2017, 2026))  # full 2017–2025 (толкование Ж-312 (3))
DEV_YEARS = tuple(range(2017, 2022))  # dev: ряды строятся на панели dev, t⁺ ≤ 31.12.2021
P_DEV = 0.05  # правило (10): на dev простая не хуже точной, если одностороннее p «точная лучше» ≥ 0,05
MAX_WORSE = 1.02  # правило (10): рекомендованная — простая, если её М17 full хуже точной не больше чем на 2 %


@dataclass(frozen=True)
class Cell:
    key: str
    label: str
    team: str  # T1 | T2
    h: int
    fam: str  # ключ целей Ж-312 в m17_table.TARGET
    uid: str  # id ряда full и строки реестра (T1U.* / T2U.*)
    precise_full: str  # итог цикла, ряд full
    precise_dev: str  # итог цикла, ряд dev (записан при выборе)
    simple_dev: str  # кандидат, ряд dev (записан при выборе)
    lower_dev: tuple = ()  # варианты с меньшим числом параметров, не прошедшие dev: показываются в отчёте


CELLS = (
    Cell("har_h1", "HAR-J, h = 1", "T1", 1, "HAR", "T1U.K6x0", "T1-FULL-FINAL", "T1-C2-B0", "T1-C2-K6x0", ("T1-C2-K1r",)),
    Cell("xgb_h5", "XGBoost, h = 5", "T2", 5, "XGB", "T2U.Kv.r2", "T2-FULL.r2", "T2-X4a.r2", "T2-K-v.r2"),
    Cell("xgb_h22", "XGBoost, h = 22", "T2", 22, "XGB", "T2U.Kv", "T2-FULL", "T2-X2a", "T2-K-v"),
)


def goal(cell: Cell) -> float:
    from models_v2.gl3v.common import m17_table
    return m17_table.TARGET[cell.fam][HS.index(cell.h)]


def is_new(id_: str) -> bool:
    return id_.startswith(("T1U.", "T2U."))


def paths(id_: str, h: int) -> list:
    """Файлы ряда: T1 — один, T2 — по зёрнам. Новые ряды — в data/regen/gl3v/U, прежние — в T1 | T2."""
    d = OUT if is_new(id_) else R / id_[:2]
    return [d / f"{id_}_h{h}.parquet"] if id_.startswith("T1") else [d / f"{id_}_h{h}_s{s}.parquet" for s in SEEDS]


def meta_path(id_: str, h: int) -> Path:
    return (OUT if is_new(id_) else R / id_[:2]) / f"{id_}_h{h}_meta.json"
