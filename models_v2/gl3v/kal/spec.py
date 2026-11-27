"""Ячейки калибровки (модель × h): ряд, признак «поправка уже включена», допустимые варианты — таблица раздела 2 `KAL/PROTOKOL_KAL.md`."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KAL_DOC = ROOT / "docs/otchety/gl3v/KAL"
KAL_DATA = ROOT / "data/regen/gl3v/KAL"
PROTOCOL = KAL_DOC / "PROTOKOL_KAL.md"
PROTOCOL2 = KAL_DOC / "PROTOKOL_KAL2.md"
ORDER = ("KL1", "KL2", "KL3", "KL5", "KL4", "KL6", "KL6b")  # простое → сложное (раздел 1 протокола; КЛ6b — `PROTOKOL_KAL2.md`)
LN_ONLY = ("KL1", "KL2")  # только для exp(ln-прогноза МНК/MSE) без поправки
ALL6 = ("KL1", "KL2", "KL3", "KL4", "KL5", "KL6", "KL6b")
NO5 = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")
MULT = ("KL3", "KL4", "KL6", "KL6b")


DEV_ONLY = ("HYB",)  # ряд гибрида T4 существует только на dev (до 2021): окна full нет


class AlreadyCalibrated(Exception):
    """Поправка уже включена в исходный прогноз или ряд уже калиброван: повторно не применяется."""


@dataclass(frozen=True)
class Cell:
    model: str
    label: str
    h: int
    key: str  # ключ ряда в `common/m17_series.py`
    included: bool  # поправка уже в исходном прогнозе
    variants: tuple
    pool_hs: tuple = ()  # горизонты, рядом с которыми существует ряд (для КЛ5)


def _cells() -> list:
    c = []
    for h in (1, 5, 22):
        c += [Cell("HARJ", "HAR-J FINAL", h, "t1_final", False, ALL6, (1, 5, 22)),
              Cell("XGB", "XGBoost T2 FULL", h, "t2", False, ALL6, (1, 5, 22)),
              Cell("GJR", "GJR-GARCH основной", h, "gjrz", False, ("KL3", "KL4", "KL5", "KL6", "KL6b"), (1, 5, 22)),
              Cell("LSTM", "LSTM", h, "lstm", False, ALL6, (1, 5, 22)),
              Cell("GRU", "GRU", h, "gru", False, ALL6, (1, 5, 22)),
              Cell("HYB", "Гибрид T4 (dev)", h, "t4_f", h != 22, NO5 if h == 22 else ())]  # h22: ряд = HAR-J FINAL h22, L1 не применялся; КЛ5 нет (ряды h1, h5 гибрида уже с L1)
    c += [Cell("HARC", "HAR-C", 5, "T1-C3-HARC-F", False, NO5),
          Cell("HARU", "HAR-J простая", 1, "T1U.K6x0", False, NO5),
          Cell("XGBE", "XGBoost ансамбль зёрен", 1, "T2-C3-ENS.full", False, NO5),
          Cell("XGBU", "XGBoost простая", 5, "T2U.Kv.r2", False, NO5),
          Cell("XGBU", "XGBoost простая", 22, "T2U.Kv", False, NO5),
          Cell("LGB", "LightGBM T3 FULL", 1, "t3", True, ()),
          Cell("LGB", "LightGBM T3 FULL", 5, "t3", False, NO5),
          Cell("LGB", "LightGBM T3 FULL", 22, "t3", False, MULT),
          Cell("LGBF3", "LightGBM цикла 3 (F3)", 22, "T3c3.F3", False, MULT)]
    return c


CELLS = _cells()


def cells_of(model: str) -> list:
    return [c for c in CELLS if c.model == model]


def models() -> list:
    return list(dict.fromkeys(c.model for c in CELLS))


def cell(model: str, h: int) -> Cell:
    return next(c for c in CELLS if c.model == model and c.h == h)


def reg_pairs() -> list:
    """Пары (id, h) для регистрации: id = KAL.<модель>.<вариант>."""
    return [(f"KAL.{c.model}.{v}", c.h) for c in CELLS for v in c.variants]


def is_new(model: str, variant: str) -> bool:
    """Пара добавлена листом Р3-KAL2 (`PROTOKOL_KAL2.md`): КЛ6b или варианты гибрида h22."""
    return variant == "KL6b" or model == "HYB"


def reg_pairs_v2() -> list:
    """Пары регистрации Р3-KAL2."""
    return [p for p in reg_pairs() if is_new(*p[0].split(".")[1:])]


def reg_pairs_v1() -> list:
    """120 пар регистрации Р3-КАЛ (`PROTOKOL_KAL.md`)."""
    new = set(reg_pairs_v2())
    return [p for p in reg_pairs() if p not in new]


def files_sha(names: list | None = None) -> str:
    """sha256 кода пакета `kal` (все .py, кроме тестов)."""
    d = Path(__file__).parent
    paths = sorted(p for p in d.glob("*.py") if names is None or p.name in names)
    return hashlib.sha256("".join(f"{p.name}:{p.read_bytes().hex()}" for p in paths).encode()).hexdigest()


def protocol_sha() -> str:
    return hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()


def protocol2_sha() -> str:
    return hashlib.sha256(PROTOCOL2.read_bytes()).hexdigest()
