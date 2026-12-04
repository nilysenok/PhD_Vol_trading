"""HARJ-K2: лестница HAR-J снизу, круг 2 (карточка `docs/plany/harj/LESTNICA_KRUG2.md`, записана и закоммичена до счёта). Состав ступеней, цели и коридоры, ожидания карточки, пути, sha.
Состав ступеней — те же, что в круге 1 (`harj_h1.spec`, `harj_h5.spec`: форма, калибровка, свободный член, k, w + m), ступень 6 не пересчитывается. Закрытые пакеты `harj_h1`, `harj_h5`, `harj22` только импортируются."""
from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.harj_h1 import spec as S1
from models_v2.gl3v.harj_h5 import spec as S5
from models_v2.gl3v.t1s5 import calc as C5

ROOT = S1.ROOT
PKG = Path(__file__).parent
CARD = ROOT / "docs/plany/harj/LESTNICA_KRUG2.md"
CARD1 = S1.CARD
DOCS = ROOT / "docs/plany/harj/K2"
OUT = ROOT / "data/regen/gl3v/HARJ/K2"
REGISTRY = None  # None — боевой реестр этой копии; тесты подменяют путь
TEAM, CYCLE, PFX = "HARJ", "LS2-K2", "LS2"
LAST_DATE = "2025-12-31"
HORIZONS = (1, 5)
GOAL = {1: 0.480, 5: 0.740}
CORRIDOR = {1: (0.456, 0.480), 5: (0.703, 0.740)}
GOAL_2019 = {1: 0.297, 5: 0.413}
DEV_YEARS, FULL_YEARS = S1.DEV_YEARS, S1.FULL_YEARS
TOL_REPRO = 1e-9
FORM_RU = {"lvl": "уровни", "sqrt": "корень", "ln": "ln"}
KAL_RU = {"none": "нет", "sig": "σ̂²/2", "KL1": "КЛ1"}
ORDER = ("1a", "1b", "1v", "2", "3", "4", "5")


@dataclass(frozen=True)
class St:
    h: int
    n: str
    form: str  # lvl | sqrt | ln
    kal: str  # none | sig | KL1
    svob: str  # pool | fe
    k: int
    wm: int
    param: int

    @property
    def id(self) -> str:
        return f"{PFX}.H{self.h}.{self.n}"

    @property
    def name(self) -> str:
        return f"H{self.h}-{self.n}"

    @property
    def rv(self) -> str:
        return "d_wm" if self.wm else "dwm"

    @property
    def sig(self) -> bool:
        return self.kal == "sig"

    @property
    def fields(self) -> tuple:
        return (self.form, self.kal, self.svob, self.k, 1, self.wm)

    def anchors(self, window: str) -> int:
        years = DEV_YEARS if window == "dev" else FULL_YEARS
        return len({C5.anchor(y, self.k) for y in years})

    def estimates(self, window: str) -> int:
        return self.param * self.anchors(window)


def _h1() -> list:
    return [St(1, s.n, s.form, s.kal, s.svob, s.k, s.wm, s.param) for s in S1.STEPS if s.n in ORDER]


def _h5() -> list:
    return [St(5, s.n, s.forma, s.kal, s.svob, s.k, s.wm, s.param) for s in S5.LADDER if s.n in ORDER]


STEPS = {1: tuple(_h1()), 5: tuple(_h5())}
ALL = STEPS[1] + STEPS[5]
BY_ID = {s.id: s for s in ALL}


def by(h: int, n: str) -> St:
    return next(s for s in STEPS[h] if s.n == n)


# Ожидания карточки круга 2 (разд. 5, до счёта): («точка», x, допуск) — «≈ x»: допуск — полуединица последнего напечатанного знака; («оценка», a, b) — интервал, границы включены.
_E1 = {"1a": ("точка", 0.429, 0.0005, "≈ 0,429 (видено)"), "1b": ("точка", 0.397, 0.0005, "≈ 0,397 (видено)"), "1v": ("точка", 0.4235, 0.00005, "≈ 0,4235 (видено)"),
       "2": ("оценка", 0.374, 0.378, "оценка 0,374–0,378")}
_E1.update({n: ("оценка", 0.372, 0.379, "оценка 0,372–0,379") for n in ("3", "4", "5")})
_E5 = {"1a": ("оценка", 0.70, 0.85, "оценка 0,70–0,85"), "1b": ("оценка", 0.66, 0.76, "оценка 0,66–0,76"), "1v": ("оценка", 0.745, 0.760, "оценка 0,745–0,760"),
       "2": ("оценка", 0.628, 0.636, "оценка 0,628–0,636")}
_E5.update({n: ("оценка", 0.630, 0.645, "оценка 0,630–0,645") for n in ("3", "4", "5")})
EXPECT = {1: _E1, 5: _E5}


def expectation(st: St) -> str:
    return EXPECT[st.h][st.n][3]


def expectation_hit(st: St, q: float) -> bool:
    kind, a, b, _ = EXPECT[st.h][st.n]
    return abs(q - a) <= b + 1e-12 if kind == "точка" else a <= q <= b


def series_path(h: int, n: str, window: str) -> Path:
    return OUT / f"LS2.h{h}.{n}.{window}.parquet"


def circle1_path(st: St, window: str) -> Path:
    """Ряд круга 1 (`data/regen/gl3v/HARJ/H1|H5/`): только чтение."""
    return S1.series_path(st.n, window) if st.h == 1 else S5.series_path(S5.BY_N[st.n], window)


def code_files() -> list:
    return [PKG / n for n in ("spec.py", "defect.py", "core.py", "walk.py")]


def code_sha() -> str:
    """Счётный код круга 2 (спецификации, правило дефекта, движок, обход) + sha кода кругов 1 (h1, h5), которые он импортирует. run, reg и out в хэш не входят (порядок и таблицы, не счёт)."""
    h = hashlib.sha256((S1.code_sha() + S5.code_sha()).encode())
    for p in code_files():
        h.update(p.name.encode() + b":" + p.read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


@functools.lru_cache(maxsize=1)
def inputs_sha() -> str:
    """Входы: панель и конфигурация (`engine.data_sha`) + ряды круга 1 (контроль воспроизведения)."""
    h = hashlib.sha256(S1.inputs_sha().encode())
    for st in ALL:
        for w in ("dev", "full"):
            h.update(circle1_path(st, w).name.encode() + hashlib.sha256(circle1_path(st, w).read_bytes()).digest())
    return h.hexdigest()


def params_sha(st: St) -> str:
    import json  # noqa: PLC0415

    return hashlib.sha256(json.dumps({"id": st.id, "h": st.h, "fields": list(st.fields), "param": st.param, "exclusion": "defect pairs, train only"}, sort_keys=True).encode()).hexdigest()
