"""HARJ-K3: лестница HAR-J по каждому тикеру, круг 3 (карточка `docs/plany/harj/LESTNICA_KRUG3.md`, записана и закоммичена до счёта). Состав ступеней, цели и коридоры, пути, sha.
Закрытые пакеты (`harj_h1`, `harj_h5`, `harj_k2`, `t1` …) только импортируются, не правятся."""
from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.common import data

ROOT = Path(__file__).resolve().parents[3]
TICKERS = data.TICKERS
PKG = Path(__file__).parent
CARD = ROOT / "docs/plany/harj/LESTNICA_KRUG3.md"
DOCS = ROOT / "docs/plany/harj/K3"
OUT = ROOT / "data/regen/gl3v/HARJ/K3"
REGISTRY = None  # None — боевой реестр этой копии; тесты подменяют путь
TEAM, CYCLE, PFX, ATTEMPT = "HARJ", "K3", "K3", 3
LAST_DATE = "2025-12-31"
HORIZONS = (1, 5, 22)
DEV_YEARS, FULL_YEARS = tuple(range(2017, 2022)), tuple(range(2017, 2026))
TARGET = {1: 0.480, 5: 0.740, 22: 0.900}
CORRIDOR = {1: (0.456, 0.504), 5: (0.703, 0.777), 22: (0.855, 0.945)}  # ±5 % цели (толкование дирижёра п. 1), границы включаются
GOAL_2019 = {1: 0.297, 5: 0.413, 22: 0.456}
N_MIN = 250  # обучающих пар на (бумагу, якорь)
EPS = 1e-10
PRIOR_VIEWS = {"круг 1": 16, "круг 2": 14}  # просмотры full кругов 1–2 (8+8 пар и 14 пар) — по заданию круга 3


@dataclass(frozen=True)
class St:
    n: str  # S1 S2 S3k S3u S3k1 S3u1 S4-2 S4-3 S4-4 S5 L1 L2 L3 K0
    what: str  # что изменено против S1
    form: str = "ln"  # ln | sqrt | lvl
    nj: int = 5  # переменных скачков: 5 | 1 | 0
    jlvl: bool = False  # L3: скачки в уровнях внутри ln-регрессии
    nov: bool = False  # S5: непересекающиеся окна
    window: int | None = None  # S4: скользящее окно, лет
    closed: bool = False  # L2: все закрытые пары (t⁺ ≤ 31.12.(Y−1))
    mean: bool = False  # L1: цель обучения — средняя RV [t+1, t+h]
    cand: bool = True  # кандидат (K0 — контроль, только dev)

    @property
    def id(self) -> str:
        return f"{PFX}.{self.n}"

    @property
    def param(self) -> int:
        return 4 + self.nj

    @property
    def win_rows(self) -> int:
        """Строки окна регрессоров, которые задевает дефектный день: t−22…t при пяти скачках (лаг 22), иначе t−21…t."""
        return 23 if self.nj == 5 else 22

    def anchors(self, window: str) -> int:
        return len(DEV_YEARS if window == "dev" else FULL_YEARS)

    def estimates(self, window: str) -> int:
        return self.param * 17 * self.anchors(window)  # коэффициентов оценено: параметров × 17 бумаг × якорей

    @property
    def fields(self) -> tuple:
        return (self.form, self.nj, self.jlvl, self.nov, self.window, self.closed, self.mean)


STEPS = (
    St("S1", "формула 2.6 по тикерам"),
    St("S2", "скачков 5 → 1", nj=1),
    St("S3k", "форма ln → корень", form="sqrt"),
    St("S3u", "форма ln → уровни", form="lvl"),
    St("S3k1", "корень и 1 скачок", form="sqrt", nj=1),
    St("S3u1", "уровни и 1 скачок", form="lvl", nj=1),
    St("S4-2", "окно → скользящее 2 года", window=2),
    St("S4-3", "окно → 3 года", window=3),
    St("S4-4", "окно → 4 года", window=4),
    St("S5", "непересекающиеся окна", nov=True),
    St("L1", "цель → средняя RV [t+1, t+h]", mean=True),
    St("L2", "обучение → все закрытые пары", closed=True),
    St("L3", "скачки в уровнях (буквально γ′J_t)", jlvl=True),
    St("K0", "контроль без скачков (dev)", nj=0, cand=False),
)
CANDS = tuple(s for s in STEPS if s.cand)
BY_N = {s.n: s for s in STEPS}
PAIRS = tuple((s, h) for s in CANDS for h in HORIZONS) + tuple((BY_N["K0"], h) for h in HORIZONS)


def series_path(st: St, h: int, window: str) -> Path:
    return OUT / f"{st.id}.h{h}.{window}.parquet"


def info_path(st: St, h: int, window: str) -> Path:
    return OUT / f"{st.id}.h{h}.{window}.info.json"


def code_files() -> list:
    return [PKG / n for n in ("k3_spec.py", "k3_dvizhok.py", "k3_vybor.py")]


def code_sha() -> str:
    """Счётный код: спецификации, движок, правило выбора (команды, регистрация и таблицы в хэш не входят — порядок и вывод, не счёт)."""
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.name.encode() + b":" + p.read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def params_sha(st: St, h: int) -> str:
    return hashlib.sha256(json.dumps({"id": st.id, "h": h, "fields": list(st.fields), "per_ticker": True, "n_min": N_MIN}, sort_keys=True).encode()).hexdigest()


@functools.lru_cache(maxsize=1)
def inputs_sha() -> str:
    from models_v2.gl3v.t1 import engine  # noqa: PLC0415

    return engine.data_sha()
