"""LEST HJ1 (Ж-346 / Ж-347, 03.12.2026): лестница упрощения HAR-J h = 1 по критерию В2. Состав ступеней, допуск по условию HAR-J, меры сложности, пороги, пути, sha.

Карточка (до счёта): `docs/plany/lestnicy/HJ1/LESTNICA.md`, разд. 1.3, «Критерий выбора», 9, 10. Состав, пороги и порядок не двигаются после просмотра чисел.
Пороги В2 читаются из `upr8/spec.py` разбором `ast` (не копируются); цель и ворота — из `COVERAGE/TSELI_12.csv`. Допуск ступени — из её состава (окна d, w, m и скачок J), а не из ручной метки.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
CARD = ROOT / "docs/plany/lestnicy/HJ1/LESTNICA.md"
REZ = ROOT / "docs/plany/lestnicy/HJ1/rezultat"
OUT = ROOT / "data/regen/gl3v/LEST/HJ1"
U8_SPEC = G / "upr8/spec.py"
TSELI = ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv"
PFX, TEAM, CYCLE, H = "UPR12.HJ1", "LEST", "LEST-HJ1", 1
BASE_ID = "T1S5.h1.Z.K1E1"  # S13, опора и база В2 (`upr8/spec.py:35`)
BUFFER = 0.97  # буфер 3 % (Ж-341): ворота = 0,97 × цель
B3_YEAR, B3_TICKER = 3.6, 6.7  # справочный вариант В3 (карточка, разд. 3): на выбор не влияет
LAST_YEAR, DEV_END = 2025, "2021-12-31"
RE_DEV, RE_FULL = 3, 5  # переоценок: якоря 2017, 2019, 2021 (+ 2023, 2025 на full), k = 2
W_LEN = {"d": 1, "w": 5, "m": 22}
INF_WINDOW = 10 ** 6  # у EWMA окно не определено — после конечных окон (карточка, 1.2)


@dataclass(frozen=True)
class Step:
    n: int
    name: str
    groups: tuple  # группы одного наклона: каждая — компоненты, входящие суммой ("d", "w", "m") или "e" (ln EWMA)
    lam: float | None = None
    base: bool = False  # S13 K1E1: готовая опора, в лестнице расчёта не участвует как ступень

    @property
    def id(self) -> str:
        return BASE_ID if self.base else f"{PFX}.{self.name}"

    @property
    def wins(self) -> frozenset:
        return frozenset(c for g in self.groups for c in g if c in W_LEN)

    @property
    def flags(self) -> dict:
        """Компоненты HAR-J по составу ступени: окно «есть», если входит в регрессор (отдельным наклоном или суммой); EWMA — один ряд, окон нет; J у всех."""
        return {"d": "d" in self.wins, "w": "w" in self.wins, "m": "m" in self.wins, "J": True}

    @property
    def admitted(self) -> bool:
        return all(self.flags.values())

    @property
    def components(self) -> int:
        return len(self.wins) + int(any("e" in g for g in self.groups)) + 1  # окна RV (EWMA — один ряд) + скачок

    @property
    def params(self) -> int:
        return len(self.groups) + 1 + 1 + 1  # наклоны RV + γ(J) + свободный член + σ̂² (K1)

    @property
    def estimates(self) -> tuple:
        return self.params * RE_DEV, self.params * RE_FULL

    @property
    def window(self) -> int:
        return max((W_LEN[c] for c in self.wins), default=INF_WINDOW)

    @property
    def order_key(self) -> tuple:
        return (self.components, self.params, self.estimates[0], self.window)


STEPS = (
    Step(1, "DJ", (("d",),)), Step(2, "WJ", (("w",),)), Step(3, "MJ", (("m",),)),
    Step(4, "G80", (("e",),), 0.80), Step(5, "G94", (("e",),), 0.94),
    Step(6, "Dw1", (("d", "w"),)), Step(7, "Dm1", (("d", "m"),)), Step(8, "Wm1", (("w", "m"),)),
    Step(9, "DW", (("d",), ("w",))), Step(10, "DM", (("d",), ("m",))), Step(11, "WM", (("w",), ("m",))),
    Step(12, "E2", (("d", "w", "m"),)),
)
BASE = Step(13, "K1E1", (("d",), ("w", "m")), base=True)
ALL = STEPS + (BASE,)


def by_name(name: str) -> Step:
    return next(s for s in ALL if s.name == name)


def thresholds(path: Path = U8_SPEC) -> dict:
    """Пороги В2 из `upr8/spec.py` (разбор ast, код не исполняется): потеря, бумаги, годы, кризисное окно, ключ базы."""
    val: dict = {}
    for n in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(n, ast.Assign):
            continue
        t = n.targets[0]
        if isinstance(t, ast.Name) and t.id in ("LIM_PCT", "GATE_WINDOW", "CRISIS"):
            val[t.id] = ast.literal_eval(n.value)
        elif isinstance(t, ast.Tuple) and [e.id for e in t.elts] == ["MIN_TICKERS", "MIN_YEARS"]:
            val["MIN_TICKERS"], val["MIN_YEARS"] = ast.literal_eval(n.value)
    lo, hi = val["CRISIS"][val["GATE_WINDOW"]]
    return {"lim_pct": float(val["LIM_PCT"]), "min_tickers": int(val["MIN_TICKERS"]), "min_years": int(val["MIN_YEARS"]), "crisis": (lo, hi), "crisis_name": val["GATE_WINDOW"]}


def target(path: Path = TSELI) -> float:
    """Цель HAR-J h = 1 из `COVERAGE/TSELI_12.csv` (десятичная запятая)."""
    with open(path, newline="", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["Модель"] == "HAR-J" and r["h"] == "h=1")
    return float(row["Цель"].replace(",", "."))


def gate(tgt: float | None = None) -> float:
    """Ворота цели на full: М17 full ≤ 0,97 × цель (граница включительно)."""
    return round(BUFFER * (target() if tgt is None else tgt), 10)


# ---- sha -------------------------------------------------------------------------------------------------------------------------------------------------------------
CODE_FILES = ("spec.py", "calc.py", "b2.py", "reg.py")  # код расчёта; вывод таблиц (out.py, run.py) в хэш не входит — на числа не влияет
EXT = ("upr8/spec.py", "upr8/evalr.py", "upr11/harj.py", "t1s7/calc.py", "t1s3/s3_calc.py", "t1s5/calc.py", "t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1s2/s2_calc.py",
       "common/data.py", "common/wf.py", "common/m17.py", "common/m17_table.py", "common/m17_extra.py", "common/evalq.py", "common/reestr.py", "stat/core.py", "stat/series.py", "kal/evalu.py")


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


CARD_TAIL = "\n\n## 11. Критерий по Ж-348"  # раздел дописан 03.12 ПОСЛЕ просмотра результатов (отступление от В2); в sha карточки «до счёта» не входит


def card_sha() -> str:
    """sha карточки до счёта: текст до раздела 11 (Ж-348) + перевод строки; без раздела — как прежде sha всего файла (регистрация 03.12: 5159d720eea21f19)."""
    b = CARD.read_bytes()
    i = b.find(CARD_TAIL.encode("utf-8"))
    return hashlib.sha256(b if i < 0 else b[:i] + b"\n").hexdigest()


def inputs_sha() -> str:
    """sha входов расчёта: файл признаков диссертации и конфиг (как `t1.engine`), без чтения 2026 (хэш файла, не его значений)."""
    from models_v2.gl3v.common import data  # noqa: PLC0415
    parts = []
    for p in (data.FEATURES_DISS, data.CONFIG):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        parts.append(f"{p.name}:{h.hexdigest()}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def params_sha(s: Step) -> str:
    obj = {"id": s.id, "groups": s.groups, "lam": s.lam, "het": "pool", "sig": True, "jump": True, "k": 2, "h": H}
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def series_path(name: str, window: str) -> Path:
    return OUT / f"LEST.HJ1.{name}.{window}.parquet"  # окно в имени (класс № 223 а)
