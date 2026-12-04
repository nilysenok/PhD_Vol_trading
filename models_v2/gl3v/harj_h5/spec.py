"""HARJ H5: лестница HAR-J снизу, h = 5. Состав ступеней читается из машиночитаемого приложения карточки (`docs/plany/harj/LESTNICA_SNIZU.md`, блок `csv lestnica`),
карточка записана и закоммичена до счёта (`8314e2ffc`) и не меняется. Здесь — пути, цели, sha карточки, кода и входов. Закрытые модули импортируются, не правятся.
Окна: dev — t⁺ ≤ 31.12.2021; full — даты прогноза 2017–2025 (определение проекта); выборка 2026 не открывается."""
from __future__ import annotations

import functools
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.upr11 import harj as H11, spec as S11

ROOT = S11.ROOT
PKG = Path(__file__).parent
CARD = ROOT / "docs/plany/harj/LESTNICA_SNIZU.md"
DOCS = ROOT / "docs/plany/harj/H5"
OUT = ROOT / "data/regen/gl3v/HARJ/H5"
R = ROOT / "data/regen/gl3v"
FIX_H5 = ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json"
T2019_CSV = ROOT / "docs/otchety/gl3v/TAB/T2019/T2019.csv"
REGISTRY = None  # None — боевой реестр этой копии (`reestr.REESTR`); тесты подменяют путь
H, TEAM, CYCLE, PFX = 5, "HARJ", "HARJ-LEST-H5", "LS.H5"
LAST_DATE = "2025-12-31"
TARGET = 0.740  # цель М17 full h5 (блок 1 владельца); ворота — включительно
CORRIDOR = (0.703, 0.740)
GOAL_2019 = 0.413
DEV_YEARS, FULL_YEARS = S11.DEV_YEARS, S11.FULL_YEARS
EXACT_ID = "T1c10.E1"  # ступень 6: готовый ряд точной версии, не пересчитывается
EXACT_FILES = {"dev_raw": R / "T1/T1c10.E1.KL0.dev.h5.parquet", "dev": R / "T1/T1c10.E1.KL1.dev.h5.parquet", "full": R / "T1/T1c10.E1.KL1.full.h5.parquet"}
TOL_SERIES = 1e-9

NAME = {"1a": "H5-1а уровни", "1b": "H5-1б корень", "1v": "H5-1в ln", "2": "H5-2 + σ̂²/2", "3": "H5-3 уровень по бумагам", "4": "H5-4 общий наклон w+m", "5": "H5-5 КЛ1 вместо σ̂²/2",
        "6": "H5-6 = точная (k = 1)"}
FORMULA = {"1a": "RV_{t+5} = α + β·(RV^d, RV^w, RV^m) + γJ, F = ŷ, фильтр", "1b": "√RV_{t+5} = α + β·√(…) + γ√J, F = ŷ², фильтр",
           "1v": "ln RV_{t+5} = α + β_d d + β_w w + β_m m + γ ln J, F = exp(ŷ)", "2": "F = exp(ŷ + σ̂²/2), общий α", "3": "α → α_i (17 бумаг), σ̂² с p = 4 + 17",
           "4": "регрессор ln RV^w + ln RV^m общий (d, w + m, J)", "5": "F = c_d · exp(ŷ), КЛ1 вместо σ̂²/2", "6": "T1c10.E1 + КЛ1, k = 1"}
FORMA_RU = {"lvl": "уровни", "sqrt": "корень", "ln": "ln"}
KAL_RU = {"none": "нет", "sig": "σ̂²/2", "KL1": "КЛ1"}
HEAD = ("lest", "n", "forma", "kal", "svob", "k", "skachki", "wm", "param", "ozhid")


@dataclass(frozen=True)
class Step:
    n: str
    forma: str  # lvl | sqrt | ln
    kal: str  # none | sig | KL1
    svob: str  # pool | fe
    k: int
    skachki: int
    wm: int
    param: int
    ozhid: str

    @property
    def rid(self) -> str:
        return EXACT_ID if self.ready else f"{PFX}.{self.n}"

    @property
    def ready(self) -> bool:
        return self.n == "6"

    @property
    def name(self) -> str:
        return NAME[self.n]

    @property
    def sig(self) -> bool:
        return self.kal == "sig"

    @property
    def fields(self) -> tuple:
        return (self.forma, self.kal, self.svob, self.k, self.skachki, self.wm)


def parse_card(text: str) -> list:
    """Лестница h5 из блока `csv lestnica` приложения карточки (единственный источник состава ступеней)."""
    m = re.search(r"```csv lestnica\n(.*?)```", text, re.S)
    if not m:
        raise SystemExit("в карточке нет блока `csv lestnica`")
    lines = [ln for ln in m.group(1).splitlines() if ln.strip()]
    if tuple(lines[0].split(";")) != HEAD:
        raise SystemExit("шапка блока `csv lestnica` не совпала")
    out = []
    for ln in lines[1:]:
        v = dict(zip(HEAD, ln.split(";")))
        if v["lest"] == "h5":
            out.append(Step(v["n"], v["forma"], v["kal"], v["svob"], int(v["k"]), int(v["skachki"]), int(v["wm"]), int(v["param"]), v["ozhid"]))
    return out


def ladder() -> tuple:
    return tuple(parse_card(CARD.read_text(encoding="utf-8")))


LADDER = ladder()
BY_N = {s.n: s for s in LADDER}
TO_COUNT = tuple(s for s in LADDER if not s.ready)  # ступени «считать»: 1а…5 (7 пар в реестр)


def anchors(st: Step, window: str) -> int:
    return len(H11.anchors_in(st.k, DEV_YEARS if window == "dev" else FULL_YEARS))


def estimates(st: Step, window: str) -> int:
    return st.param * anchors(st, window)


def expectation(st: Step) -> tuple:
    """(нижняя, верхняя границы ожидания карточки, вид): «оценка a–b» — интервал, «записано x» — точка."""
    nums = [float(x.replace(",", ".")) for x in re.findall(r"\d,\d+", st.ozhid)]
    return (nums[0], nums[-1], "оценка" if st.ozhid.startswith("оценка") else "записано")


def in_expectation(st: Step, q: float) -> bool:
    lo, hi, kind = expectation(st)
    return abs(q - lo) <= 5e-7 if kind == "записано" else lo <= q <= hi


def code_sha() -> str:
    """sha кода: файлы пакета + закрытый код листов UPR8/UPR11 и их внешние модули (`S11.code_sha`), которые пакет импортирует."""
    h = hashlib.sha256(S11.code_sha().encode())
    for p in sorted(PKG.glob("*.py")):
        h.update(f"{p.name}:".encode() + p.read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def input_files() -> list:
    from models_v2.gl3v.common import data  # noqa: PLC0415
    ctrl = [R / "LEST/HJ5/UPR12.HJ5.L2.dev.parquet", R / "LEST/HJ5/UPR12.HJ5.L2.full.parquet", R / "UPR11/UPR11.HJ5.S1.dev.parquet", R / "UPR11/UPR11.HJ5.S1.full.parquet",
            R / "T1/T1c10.K1.KL0.dev.h5.parquet"]
    return [FIX_H5, data.FEATURES_DISS, *EXACT_FILES.values(), *ctrl]


@functools.lru_cache(maxsize=1)
def inputs_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(input_files(), key=str):
        h.update(p.name.encode())
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()


def sha_all() -> dict:
    return {"code": code_sha(), "card": card_sha(), "inputs": inputs_sha()}


def series_path(st: Step, window: str) -> Path:
    return OUT / f"HARJ.H5.{st.n}.{window}.parquet"
