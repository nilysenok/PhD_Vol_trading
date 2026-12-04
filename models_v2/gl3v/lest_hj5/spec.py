"""LEST HJ5 (Ж-346, Ж-347): лестница упрощения HAR-J h = 5 по критерию В2. Состав ступеней, порядок, пороги, пути, sha карточки, кода и входов.

Карточка — `docs/plany/lestnicy/HJ5/LESTNICA.md` (раздел «Критерий выбора», §2.3, §11, §12); пороги читаются из `upr8/spec.py` (`LIM_PCT`, `MIN_TICKERS`, `MIN_YEARS`, `GATE_WINDOW`, `CRISIS`),
цель — из `upr11/spec.py` (`TARGET`, 0,740 = `COVERAGE/TSELI_12.csv`), не копируются. Закрытые модули импортируются, не правятся.
Окна: dev — t⁺ ≤ 31.12.2021; full — даты 2017–2025; выборка 2026 не открывается (`LAST_DATE`)."""
from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from models_v2.gl3v.upr8 import spec as S8
from models_v2.gl3v.upr8.harj import HSpec
from models_v2.gl3v.upr11 import harj as H11, spec as S11

ROOT = S11.ROOT
G = ROOT / "models_v2/gl3v"
PKG = Path(__file__).parent
CARD = ROOT / "docs/plany/lestnicy/HJ5/LESTNICA.md"
RESULT = ROOT / "docs/plany/lestnicy/HJ5/rezultat"
OUT = ROOT / "data/regen/gl3v/LEST/HJ5"
REGISTRY = None  # None — боевой реестр этой копии (`reestr.REESTR`); тесты подменяют путь
H, CELL, TEAM, CYCLE, PFX = 5, "HJ5", "LEST", "LEST-HJ5", "UPR12.HJ5"
LAST_DATE = "2025-12-31"  # окно full кончается здесь; строка с датой позже — отказ
TARGET = S11.TARGET[CELL]
BUFFER = 0.03  # буфер 3 % (Ж-341)
GATE = round((1.0 - BUFFER) * TARGET, 4)  # 0,7178 включительно
LIM_PCT, MIN_TICKERS, MIN_YEARS, GATE_WINDOW = S8.LIM_PCT, S8.MIN_TICKERS, S8.MIN_YEARS, S8.GATE_WINDOW
B3_LIM_PCT = 3.0  # справочный В3: допуск потери против точной E1 (пороги назначены после просмотра, §3.4)
DEV_YEARS, FULL_YEARS = S11.DEV_YEARS, S11.FULL_YEARS
BASE_DEV = S8.BASE[CELL]  # E2P6 (HSpec: sum, grp 6, k = 1)
CAND_SRC = {"DJ": "11", "DW": "11", "P1": "11", "P3": "11", "P4": "11", "R2": "11", "S1": "11", "N2": "8", "P5": "8"}
NEW = {  # новые ступени UPR12: общий свободный член, КЛ0, k = 2; L2 — σ̂²/2 внутри (карточка §2.2–2.3)
    "L0a": HSpec(5, "d", "pool", 0, False, "lnJ", True, 2),
    "L0b": HSpec(5, "sum_dw", "pool", 0, False, "lnJ", True, 2),
    "L1": HSpec(5, "sum", "pool", 0, False, "lnJ", True, 2),
    "L2": HSpec(5, "sum", "pool", 0, True, "lnJ", True, 2),
    "L3": HSpec(5, "d_wm", "pool", 0, False, "lnJ", True, 2)}
E1_SPEC = HSpec(5, "d_wm", "fe", 0, False, "lnJ", True, 1)  # точная: d, w + m общий, ln J, свободные члены по бумагам (T1/C10/CARD.md §7)


@dataclass(frozen=True)
class Step:
    n: int
    name: str
    rid: str
    kind: str  # new | rec | k0 | base | exact
    raw: str  # группа сырого ряда (имя «родителя» без КЛ)
    kl: str  # КЛ ступени по карточке (KL0 у новых и `.0`)


def _s(n, name, kind, raw=None, kl="KL0", rid=None):
    pre = {"new": f"{PFX}.", "k0": f"{PFX}."}.get(kind)
    rid = rid or (f"{pre}{name}" if pre else None)
    return Step(n, name, rid, kind, raw or name, kl)


LADDER = (  # порядок основного прочтения, карточка §2.3 (24 строки)
    _s(1, "L0a", "new"), _s(2, "DJ", "rec", rid="UPR11.HJ5.DJ"), _s(3, "L0b", "new"), _s(4, "DW", "rec", rid="UPR11.HJ5.DW"),
    _s(5, "N2k0", "k0", "N2"), _s(6, "N2", "rec", kl="KL1", rid="UPR8.HJ5.N2"), _s(7, "L1", "new"), _s(8, "P1k0", "k0", "P1"),
    _s(9, "L2", "new"), _s(10, "L3", "new"), _s(11, "P1", "rec", kl="KL1", rid="UPR11.HJ5.P1"), _s(12, "S1", "rec", rid="UPR11.HJ5.S1"),
    _s(13, "P3k0", "k0", "P3"), _s(14, "P3", "rec", kl="KL1", rid="UPR11.HJ5.P3"), _s(15, "P4k0", "k0", "P4"), _s(16, "P4", "rec", kl="KL1", rid="UPR11.HJ5.P4"),
    _s(17, "P5k0", "k0", "P5"), _s(18, "R2k0", "k0", "R2"), _s(19, "E2P6k0", "k0", "E2P6"), _s(20, "P5", "rec", kl="KL1", rid="UPR8.HJ5.P5"),
    _s(21, "R2", "rec", kl="KL2", rid="UPR11.HJ5.R2"), _s(22, "E2P6", "base", kl="KL1", rid="T1S7.h5.Z.E2P6"),
    _s(23, "E1k0", "k0", "E1"), _s(24, "E1", "exact", kl="KL1", rid="T1c10.E1"))
BY_NAME = {s.name: s for s in LADDER}
NEW_IDS = tuple(s for s in LADDER if s.kind in ("new", "k0"))  # 5 новых + 8 вариантов `.0` = 13 регистраций


def cfg_of(raw: str) -> HSpec:
    """Спецификация группы сырого ряда: новые — `NEW`, записанные — из закрытых `upr11/spec.py` / `upr8/spec.py`, база и точная — их HSpec."""
    if raw in NEW:
        return NEW[raw]
    if raw == "E2P6":
        return BASE_DEV
    if raw == "E1":
        return E1_SPEC
    return S11.cfg_of(CELL, [raw]) if CAND_SRC[raw] == "11" else S8.cfg_of(CELL, raw)


def members(cfg: HSpec) -> frozenset:
    """Члены модели из кода (`NAMES[rv]` + скачок): «компонента = член модели» (карточка §2.1, решение дирижёра класса B)."""
    out = {x for nm in H11.NAMES[cfg.rv] for x in nm.split("+")}
    return frozenset(out | ({"J"} if cfg.jump else set()))


def admitted(cfg: HSpec) -> bool:
    """Условие HAR-J (Ж-347): дневная, недельная, месячная компоненты и скачок — все четыре члена модели."""
    return members(cfg) >= {"d", "w", "m", "J"}


def complexity(st: Step) -> dict:
    cfg, kl = cfg_of(st.raw), st.kl
    c = S11.complexity(cfg, kl)
    return {"params": c["params"], "estimates": c["estimates"], "reest": c["reest"], "window": c["window"], "k": cfg.k}


def code_sha() -> str:
    """sha кода: файлы пакета + закрытый код листов UPR8/UPR11 (`S11.code_sha`), который пакет импортирует."""
    h = hashlib.sha256(S11.code_sha().encode())
    for p in sorted(PKG.glob("*.py")):
        h.update(f"{p.name}:".encode() + p.read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def input_files() -> list:
    """Входы счёта (только чтение): решения листов, ссылки, манифест FIX, таблица целей, признаки."""
    from models_v2.gl3v.common import data  # noqa: PLC0415
    from models_v2.gl3v.upr8 import evalr  # noqa: PLC0415
    base = [S11.DOCS / "decisions_HJ5.json", S8.DOCS / "decisions_HJ5.json", ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json", ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv", data.FEATURES_DISS]
    return [Path(p) for p in base + [Path(x) for x in evalr.ref_files(CELL)]]


@functools.lru_cache(maxsize=1)
def inputs_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(input_files(), key=str):
        h.update(p.name.encode())
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()


def series_path(st: Step, window: str) -> Path:
    return OUT / f"{st.rid}.{window}.parquet"


def with_k(cfg: HSpec, k: int) -> HSpec:
    return replace(cfg, k=k)
