"""T1S2 (лист Р5-SIMPHJ): глубокое упрощение HAR-J h = 1, 5 (карточка `T1/S2/S2_CARD.md`): компоненты, спецификации, идентификаторы, sha."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

from models_v2.gl3v.t1s import s_spec as S

ROOT, G = S.ROOT, S.G
DOCS = ROOT / "docs/otchety/gl3v/T1/S2"
CARD = DOCS / "S2_CARD.md"
OUT = S.OUT
PFX, CYCLE = "T1-S2-", "S2"
HS, GOALS, EXACT = S.HS, S.GOALS, S.EXACT
BASE_ID = {1: "T1S.S1", 5: "T1-U5-K6x0"}  # текущие простейшие (толкование (55)), КЛ1
COMMON = S.COMMON  # КЛ1, КЛ2, КЛ3, КЛ6, КЛ6b — без потикерной КЛ4
LMIN = 125  # минимум наблюдений бумаги для долгосрочного уровня L (полгода)
ANCHOR0 = 2017  # первый шаг; переобучение раз в k лет: шаги 2017, 2017 + k, …
CALIB0 = {"KL0": 0}
# Прежние sha кода листа, под которыми уже сделаны регистрации этого же листа (раскрыто в `NARUSHENIE.md`): прогон h1 (221dc9…, правка только справочной
# графы «потеря против текущей») и 12 пар h5, ошибочно записанных тестом до расчёта (97c50f…). Числа решений от этих правок не зависят.
LEGACY_CODE_SHA = ("221dc912868578cb36edd0b6280db42cadd4b787fa7d9014f220a72ba54350ff", "97c50fb892095d218a77fd8c2edc70a45b64d7e8d51868d7e14d371915d4e6d2")
CODE_FILES = ("s2_spec.py", "s2_calc.py", "s2_tables.py", "s2_run.py")
EXT = S.EXT + tuple(f"t1s/{n}" for n in ("s_spec.py", "s_calc.py", "s_tables.py"))
DIMS = {1: ("C", "R", "F"), 5: ("P", "C", "R", "F")}  # размерности упрощения по h (порядок объявлен в карточке)
CHAIN = {"P": ("P1",), "C": ("C1",), "R": ("R1", "R2"), "F": ("F1",)}  # внутри размерности — от простого к более простому
WHAT = {"P1": "частичное объединение: свободные члены бумаг заменены долгосрочным уровнем L (общий свободный член + наклон по ln L)",
        "C1": "без калибровки (КЛ0)", "R1": "переобучение раз в 2 года", "R2": "переобучение раз в 4 года",
        "F1": "без месячного члена (окно 22 → только день и неделя)"}


@dataclass(frozen=True)
class Spec:
    regs: tuple = ("d", "w", "m")  # d, w, m — ln RV окон 1, 5, 22; L — ln долгосрочного среднего RV бумаги (все дни ≤ t)
    het: str = "pool"  # pool — общий свободный член; fe — свой у каждой из 17 бумаг
    k: int = 1  # шаг переобучения, лет
    kls: tuple = COMMON  # допустимые КЛ правила (24); ("KL0",) — без калибровки


def base_spec(h: int) -> Spec:
    return Spec(het="pool" if h == 1 else "fe")


def apply(sp: Spec, comp: str) -> Spec:
    if comp == "P1":
        return replace(sp, regs=sp.regs + ("L",), het="pool")
    if comp == "C1":
        return replace(sp, kls=("KL0",))
    if comp in ("R1", "R2"):
        return replace(sp, k={"R1": 2, "R2": 4}[comp])
    if comp == "F1":
        return replace(sp, regs=tuple(r for r in sp.regs if r != "m"))
    raise ValueError(f"компонент {comp!r}")


def build(h: int, comps: tuple) -> Spec:
    sp = base_spec(h)
    for c in comps:
        sp = apply(sp, c)
    return sp


def name_of(comps: tuple) -> str:
    return comps[0] if len(comps) == 1 else "Z." + "".join(comps)


def ids_of(name: str, sp: Spec) -> list:
    """Пары кандидата: ряд без КЛ и по каждому допустимому варианту КЛ (как в S_CARD, разд. 7); у «без калибровки» — одна пара."""
    return [f"{PFX}{name}.KL0"] + [f"{PFX}{name}.{v}" for v in sp.kls if v != "KL0"]


def n_params(sp: Spec, kl: str) -> int:
    return len(sp.regs) + (17 if sp.het == "fe" else 1) + CALIB0.get(kl, 1)


def n_components(sp: Spec, kl: str) -> int:
    """Слагаемые прогноза: регрессоры + индивидуальные свободные члены (если есть) + калибровка (если не КЛ0)."""
    return len(sp.regs) + (1 if sp.het == "fe" else 0) + (0 if kl == "KL0" else 1)


def refits(k: int) -> int:
    """Число обучений моделей на шагах 2017–2025 (full-окно М17)."""
    return len(range(ANCHOR0, 2026, k))


def series_path(name: str, kl: str, window: str, h: int):
    return OUT / f"T1s2.{name}.{kl}.{window}.h{h}.parquet"


def code_sha() -> str:
    d = G / "t1s2"
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
