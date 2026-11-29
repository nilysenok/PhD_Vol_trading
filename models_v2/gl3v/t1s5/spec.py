"""T1S5 (лист LIST_HJ1): упрощение HAR-J h = 1 сверх S4 (карточка `RAZBOR_9/LIST_HJ1.md`): спецификации, идентификаторы, sha.
Состояние-основа — `T1S4.h1.R1` (Cj, переобучение раз в 2 года). Кандидаты: K1 (σ̂²/2 внутри модели, без слоя КЛ), E1 (общий коэффициент у ln RV^w + ln RV^m),
R3 (переобучение раз в 3 года), Kc (сочетание принятых)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace

from models_v2.gl3v.t1s4 import s4_spec as S4

ROOT, G, OUT = S4.ROOT, S4.G, S4.OUT
DOCS = ROOT / "docs/otchety/gl3v/T1/S5"
CARD = ROOT / "docs/otchety/gl3v/RAZBOR_9/LIST_HJ1.md"
PFX, CYCLE, H = "T1-S5-", "S5", 1
GOAL, EXACT, FINAL_ID, COMMON = S4.GOALS[H], S4.EXACT, S4.FINAL_ID, S4.COMMON
POTOLOK_N = 20 + 2  # карточка, разд. 3: dev ≤ 20 пар, full — по одной на принятую версию (до 2 при отказе Kc: K1, E1, R3 → ≤ 3, берём запас)
ANCHOR0, LAST_ANCHOR = 2017, 2025  # якоря переобучения; 2026 якорем не бывает (годы оценки 2017–2025)
SINGLES = ("K1", "E1", "R3")  # независимые измерения; порядок объявлен карточкой
BASE_REGS = ("d", "w", "m", "J0")  # d, w, m, ln J_t
CALIB0 = {"KL0": 0}
WHAT = {"K1": "калибровка внутри модели: F = exp(α + Σβx + σ̂²/2), слоя КЛ нет", "E1": "один коэффициент у ln RV^w + ln RV^m (в ln, не в уровнях)",
        "R3": "переобучение раз в 3 года (якоря 2017, 2020, 2023)", "R1": "основа: Cj с переобучением раз в 2 года + КЛ1 (`T1S4.h1.R1`)"}
CODE_FILES = ("spec.py", "calc.py", "tables.py", "run.py")
EXT = S4.EXT + tuple(f"t1s4/{n}" for n in ("s4_spec.py", "s4_tables.py"))


@dataclass(frozen=True)
class Spec:
    regs: tuple = BASE_REGS
    het: str = "pool"
    k: int = 2  # шаг переобучения, лет (R1 — 2)
    kls: tuple = COMMON  # допустимые КЛ правила (24); ("KL0",) — слоя КЛ нет
    wm: bool = False  # E1: один коэффициент у ln RV^w + ln RV^m
    sig: bool = False  # K1: прибавка σ̂²/2 к ln-прогнозу, σ̂² — остаточная дисперсия МНК якоря (ddof = n − p)


BASE = Spec()


def apply(sp: Spec, comp: str) -> Spec:
    if comp == "K1":
        return replace(sp, sig=True, kls=("KL0",))
    if comp == "E1":
        return replace(sp, wm=True)
    if comp == "R3":
        return replace(sp, k=3)
    raise ValueError(f"компонент {comp!r}")


def build(comps: tuple) -> Spec:
    sp = BASE
    for c in comps:
        sp = apply(sp, c)
    return sp


def name_of(comps: tuple) -> str:
    return comps[0] if len(comps) == 1 else "Z." + "".join(comps)


def comps_of(name: str) -> tuple:
    return tuple(re.findall(r"[KER]\d", name[2:])) if name.startswith("Z.") else (name,)


def series_id(name: str) -> str:
    return f"T1S5.h{H}.{name}"


def ids_of(name: str, sp: Spec) -> list:
    """Пары кандидата: ряд без КЛ и по варианту КЛ; у K1 (калибровка внутри модели) — `.KL0` и справочная `.KLsel` (role diag, только у одиночного K1)."""
    if sp.sig:
        return [f"{PFX}{name}.KL0"] + ([f"{PFX}{name}.KLsel"] if name == "K1" else [])
    return [f"{PFX}{name}.KL0"] + [f"{PFX}{name}.{v}" for v in sp.kls if v != "KL0"]


def n_slopes(sp: Spec) -> int:
    return len(sp.regs) - (1 if sp.wm else 0)


def n_params(sp: Spec, kl: str) -> int:
    """Наклоны + общий свободный член + σ̂² (K1) + параметр калибровки (КЛ0 — нет)."""
    return n_slopes(sp) + 1 + (1 if sp.sig else 0) + CALIB0.get(kl, 1)


def n_components(sp: Spec, kl: str) -> int:
    """Компоненты по карточке: модель + слой КЛ (если есть)."""
    return 1 + (0 if kl == "KL0" else 1)


def refits(k: int) -> int:
    return len(range(ANCHOR0, LAST_ANCHOR + 1, k))


def anchors(k: int) -> list:
    return list(range(ANCHOR0, LAST_ANCHOR + 1, k))


def series_path(name: str, kl: str, window: str):
    return OUT / f"T1s5.{name}.{kl}.{window}.h{H}.parquet"


def r1_path(kl: str):
    return OUT / f"T1s4.R1.{kl}.dev.h{H}.parquet"


def has_jump(regs: tuple) -> bool:
    return any(r.startswith("J") for r in regs)


def code_sha() -> str:
    d = G / "t1s5"
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
