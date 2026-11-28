"""Р5-C5H1: walk-функции ступеней M1, M1o, M1p (h1) и M1w, M1wo, M1wp (h5); карточки C5_CARD_h1.md S2, C5_CARD_h5.md S2.

M1 — общий фактор z (ẽ по панели); M1o — своя бумага (проверяет вклад панели); M1p — z сдвинут на SHIFT = 252 сессий общего календаря, без переноса (плацебо).
M1w — z⁵ (5 последних закрытых дат z); M1wo, M1wp — контроли по тем же правилам. Ошибки ẽ — всегда ряда B0 h1 (`fr_err`, ошибки по закрытым парам, t⁺ ≤ d);
для h5 `fr_err` — кадр h1, `fr` — кадр h5 (цель t + 5): x_d берётся по дате d, γ — по парам h5 пула.
Все функции возвращают (ln F, {месяц: γ}). Контроль к2 — `seed` (перестановка z блоками по 22 даты общего календаря, 1…19).
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.t4c5 import h1_core as C

# имя -> (общий/свой, окно, сдвиг)
SPEC = {"M1": ("common", 1, 0), "M1o": ("own", 1, 0), "M1p": ("common", 1, C.SHIFT),
        "M1w": ("common", 5, 0), "M1wo": ("own", 5, 0), "M1wp": ("common", 5, C.SHIFT)}


def x_for(name: str, fr: pd.DataFrame, fr_err: pd.DataFrame | None = None, min_n: int = C.MIN_TICK, seed: int | None = None):
    """x по строкам `fr` для ступени `name`; ошибки — из `fr_err` (по умолчанию из `fr`)."""
    kind, w, sh = SPEC[name]
    E = C.errors(fr if fr_err is None else fr_err)
    if kind == "own":
        if seed is not None:
            raise ValueError("перестановка к2 — только для общего фактора z")
        return C.lookup_own(fr, C.x_own(E, w))
    return C.lookup_common(fr, C.x_common(E, w, min_n, sh, seed))


def run_step(name: str, fr: pd.DataFrame, fr_err: pd.DataFrame | None = None, min_n: int = C.MIN_TICK,
             seed: int | None = None, min_sess: int = C.MIN_SESS) -> tuple:
    if name not in SPEC:
        raise KeyError(f"неизвестная ступень {name!r}: {sorted(SPEC)}")
    return C.walk_gamma(fr, x_for(name, fr, fr_err, min_n, seed), min_sess)


def m1(fr, **kw):
    return run_step("M1", fr, **kw)


def m1o(fr, **kw):
    return run_step("M1o", fr, **kw)


def m1p(fr, **kw):
    return run_step("M1p", fr, **kw)


def m1w(fr5, fr1, **kw):
    return run_step("M1w", fr5, fr1, **kw)


def m1wo(fr5, fr1, **kw):
    return run_step("M1wo", fr5, fr1, **kw)


def m1wp(fr5, fr1, **kw):
    return run_step("M1wp", fr5, fr1, **kw)
