"""LEST HJ5: критерий В2 (решает) и справочные В1, В3 (на выбор не влияют). Чистые функции от таблиц ступеней; пороги — из `spec` (то есть из `upr8/spec.py`).

В2 = ворота цели на full (М17 full ≤ 0,97 × цель, граница включительно) + устойчивость на dev против базы E2P6 + КЛ1: потеря ≤ 1,0 % у ≥ 14 бумаг из 17, в ≥ 4 годах из 5 и в окне 2020-02…04;
плюс допуск условием HAR-J (члены d, w, m, J). Выбор — первая допущенная ступень в порядке лестницы, прошедшая все четыре строки. Ступени между собой по full не сравниваются.
В1 — только ворота (все ступени по порядку). В3 — ворота + потеря против точной E1 на dev ≤ 3,0 % у ≥ 14 бумаг и в 5 (или ≥ 4) годах из 5.
Таблица ступени — словарь строки (`dev_row`); `walk` досчитывает full лениво: только там, где он нужен ещё не решённому критерию."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core
from models_v2.gl3v.upr8 import evalr as E

from . import spec as S

KEYS = ("b2", "b1", "b3a", "b3b")
LABEL = {"b2": "В2 (решает)", "b1": "В1 (справочно)", "b3a": "В3, 5 из 5 лет (справочно)", "b3b": "В3, 4 из 5 лет (справочно)"}


def pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def count_le(d: dict, lim: float) -> int:
    return int(sum(v <= lim for v in d.values()))


def loss_table(fin: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    L = core.pair_losses([fin], [ref], S.H, "dev")
    core.require_years(L, "dev")
    return L


def m17_of(L: pd.DataFrame, col: str) -> float:
    return float(m17.m17(m17.per_ticker(L, [col], WINDOWS["dev"]))[col])


def dev_stats(fin: pd.DataFrame, base: pd.DataFrame, exact: pd.DataFrame) -> dict:
    """Потеря % против базы (E2P6 + КЛ1) и против точной E1 на dev: бумаги, годы, кризис 2020-02…04. Строки пары — общие ключи (дата × бумага)."""
    Lb, Le = loss_table(fin, base), loss_table(fin, exact)
    sb, se = E.stability(Lb), E.stability(Le)
    lo, hi = S.S8.CRISIS[S.GATE_WINDOW]
    return {"loss_pct": pct(m17_of(Lb, "a"), m17_of(Lb, "b")), "tickers": sb["tickers"], "years": sb["years"], "crisis_pct": E.window_loss(Lb, lo, hi),
            "tickers_e1": se["tickers"], "years_e1": se["years"], "n_rows": len(Lb)}


def b2_lines(r: dict) -> dict:
    """Четыре строки В2 (None — не определено, пока full не посчитан)."""
    cr = r["crisis_pct"]
    gate = None if r.get("m17_full") is None else bool(r["m17_full"] <= S.GATE)
    return {"gate": gate, "tickers": count_le(r["tickers"], S.LIM_PCT) >= S.MIN_TICKERS, "years": count_le(r["years"], S.LIM_PCT) >= S.MIN_YEARS,
            "crisis": bool(cr is not None and cr == cr and cr <= S.LIM_PCT)}


def dev_ok(r: dict, key: str) -> bool:
    """Условия критерия key, которые решаются без full (допуск и устойчивость на dev)."""
    if key == "b1":
        return True
    if key == "b2":
        ln = b2_lines(r)
        return bool(r["admitted"] and ln["tickers"] and ln["years"] and ln["crisis"])
    ok_t = count_le(r["tickers_e1"], S.B3_LIM_PCT) >= S.MIN_TICKERS
    n_y = count_le(r["years_e1"], S.B3_LIM_PCT)
    return bool(ok_t and (n_y >= 5 if key == "b3a" else n_y >= S.MIN_YEARS))


def passes(r: dict, key: str) -> bool | None:
    """True/False — критерий решён для ступени; None — нужен full, а его нет."""
    if not dev_ok(r, key):
        return False
    if r.get("m17_full") is None:
        return None
    return bool(r["m17_full"] <= S.GATE)


def walk(rows: list, full_of) -> dict:
    """Обход ступеней по порядку; `full_of(row)` -> М17 full считается лениво. Возвращает {критерий: имя выбранной ступени | None}; у строк проставлены `m17_full`, `full_computed`."""
    pick: dict = {}
    for r in rows:
        r.setdefault("m17_full", None)
        r["full_computed"] = r["m17_full"] is not None
        open_keys = [k for k in KEYS if k not in pick]
        if not open_keys:
            continue
        if any(dev_ok(r, k) for k in open_keys) and r["m17_full"] is None:
            r["m17_full"] = full_of(r)
            r["full_computed"] = r["m17_full"] is not None
        for k in open_keys:
            if passes(r, k):
                pick[k] = r["name"]
    return {k: pick.get(k) for k in KEYS}


def all_pass(r: dict) -> bool | None:
    """Прошла ли ступень В2 целиком (допуск + четыре строки); None — full не считался, а dev-условия выполнены."""
    return passes(r, "b2")


def reserve_pct(m17_full: float | None) -> float | None:
    """Запас к цели S = (цель − М17 full) / цель, %."""
    return None if m17_full is None else 100.0 * (S.TARGET - m17_full) / S.TARGET
