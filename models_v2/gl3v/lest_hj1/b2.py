"""LEST HJ1: критерий В2 и справочные В1, В3 (карточка, «Критерий выбора» и разд. 3). Метрика — одна, М17 (`common.m17`), потери по бумагам / годам / кризисному окну — `upr8.evalr` (те же функции, что у UPR8 / UPR11).

В2 = ворота цели на full (М17 full ≤ 0,97 × цель) + на dev против базы K1E1: потеря ≤ 1,0 % у ≥ 14 из 17 бумаг, у ≥ 4 из 5 лет, в окне 2020-02…04; без условия (42); границы включительно.
Ворота — только по full, устойчивость — только по dev. В1 (только ворота) и В3 (год > 3,6 % или бумага > 6,7 % — провал) — справочные колонки, на выбор не влияют.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core
from models_v2.gl3v.upr8 import evalr as E

from . import spec as S

N_TICKERS, N_YEARS = 17, 5


def dev_stats(cand: pd.DataFrame, base: pd.DataFrame, lo_hi: tuple | None = None) -> dict:
    """Dev: кадры (date, ticker, rv, f, tp) → таблица потерь пары на общих ключах окна (строго t⁺ ≤ 31.12.2021) → `dev_from_L`."""
    L = core.pair_losses([cand], [base], S.H, "dev")
    core.require_years(L, "dev")
    return dev_from_L(L, lo_hi)


def dev_from_L(L: pd.DataFrame, lo_hi: tuple | None = None) -> dict:
    """М17 ступени (a) и базы (b), потеря %, потери по бумагам и годам, потеря в кризисном окне — из таблицы потерь пары."""
    lo, hi = lo_hi or S.thresholds()["crisis"]
    st = E.stability(L)
    if st["n_tickers"] != N_TICKERS or st["n_years"] != N_YEARS:
        raise m17.M17Refusal(f"бумаг {st['n_tickers']}, лет {st['n_years']}: ожидалось {N_TICKERS} и {N_YEARS}")
    q = m17.m17(m17.per_ticker(L, ["a", "b"], WINDOWS["dev"]))
    return {"m17": float(q["a"]), "m17_base": float(q["b"]), "loss_pct": 100.0 * (float(q["a"]) / float(q["b"]) - 1.0), "tick_pct": st["tickers"], "year_pct": st["years"],
            "crisis_pct": E.window_loss(L, lo, hi), "n_rows": len(L)}


def full_stats(cand: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Full 2017–2025 (по дате цели): М17 ступени и базы на общих ключах. Ступени между собой по full не сравниваются."""
    L = core.pair_losses([cand], [base], S.H, "full")
    core.require_years(L, "full")
    q = m17.m17(m17.per_ticker(L, ["a", "b"], WINDOWS["full"]))
    return {"m17": float(q["a"]), "m17_base": float(q["b"]), "n_rows": len(L)}


def checks(m17_full: float, tick_pct: dict, year_pct: dict, crisis_pct: float | None, thr: dict, gate_v: float) -> dict:
    """Четыре строки В2 и справочное В3 по уже посчитанным величинам: ворота — по М17 full; бумаги, годы, кризис — по потерям dev против K1E1."""
    n_t = sum(v <= thr["lim_pct"] for v in tick_pct.values())
    n_y = sum(v <= thr["lim_pct"] for v in year_pct.values())
    gate = bool(m17_full <= gate_v)
    c = {"gate": gate, "tickers_ok": int(n_t), "tickers": bool(n_t >= thr["min_tickers"]), "years_ok": int(n_y), "years": bool(n_y >= thr["min_years"]),
         "crisis": bool(crisis_pct is not None and crisis_pct <= thr["lim_pct"])}
    c["b2"] = c["gate"] and c["tickers"] and c["years"] and c["crisis"]
    c["b3"] = bool(gate and max(year_pct.values()) <= S.B3_YEAR and max(tick_pct.values()) <= S.B3_TICKER)
    return c


def make_row(st: S.Step, dev: dict, full: dict, tgt: float, thr: dict, gate_v: float) -> dict:
    """Строка таблицы ступеней: состав, М17 dev / full, запас к цели, величины и итоги порогов, допуск."""
    c = checks(full["m17"], dev["tick_pct"], dev["year_pct"], dev["crisis_pct"], thr, gate_v)
    return {"n": st.n, "name": st.name, "id": st.id, "params": st.params, "d": st.flags["d"], "w": st.flags["w"], "m": st.flags["m"], "J": st.flags["J"], "admitted": st.admitted,
            "m17_dev": dev["m17"], "m17_full": full["m17"], "reserve_pct": 100.0 * (tgt - full["m17"]) / tgt, "loss_dev_pct": dev["loss_pct"],
            "max_year_pct": max(dev["year_pct"].values()), "max_ticker_pct": max(dev["tick_pct"].values()), "crisis_pct": dev["crisis_pct"], **c}


def decide(rows: list) -> dict:
    """Выбор. В2 — первая допущенная ступень по порядку лестницы (последней идёт опора K1E1), прошедшая все четыре строки; нет такой — None. В1, В3 — справочно, по всем ступеням (на выбор не влияют)."""
    first = lambda pred: next((r["name"] for r in sorted(rows, key=lambda r: r["n"]) if pred(r)), None)  # noqa: E731
    return {"B2": first(lambda r: r["admitted"] and r["b2"]), "B1": first(lambda r: r["gate"]), "B3": first(lambda r: r["b3"])}
