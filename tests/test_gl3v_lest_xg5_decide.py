"""Таблица решения В2 лестницы XG5: границы порогов (включительно), известный ответ на синтетике, мутанты «ворота по dev», «порог сдвинут», «выбор по минимуму full», «контроль допущен», В1 и В3 не влияют на выбор."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lest_xg5 import decide as D, spec as S

ORDER = [S.rid(s, v) for s, v in S.ladder()]


def row(sid: str, v: str, full, tk=17, yr=5, cr=-0.1, adm=True, d1_year=0.0, d1_tick=0.0, d1_cr=0.0, dev=0.38) -> dict:
    return {"step": sid, "variant": v, "id": S.rid(sid, v), "m17_dev": dev, "m17_full": full, "tickers_ok": tk, "years_ok": yr, "crisis": cr, "admitted": adm,
            "d1": {"years": {y: d1_year for y in range(2017, 2022)}, "tickers": {f"T{i}": d1_tick for i in range(17)}, "crisis": d1_cr, "loss_pct": 0.0}}


def scenario() -> dict:
    """XL3: К0 не прошла устойчивость (бумаг 12), К1 — годы 3; XL4·К1 прошла устойчивость, но не ворота (full 0,95); XL5·К0 — кризис +1,2; XL5·К1 проходит всё."""
    r = {S.rid(s, v): row(s, v, 0.62, tk=12) for s in S.ORDER_CARD for v in S.VARIANTS}
    r[S.rid("XL3", "К1")] = row("XL3", "К1", 0.62, yr=3)
    r[S.rid("XL4", "К0")] = row("XL4", "К0", 0.95, tk=13)
    r[S.rid("XL4", "К1")] = row("XL4", "К1", 0.95)
    r[S.rid("XL5", "К0")] = row("XL5", "К0", 0.70, cr=1.2)
    r[S.rid("XL5", "К1")] = row("XL5", "К1", 0.63)
    r[S.rid("XL6", "К1")] = row("XL6", "К1", 0.55)  # ниже по full, выше по ключу — выбор «по минимуму full» выбрал бы её (№ 213)
    return r


def test_b2_boundaries_inclusive():
    ok = row("XL3", "К1", 0.9021, tk=14, yr=4, cr=1.0)
    assert D.b2_pass(ok)
    assert not D.b2_pass(dict(ok, m17_full=0.90211))
    assert not D.b2_pass(dict(ok, tickers_ok=13)) and not D.b2_pass(dict(ok, years_ok=3))
    assert not D.b2_pass(dict(ok, crisis=1.0001)) and not D.b2_pass(dict(ok, crisis=None))
    assert not D.b2_pass(dict(ok, m17_full=None)) and D.b2_flags(dict(ok, m17_full=None))["gate"] is None


def test_count_ok_inclusive():
    assert D.count_ok({"a": 1.0, "b": 1.0000001, "c": -3.0}) == 2


def synthetic_L(ticker_pct: dict, year_mult: dict | None = None, crisis_mult: float = 1.0) -> pd.DataFrame:
    dates = pd.date_range("2017-01-15", "2021-12-15", freq="MS") + pd.Timedelta(days=14)
    rows = []
    for t, p in ticker_pct.items():
        for d in dates:
            m = (year_mult or {}).get(d.year, 1.0) * (crisis_mult if pd.Timestamp("2020-02-01") <= d <= pd.Timestamp("2020-04-30") else 1.0)
            rows.append((d, t, 1.0, d.year, (1.0 + p / 100.0) * m, 1.0))
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "year", "a", "b"])


def test_measures_known_answer_on_synthetic_losses():
    pct = {f"T{i}": (0.5 if i < 14 else 2.0) for i in range(17)}  # 14 бумаг ≤ 1,0 %, 3 — нет
    m = D.measures(synthetic_L(pct))
    assert m["tickers_ok"] == 14 and m["years_ok"] == 5 and abs(m["loss_pct"] - (14 * 0.5 + 3 * 2.0) / 17) < 1e-9 and abs(m["max_ticker"] - 2.0) < 1e-9
    assert D.b2_pass({**row("XL3", "К1", 0.6), **{k: m[k] for k in ("tickers_ok", "years_ok", "crisis")}})
    m13 = D.measures(synthetic_L({f"T{i}": (0.5 if i < 13 else 2.0) for i in range(17)}))
    assert m13["tickers_ok"] == 13
    my = D.measures(synthetic_L({f"T{i}": 0.5 for i in range(17)}, {2018: 1.05, 2019: 1.05}))
    assert my["years_ok"] == 3 and abs(my["max_year"] - 5.525) < 1e-6
    mc = D.measures(synthetic_L({f"T{i}": 0.5 for i in range(17)}, crisis_mult=1.02))
    assert mc["crisis"] > 2.0 and not D.b2_flags({**row("XL3", "К1", 0.6), "crisis": mc["crisis"]})["crisis"]


def test_selection_known_answer():
    sel = D.select(ORDER, scenario())
    assert sel["B2"] == S.rid("XL5", "К1")
    assert sel["B1"] == S.rid("XL3", "К0")  # В1 — только ворота: первая снизу с full ≤ 0,9021
    assert D.reasons(scenario()[S.rid("XL4", "К1")]) == ["ворота: М17 full 0.9500 > 0.9021"]
    assert any("бумаг 12" in x for x in D.reasons(scenario()[S.rid("XL3", "К0")]))


def test_b1_b3_do_not_affect_b2():
    base = scenario()
    other = {i: {**r, "d1": {**r["d1"], "years": {y: 9.9 for y in r["d1"]["years"]}, "crisis": 9.9}} for i, r in base.items()}
    a, b = D.select(ORDER, base), D.select(ORDER, other)
    assert a["B2"] == b["B2"] == S.rid("XL5", "К1")
    assert a["B3"] != b["B3"] or b["B3"] is None  # В3 по D1 меняется, выбор В2 — нет


def test_b3_known_answer():
    ok = {"years": {2017: 4.5, 2018: 0.0}, "tickers": {f"T{i}": (5.0 if i < 3 else 0.0) for i in range(17)}, "crisis": 4.5}
    assert D.b3_pass(ok)
    assert not D.b3_pass({**ok, "years": {2017: 4.6}}) and not D.b3_pass({**ok, "crisis": 4.6})
    assert not D.b3_pass({**ok, "tickers": {f"T{i}": (5.0 if i < 4 else 0.0) for i in range(17)}})


def test_control_without_jump_not_admitted():
    r = scenario()
    r[S.rid("XL5", "К1")] = {**r[S.rid("XL5", "К1")], "admitted": False}
    r[S.rid("XL6", "К1")] = {**r[S.rid("XL6", "К1")], "m17_full": 0.60}
    assert D.select(ORDER, r)["B2"] == S.rid("XL6", "К1")


# ---- мутанты: тест «известного ответа» обязан падать ---------------------------------------------------------------------------------------------------------------
def test_mutation_gate_by_dev_caught(monkeypatch):
    """Ворота по dev вместо full: XL4·К1 (full 0,95 > 0,9021, dev 0,38) прошла бы — выбор меняется."""
    monkeypatch.setattr(D, "gate_value", lambda r: r["m17_dev"])
    assert D.select(ORDER, scenario())["B2"] != S.rid("XL5", "К1")
    assert D.select(ORDER, scenario())["B2"] == S.rid("XL4", "К1")


def test_mutation_threshold_shifted_caught(monkeypatch):
    s = scenario()
    s[S.rid("XL3", "К0")] = row("XL3", "К0", 0.62, tk=13)
    assert D.select(ORDER, s)["B2"] == S.rid("XL5", "К1")
    monkeypatch.setitem(D.THR, "tickers", 13)
    assert D.select(ORDER, s)["B2"] == S.rid("XL3", "К0")
    assert S.MIN_TICKERS == 14


def test_mutation_threshold_in_measures_caught(monkeypatch):
    pct = {f"T{i}": (0.5 if i < 13 else 1.2) for i in range(17)}  # 13 бумаг ≤ 1,0 %
    assert D.measures(synthetic_L(pct))["tickers_ok"] == 13
    monkeypatch.setitem(D.THR, "lim", 1.5)
    assert D.measures(synthetic_L(pct))["tickers_ok"] == 17  # сдвинутый порог меняет счёт: honest-тест выше падал бы


def test_mutation_min_full_selection_caught(monkeypatch):
    """Выбор по минимуму full среди прошедших (№ 213) вместо первой снизу."""
    def mut(order, rows, crit):
        ok = [k for k in order if rows.get(k) is not None and rows[k].get("admitted", True) and crit(rows[k])]
        return min(ok, key=lambda k: rows[k]["m17_full"]) if ok else None
    monkeypatch.setattr(D, "first_passing", mut)
    assert D.select(ORDER, scenario())["B2"] != S.rid("XL5", "К1")


def test_mutation_controls_admitted_caught(monkeypatch):
    r = scenario()
    r[S.rid("XL3", "К0")] = row("XL3", "К0", 0.60, adm=False)
    assert D.select(ORDER, r)["B2"] == S.rid("XL5", "К1")

    def mut(order, rows, crit):
        return next((k for k in order if rows.get(k) is not None and crit(rows[k])), None)
    monkeypatch.setattr(D, "first_passing", mut)
    assert D.select(ORDER, r)["B2"] == S.rid("XL3", "К0")


def test_mutation_b2_without_one_condition_caught(monkeypatch):
    """Кризис не входит в условие: XL5·К0 (кризис +1,2 %) прошла бы раньше XL5·К1."""
    monkeypatch.setattr(D, "b2_pass", lambda r, g=None: all(v is True for k, v in D.b2_flags(r, g).items() if k != "crisis"))
    assert D.select(ORDER, scenario())["B2"] == S.rid("XL5", "К0")


def test_own_m17_requires_full_window_and_17_tickers():
    from models_v2.gl3v.common import m17
    frames = [pd.DataFrame({"date": pd.to_datetime(["2017-03-01"] * 3), "ticker": ["A", "B", "C"], "rv": [1.0, 1.0, 1.0], "f": [1.0, 1.0, 1.0]})]
    with pytest.raises((m17.M17Refusal, Exception)):
        D.own_m17(frames, "full")


def test_known_answer_qlike_zero_for_perfect_forecast_via_real_series():
    """М17 опорного ряда I5·К1 из рядов = записанное (гейт воспроизведения метрики, 1e-6)."""
    import json

    from models_v2.gl3v.lest_xg5 import frames
    from models_v2.gl3v.upr8 import spec as U
    d = json.loads((U.DOCS / "decisions_XG5.json").read_text())
    assert abs(D.own_m17(frames.final("I5", "К1", "dev"), "dev") - next(s for s in d["steps"] if s["id"] == "UPR8.XG5.I5")["m17_dev"]) < 1e-6
    assert abs(D.own_m17(frames.final("I5", "К1", "full"), "full") - d["full"]["m17_cand"]) < 1e-6
    assert np.isfinite(D.own_m17(frames.final("I5", "К0", "full"), "full"))
