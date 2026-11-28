"""Лист Р5-XGB: расчёты на синтетике с известным ответом и мутанты (бумага не исключена, год не исключён, HYDR не из таблицы, знак вердикта)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2ust import calc, tables as T, verdict as V

Q = pd.Series({"T0": 1.0, "T1": 2.0, "T2": 3.0, "T3": 10.0})


def _ok_loto(fn) -> bool:
    """Известный ответ LOTO: М17 = 4; без T3 — 2 (вклад +2), без T0 — (2 + 3 + 10)/3 = 5 (вклад −1)."""
    r = fn(Q).set_index("ticker")
    return abs(r.loc["T3", "contribution"] - 2.0) < 1e-12 and abs(r.loc["T0", "contribution"] + 1.0) < 1e-12 and abs(r.loc["T3", "m17_without"] - 2.0) < 1e-12


def test_loto_known_answer():
    assert _ok_loto(calc.loto_rows)
    assert calc.check_known() == []


def test_mutant_ticker_not_excluded_is_caught(monkeypatch):
    monkeypatch.setattr(calc, "mean_without", lambda Q, ticker=None: float(Q.mean()))  # бумага не исключена
    assert not _ok_loto(calc.loto_rows)
    assert calc.check_known(fn_without=lambda Q, ticker=None: float(Q.mean())) != []


def test_unknown_ticker_is_refused():
    with pytest.raises(KeyError):
        calc.mean_without(Q, "NO")


def _L(extra_2022: float = 5.0) -> pd.DataFrame:
    rows = [(t, y, q) for t, base in zip(("A", "B", "HYDR"), (1.0, 3.0, 0.5)) for y, q in ((2019, base), (2022, base + (extra_2022 if t != "HYDR" else 0.5)))]
    return pd.DataFrame(rows, columns=["ticker", "year", "a"])


def test_variants_known_answer_and_year_mutant():
    L = _L()
    # по годам: A: 1; 6 — среднее по строкам бумаги (2019, 2022) = 3,5; B: 3; 8 → 5,5; HYDR: 0,5; 1,0 → 0,75
    assert abs(calc.variants(L, "a", (2019, 2022), None, None)["m17"] - (3.5 + 5.5 + 0.75) / 3) < 1e-12
    assert abs(calc.variants(L, "a", (2019, 2022), "HYDR", None)["m17"] - 4.5) < 1e-12
    v = calc.variants(L, "a", (2019, 2022), "HYDR", 2022)
    assert abs(v["m17"] - 2.0) < 1e-12 and v["n_tickers"] == 2 and v["years"] == [2019]
    assert calc.variants(L, "a", (2019, 2022), None, 2022)["years"] == [2019]


def test_hydr_rows_sign_and_mutant(monkeypatch):
    tick = pd.DataFrame([{"h": 22, "window": "full", "model": "xgb", "ticker": t, "q": q} for t, q in (("A", 2.0), ("B", 3.0), ("HYDR", 1.0))])
    r = T.hydr_rows(tick).iloc[0]
    assert abs(r["m17"] - 2.0) < 1e-12 and abs(r["m17_without_hydr"] - 2.5) < 1e-12 and r["contribution"] < 0 and r["hydr_rank"] == 3
    monkeypatch.setattr(T, "HYDR", "A")  # HYDR не из таблицы: другая бумага даёт другой вклад
    assert abs(T.hydr_rows(tick).iloc[0]["contribution"] - r["contribution"]) > 0.1


def test_years_and_counts_known_answer():
    rows = [(f"T{k:02d}", y, 1.0 + (0.5 if y == 2019 else -0.2), 1.0 + (0.1 if y == 2019 else 0.0)) for k in range(17) for y in (2019, 2020)]
    L = pd.DataFrame(rows, columns=["ticker", "year", "a", "b"])
    t = calc.years_table(L, "a", "b", (2019, 2020))
    assert np.allclose(t["diff"], [-0.4, 0.2])  # b − a: в 2019 a хуже, в 2020 лучше
    assert calc.count_years(t) == {"better": 1, "worse": 1, "equal": 0, "n": 2}
    assert calc.count_years(t.assign(diff=-t["diff"])) == {"better": 1, "worse": 1, "equal": 0, "n": 2}
    assert calc.count_years(t.assign(diff=[0.4, 0.4]))["better"] == 2  # мутант «знак» даёт другой счёт


def test_level_stats_known_answer():
    df = pd.DataFrame({"rv": [1.0, 1.0, 1.0, 1.0], "f": [np.e, 1.0, 1.0, np.e ** -1], "loss": [0.1, 0.1, 0.1, 2.0]})
    s = calc.level_stats(df)
    assert abs(s["bias_ln"] - 0.0) < 1e-12 and abs(s["mean_ln_rv"]) < 1e-12 and s["share_q_gt1"] == 0.25
    assert abs(s["top1pct_share"] - 2.0 / 2.3) < 1e-12


def _facts(m17=1.075, wo=1.103, seed_max=1.078):
    hy = pd.DataFrame([{"h": 22, "window": "full", "model": "xgb", "m17": m17, "m17_without_hydr": wo, "contribution_pct": -2.0}])
    lo = pd.DataFrame({"h": 22, "window": "full", "ticker": ["A", "B"], "m17_without": [1.05, wo]})
    yr = pd.DataFrame({"h": 22, "year": [2021, 2022], "m17_xgb": [0.5, 5.0], "diff_har": [0.1, -1.0], "diff_lgb": [0.1, -1.0]})
    sd = pd.DataFrame({"h": 22, "seed": ["зерно 0", "зерно 1"], "m17_full": [1.07, seed_max], "m17_full_without_hydr": [1.1, 1.11]})
    return V.facts(22, hy, lo, yr, sd)


def test_verdict_hydr_and_seed_dependence():
    f = _facts()
    assert f["reached"] and f["hydr_dep"] and not f["seed_dep"] and f["n_loto_above"] == 1
    assert "HYDR" in V.sentence(f)
    assert not _facts(wo=1.09)["hydr_dep"] and V.sentence(_facts(wo=1.09)).startswith("результат устойчив")
    assert _facts(seed_max=1.12)["seed_dep"] and "зерна" in V.sentence(_facts(seed_max=1.12))
    assert V.sentence(_facts(m17=1.2)).startswith("цель")  # цель не достигнута — не «устойчив»
