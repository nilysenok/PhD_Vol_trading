"""Лист H22: известные ответы для срезов М17 (`xgbfix/h22_core`, `h22_verdict`, `h22_data`) на синтетике, ручной расчёт на дробях."""
from __future__ import annotations

from fractions import Fraction as Fr

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import h22_core as C
from models_v2.gl3v.xgbfix import h22_data as D
from models_v2.gl3v.xgbfix import h22_verdict as V

YEARS = (2017, 2018, 2019)
TICK = [f"T{k:02d}" for k in range(17)]


def syn_rows() -> list:
    """Бумага k, год y: 1 + (k·(yi + 1)) % 4 строк с потерями (1 + (7k + 3·yi) % 11)/10 + j/100 — разное число наблюдений у бумаг и лет, М17 ≠ D1 ≠ D2."""
    rows = []
    for k, t in enumerate(TICK):
        for yi, y in enumerate(YEARS):
            for j in range(1 + (k * (yi + 1)) % 4):
                rows.append((t, y, Fr(1 + (7 * k + 3 * yi) % 11, 10) + Fr(j, 100)))
    return rows


def syn_L() -> pd.DataFrame:
    rows = syn_rows()
    d0 = pd.Timestamp("2017-01-02")
    return pd.DataFrame({"date": [d0 + pd.Timedelta(days=i) for i in range(len(rows))], "ticker": [r[0] for r in rows], "rv": 1.0, "year": [r[1] for r in rows], "a": [float(r[2]) for r in rows]})


def exact(rows, ys=YEARS, drop=()) -> dict:
    sel = [r for r in rows if r[1] in ys]
    Q = {t: sum(r[2] for r in sel if r[0] == t) / sum(1 for r in sel if r[0] == t) for t in TICK}
    keep = [t for t in TICK if t not in drop]
    d1 = sum(sum(r[2] for r in sel if r[1] == y) / sum(1 for r in sel if r[1] == y) for y in ys) / len(ys)
    return {"Q": Q, "m": sum(Q[t] for t in keep) / len(keep), "d1": d1}


def assert_core_known(core) -> None:
    """Все проверки известного ответа для модуля `core` (оригинал или мутант); мутант обязан нарушить хотя бы одну (AssertionError)."""
    L, rows = syn_L(), syn_rows()
    ex = exact(rows)
    assert abs(core.m17_of(L, YEARS) - float(ex["m"])) < 1e-12
    assert abs(core.d1_of(L, YEARS) - float(ex["d1"])) < 1e-12
    assert abs(float(ex["m"]) - float(ex["d1"])) > 1e-3  # М17 и D1 различны на этом наборе
    assert abs(core.subset_m17(core.q_ticker(L, YEARS)) - core.m17_of(L, YEARS)) < 1e-12  # явная формула на 17 бумагах = m17
    t = core.loto(L, YEARS)
    for k in TICK:
        assert abs(t.loc[k, "m_without"] - float(exact(rows, drop=(k,))["m"])) < 1e-12, k
        assert abs(t.loc[k, "m_without"] - core.m17_of(L, YEARS)) > 1e-9, f"{k}: бумага не исключена"
    s = core.loto_summary(t)
    mw = {k: float(exact(rows, drop=(k,))["m"]) for k in TICK}
    assert s["min_ticker"] == min(mw, key=mw.get) and s["max_ticker"] == max(mw, key=mw.get)
    assert abs(s["min"] - min(mw.values())) < 1e-12 and abs(s["max"] - max(mw.values())) < 1e-12
    assert s["n_ok"] == sum(v <= core.GOAL for v in mw.values())


def test_core_known_answers() -> None:
    assert_core_known(C)


def test_years_table_and_without_year() -> None:
    L, rows = syn_L(), syn_rows()
    yt = C.years_table(L, YEARS)
    for y in YEARS:
        e = exact(rows, (y,))
        assert abs(yt.loc[y, "pooled"] - float(e["d1"])) < 1e-12 and abs(yt.loc[y, "m17_year"] - float(e["m"])) < 1e-12
    assert abs(yt["share_rows"].sum() - 1) < 1e-12 and abs(yt["share_pooled"].sum() - 1) < 1e-12 and abs(yt["share_m17"].sum() - 1) < 1e-12
    tot = sum(r[2] for r in rows)
    assert abs(yt.loc[2018, "share_rows"] - float(sum(r[2] for r in rows if r[1] == 2018) / tot)) < 1e-12
    wy = C.without_year(L, YEARS)
    for y in YEARS:
        rest = tuple(x for x in YEARS if x != y)
        e = exact(rows, rest)
        assert abs(wy.loc[y, "m17_without"] - float(e["m"])) < 1e-12 and abs(wy.loc[y, "d1_without"] - float(e["d1"])) < 1e-12


def test_tickers_table_contrib_sums_to_m17() -> None:
    L = syn_L()
    t = C.tickers_table(L, YEARS)
    assert abs(t["contrib"].sum() - C.m17_of(L, YEARS)) < 1e-12 and abs(t["share"].sum() - 1) < 1e-12
    assert t["q"].is_monotonic_decreasing and t["rank_desc"].iloc[0] == 1


def test_refusals_on_broken_input() -> None:
    """Попробуй сломать: 16 бумаг, нечисловая потеря, пустая лента — М17 и срезы отказывают, а не возвращают число."""
    from models_v2.gl3v.common import m17
    L = syn_L()
    with pytest.raises(m17.M17Refusal):
        C.m17_of(L[L["ticker"] != "T05"], YEARS)
    with pytest.raises(m17.M17Refusal):
        C.m17_of(L.assign(a=L["a"].where(L["ticker"] != "T03")), YEARS)
    with pytest.raises(m17.M17Refusal):
        C.loto(L.iloc[0:0], YEARS)
    with pytest.raises(m17.M17Refusal):
        C.q_ticker(L.assign(a=float("inf")), YEARS)


def test_subset_refuses_unknown_ticker() -> None:
    with pytest.raises(KeyError):
        C.subset_m17(C.q_ticker(syn_L(), YEARS), ("XXXX",))


@pytest.mark.parametrize(("m", "lm", "share", "seeds", "want", "bad"), [
    (1.100, 1.100, 0.10, [1.100, 1.0], V.STABLE, []),                      # границы включительно
    (1.0550, 1.0811, 0.378, [1.054, 1.055, 1.0555], V.POINT, ["П4"]),
    (1.0550, 1.1003, 0.05, [1.05], V.POINT, ["П2"]),
    (1.0550, 1.0811, 0.05, [1.05, 1.1001], V.POINT, ["П5"]),
    (1.0550, 1.1003, 0.378, [1.05, 1.101], V.POINT, ["П2", "П4", "П5"]),
    (1.1001, 1.0, 0.0, [1.0], V.NOT, ["П1"]),
])
def test_verdict_rules(m, lm, share, seeds, want, bad) -> None:
    text, failed = V.verdict(V.conditions(m, lm, share, seeds))
    assert text == want and failed == bad


def test_strict_keys_cut_and_end_of_series() -> None:
    d = pd.bdate_range("2025-12-22", periods=8)  # 22.12 … 31.12 (без выходных) — 8 сессий
    fr = pd.DataFrame({"date": list(d) * 2, "ticker": ["A"] * 8 + ["B"] * 8, "rv": 1.0, "f": 1.0})
    k = D.strict_keys(fr, h=3, cut=pd.Timestamp("2025-12-30"))
    got = {(a.date().isoformat(), b) for a, b in k}
    want = {(x.date().isoformat(), t) for x in d[:5] for t in "AB" if d[list(d).index(x) + 3] <= pd.Timestamp("2025-12-30")}
    assert got == want and len(got) == 2 * 4  # цель дня i — сессия i + 3 ≤ 30.12: i = 0…3; последние 3 строки (цель в 2026) исключены


def test_no_weekend_drops_saturday_sunday() -> None:
    d = pd.date_range("2025-01-03", periods=4)  # пт, сб, вс, пн
    L = pd.DataFrame({"date": d, "ticker": "A", "a": 1.0, "year": 2025})
    assert list(D.no_weekend(L)["date"].dt.dayofweek) == [4, 0]
