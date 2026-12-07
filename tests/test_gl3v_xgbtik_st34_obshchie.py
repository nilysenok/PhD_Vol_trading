"""st34: график m и общие наклоны. (а) месячный график: пары с целью, закрытой до 1-го числа месяца, окно 62 месяца назад от этого числа (число пар — по литералам дат); в январе `lpc62m` равен `lpc62g`, `lxc62m` равен `lxc62g` побитно
(синтетика и боевая панель); в феврале коэффициенты иные, пар больше; (б) общие наклоны: одна бумага — результат равен регрессии своей бумаги (`lxc62g` = `lpc62g` побитно); бумага с числом пар меньше 100 в регрессию не входит
и опоры не имеет (остальные бумаги получают те же значения, что без неё); у каждой бумаги — своя константа (разные константы восстановлены в `test_known_coefficients_recovered_synthetic`, здесь — их различие)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_ryad as R25, st25_synt as S, st31_reg as G, st34_engine as E

PS = S.synthetic_panel(tickers=("AAA", "BBB"), seed=3, spike=("AAA", "2019-06-12", "jump", 1e6))


def january_equal(a: pd.DataFrame, b: pd.DataFrame) -> int:
    """Строки января всех лет равны побитно во всех столбцах; возвращает число проверенных строк."""
    m = (a["date"].dt.month == 1).to_numpy() & b["f"].notna().to_numpy()
    for c in ("f", "opora", "repl", "n_par", "yakor"):
        x, y = a[c].to_numpy()[m], b[c].to_numpy()[m]
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), c
    return int(m.sum())


def test_january_equals_annual_graph_bitwise_synthetic():
    for m, g in (("lpc62m", "lpc62g"), ("lxc62m", "lxc62g")):
        for h in (1, 5, 22):
            assert january_equal(E.forecast(PS, m, h)[0], E.forecast(PS, g, h)[0]) > 100, (m, h)


def test_january_equals_annual_graph_bitwise_real_panel():
    p = R25.load_panel()
    for m, g in (("lpc62m", "lpc62g"), ("lxc62m", "lxc62g")):
        assert january_equal(E.forecast(p, m, 5)[0], E.forecast(p, g, 5)[0]) > 3000, m


def test_month_anchor_training_pairs_by_literal_dates():
    """Якорь 01.07.2021: пары с датой в [01.05.2016; 01.07.2021) и целью (h5) до 01.07.2021 — подсчёт по литералам дат, без функций пакета."""
    _, info = E.forecast(PS, "lpc62m", 5)
    pr = G.prep(PS)
    raw, tp, date = PS["y5"].to_numpy(float), PS["tp5"], PS["date"]
    ok = pr.okw & np.isfinite(raw) & ~K.defect_pairs(PS, 5) & (PS["ticker"] == "BBB").to_numpy()
    n = int((ok & (date >= pd.Timestamp("2016-05-01")).to_numpy() & (date < pd.Timestamp("2021-07-01")).to_numpy() & (tp < pd.Timestamp("2021-07-01")).to_numpy()).sum())
    assert info["fits"][(2021, 7, "BBB")]["n"] == n and n > 1000
    assert info["fits"][(2021, 2, "BBB")]["coef"] != info["fits"][(2021, 1, "BBB")]["coef"]  # график месячный: оценка новая


def test_single_ticker_common_slopes_equal_own_regression_bitwise():
    p = S.synthetic_panel(tickers=("AAA",), seed=5)
    for h in (1, 22):
        a, _ = E.forecast(p, "lxc62g", h)
        b, _ = E.forecast(p, "lpc62g", h)
        for c in ("f", "opora", "repl", "n_par", "yakor"):
            assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c
        assert a["f"].notna().sum() > 1000


def test_short_ticker_with_fewer_than_100_pairs_is_excluded_and_has_no_opora():
    p2 = S.synthetic_panel(tickers=("DDD",), start="2020-09-01", end="2022-12-30", seed=9)
    both = pd.concat([PS, p2], ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    a, info = E.forecast(both, "lxc62g", 5)
    b, _ = E.forecast(PS, "lxc62g", 5)
    d21 = ((a["ticker"] == "DDD") & (a["date"].dt.year == 2021)).to_numpy()
    d22 = ((a["ticker"] == "DDD") & (a["date"].dt.year == 2022)).to_numpy()
    assert d21.sum() > 200 and (a["pravilo"][d21] == "net").all() and a["f"][d21].isna().all()  # на 01.01.2021 у DDD меньше 100 пар
    assert a["f"][d22].notna().all() and (2022, 0, "DDD") in info["fits"] and (2021, 0, "DDD") not in info["fits"]
    keep = (a["ticker"] != "DDD").to_numpy()
    for y in (2021,):  # в 2021 регрессию делают две бумаги: значения AAA и BBB те же, что без DDD
        m = keep & (a["date"].dt.year == y).to_numpy()
        m0 = (b["date"].dt.year == y).to_numpy()
        assert np.array_equal(a["f"].to_numpy()[m], b["f"].to_numpy()[m0], equal_nan=True)
    assert info["fits"][(2022, 0, "DDD")]["coef"][1:] == info["fits"][(2022, 0, "AAA")]["coef"][1:]  # наклоны общие
    assert info["fits"][(2022, 0, "DDD")]["coef"][0] != info["fits"][(2022, 0, "AAA")]["coef"][0]  # константы свои
