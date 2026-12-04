"""L6: сверка по ценам — gross_from_prices (l2_yadro, без правок) на синтетике с известным ответом.

Позиция, принятая на закрытии t, зарабатывает следующий день: gross[t] = pos[t]·ln(C[t+1]/C[t]); последний бар
и дата без цены дают 0 (docs/fastbt_spec.md:69). Сдвиг на бар (ln(C[t]/C[t−1])) обязан ловиться (testy.md п. 5).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l2_yadro as Y  # noqa: E402

L11, L2 = math.log(1.1), math.log(2.0)
DT = pd.bdate_range("2024-03-04", periods=4)
CLOSE = {"AAA": [100.0, 110.0, 121.0, 121.0], "BBB": [50.0, 25.0, 25.0, 50.0]}
POS = {"AAA": [1.0, -1.0, 1.0, 1.0], "BBB": [0.0, 1.0, -1.0, 1.0]}
# AAA: ln(C[t+1]/C[t]) = [ln1,1; ln1,1; 0; —] → pos·lr = [L11, −L11, 0, 0]
# BBB: lr = [−ln2; 0; +ln2; —] → pos·lr = [0, 0, −ln2, 0] (последний бар — нет следующей цены → 0)
EXPECT = np.array([L11, -L11, 0.0, 0.0, 0.0, 0.0, -L2, 0.0])


def ceny():
    return pd.concat([pd.DataFrame({"ticker": tk, "date": DT, "close": c}) for tk, c in CLOSE.items()], ignore_index=True)


def pozicii():
    return pd.concat([pd.DataFrame({"date": DT, "ticker": tk, "position": p}) for tk, p in POS.items()], ignore_index=True)


def proverka(fn):
    """Инвариант сверки: расчёт по ценам совпадает с известным руками ответом (допуск 1e-12)."""
    np.testing.assert_allclose(fn(pozicii(), ceny()), EXPECT, atol=1e-12, rtol=0)


def sdvig_na_bar(d, oh):
    """Мутант: ln(C[t]/C[t−1]) вместо ln(C[t+1]/C[t]) — доходность прошлого бара."""
    o = oh.sort_values(["ticker", "date"]).copy()
    o["lr"] = np.log(o["close"] / o.groupby("ticker")["close"].shift(1))
    m = d[["ticker", "date", "position"]].merge(o[["ticker", "date", "lr"]], on=["ticker", "date"], how="left")
    return (m["position"] * m["lr"].fillna(0.0)).values


def test_l6_ceny_gross_izvestnyj_otvet():
    proverka(Y.gross_from_prices)


def test_l6_ceny_sdvig_na_bar_lovitsya():
    with pytest.raises(AssertionError):
        proverka(sdvig_na_bar)
    assert float(np.abs(sdvig_na_bar(pozicii(), ceny()) - EXPECT).max()) > 0.05  # на порядок выше допуска --check (1e-6)


def test_l6_ceny_znak_pozicii():
    d = pozicii()
    np.testing.assert_allclose(Y.gross_from_prices(d.assign(position=-d["position"]), ceny()), -EXPECT, atol=1e-12)


def test_l6_ceny_dyra_v_cenah():
    """Нет цены AAA на 05.03: строка позиции на эту дату — 0 (не NaN); позиция 04.03 зарабатывает до ближайшей цены (121)."""
    oh = ceny()
    oh = oh[~((oh["ticker"] == "AAA") & (oh["date"] == DT[1]))].reset_index(drop=True)
    g = Y.gross_from_prices(pozicii(), oh)
    assert np.isfinite(g).all() and g[1] == 0.0
    assert g[0] == pytest.approx(math.log(1.21), abs=1e-12)  # 1·ln(121/100)
    assert g[2] == 0.0 and g[6] == pytest.approx(-L2, abs=1e-12)  # остальные бары не затронуты
