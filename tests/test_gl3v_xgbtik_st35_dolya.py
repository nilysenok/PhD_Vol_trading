"""st35 (К11-Л2): доля поправки деревьев и запрет на выходных — чистые функции, известные ответы на синтетике без xgboost.
ŷ = (1 − w)·опора + w·деревья в ЛОГАРИФМЕ; на строках с датой ПРОГНОЗА в сб/вс — ровно опора, и при u = 100; концы w = 0 и w = 1 — побитно; s²-вал. и остатки — от ŷ ЭТОЙ доли.
Мутанты (каждый пойман): доля к прогнозу RV, а не к ln; запрет не применён при u = 100; запрет по дате цели, а не прогноза; s² валидации от u = 100 для всех долей."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import cell, consts, st35_derive as D

HZ = 5


def parts() -> SimpleNamespace:
    """Части деревьев на 40 строках: 0–29 — final_train (будни 2018), 10–29 — валидация, 30–43 — прогноз (14 дней подряд с пятницы 2019-03-01: две субботы и два воскресенья)."""
    rng = np.random.default_rng(3)
    wd = pd.bdate_range("2018-10-01", periods=30)
    te = pd.date_range("2019-03-01", periods=14, freq="D")
    date = wd.append(te)
    n = len(date)
    df = pd.DataFrame({"ticker": "AAA", "date": date, f"tp{HZ}": date + pd.Timedelta(days=2)})  # цель через 2 дня: у пятницы — воскресенье, у субботы — понедельник
    rv = np.exp(rng.normal(-8.0, 0.4, n))
    fin, va, tm = (np.zeros(n, dtype=bool) for _ in range(3))
    fin[:30], va[10:30], tm[30:] = True, True, True
    c = SimpleNamespace(df=df, rv=rv, y=np.log(rv + consts.EPS), fin=fin, va=va, te=tm)
    g = lambda k: rng.normal(-8.0, 0.5, k)  # noqa: E731
    return SimpleNamespace(c=c, h=HZ, b_fin=g(30), t_fin=g(30), b_te=g(14), t_te=g(14), b_va=g(20), t_va=g(20))


def contract(m, P) -> None:
    """Инварианты доли и запрета для модуля m (боевого или мутанта); AssertionError — нарушены."""
    wk_te = np.asarray(pd.DatetimeIndex(P.c.df["date"].to_numpy()[P.c.te]).weekday >= 5)
    assert wk_te.sum() == 4  # две субботы и два воскресенья
    for u in (25, 50, 75, 100):
        rows, res, n_wk = m.assemble(P, u)
        w, yh = u / 100.0, rows["yhat"].to_numpy()
        assert n_wk == 4
        np.testing.assert_allclose(yh[~wk_te], ((1 - w) * P.b_te + w * P.t_te)[~wk_te], rtol=0, atol=1e-12)  # в ln
        np.testing.assert_array_equal(yh[wk_te], P.b_te[wk_te])  # выходные: ровно опора (и при u = 100)
        yva = np.where(np.asarray(pd.DatetimeIndex(P.c.df["date"].to_numpy()[P.c.va]).weekday >= 5), P.b_va, (1 - w) * P.b_va + w * P.t_va)
        np.testing.assert_allclose(res["yhat"].to_numpy(), yva, rtol=0, atol=1e-12)  # остатки валидации — от ŷ этой доли
        np.testing.assert_allclose(rows["s2_val"].iloc[0], cell._var(P.c.rv[P.c.va], P.c.y[P.c.va], yva), rtol=1e-12)
        np.testing.assert_allclose(rows["s2_tr"].iloc[0], cell._var(P.c.rv[P.c.fin], P.c.y[P.c.fin], (1 - w) * P.b_fin + w * P.t_fin), rtol=1e-12)
    assert m.assemble(P, 25)[0]["s2_val"].iloc[0] != m.assemble(P, 100)[0]["s2_val"].iloc[0]  # свои s² у каждой доли


def test_contract_holds_for_real_code():
    contract(D, parts())


def test_weekend_mask_known_dates():
    d = pd.to_datetime(["2019-03-01", "2019-03-02", "2019-03-03", "2019-03-04", "2025-07-05", "2025-07-06", "2025-07-07"])
    assert D.weekend_mask(d).tolist() == [False, True, True, False, True, True, False]


def test_share_endpoints_are_bitwise():
    rng = np.random.default_rng(5)
    b, t, no = rng.normal(-8, 1, 1000), rng.normal(-8, 1, 1000), np.zeros(1000, dtype=bool)
    np.testing.assert_array_equal(D.shrink_ban(b, t, 1.0, no), t)  # u = 100 без запрета — ровно деревья (запись (1 − w)·b + w·t даёт концы побитно при любых данных)
    np.testing.assert_array_equal(D.shrink_ban(b, t, 0.0, no), b)
    b2, t2 = rng.normal(0, 1e-3, 1000), rng.normal(-8, 1, 1000).astype(np.float32).astype(float)  # разные порядки величин, деревья из float32
    np.testing.assert_array_equal(D.shrink_ban(b2, t2, 1.0, no), t2)
    np.testing.assert_array_equal(D.shrink_ban(b2, t2, 0.0, no), b2)


def test_share_is_linear_in_log_not_in_rv():
    b, t, no = np.array([-8.0]), np.array([-6.0]), np.zeros(1, dtype=bool)
    got = D.shrink_ban(b, t, 0.25, no)[0]
    assert got == pytest.approx(-7.5) and got != pytest.approx(np.log(0.75 * np.exp(-8.0) + 0.25 * np.exp(-6.0)))


@pytest.mark.parametrize("old,new,name", [
    ("(1.0 - w) * base + w * tree", "np.log((1.0 - w) * np.exp(base) + w * np.exp(tree))", "доля применена к прогнозу RV, а не к логарифму"),
    ("np.where(weekend, base,", "np.where(weekend & (w < 1.0), base,", "запрет на выходных не применён при u = 100"),
    ('c.df["date"].to_numpy()[mask]', 'c.df[f"tp{P.h}"].to_numpy()[mask]', "запрет по дате цели, а не по дате прогноза"),
    ("shrink_ban(P.b_va, P.t_va, w, wv)", "shrink_ban(P.b_va, P.t_va, 1.0, wv)", "s² валидации взято от u = 100 для всех долей"),
])
def test_mutants_are_caught(tmp_path, old, new, name):
    m = H.mod(H.mutant(tmp_path, "st35_derive.py", old, new), "st35_derive")
    contract(D, parts())  # боевой код проходит
    with pytest.raises(AssertionError):
        contract(m, parts())  # мутант: {name}
