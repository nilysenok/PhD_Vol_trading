"""xgbtik, Т19о (ансамбль версии по тикерам с общей моделью; круг 7, лист Л1): известный ответ на синтетике.

Известный ответ: ряд общей модели — среднее геометрическое зёрен (ln F — среднее ln зёрен), строка без всех зёрен или с F ≤ 0 в ряд не входит; ln F ансамбля = (1 − w)·ln F тикера
+ w·ln F общей в КАЖДОЙ форме (exp, Т2с30, Т2а — через те же функции форм, что в оценке); w = 0 — строки версии по тикерам, w = 1 — ряд общей модели; строка без общей модели остаётся
строкой версии по тикерам; совпадение — только по точной паре (бумага, дата): значения общей модели других дат не влияют; смена значения общего ряда меняет сводку для ключа.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import ocenka, st9_forms, st15_cell as C, st15_gen as G

D = pd.date_range("2020-01-01", periods=4)


def src():
    return pd.DataFrame({"ticker": "AAA", "date": D, "tdate": D + pd.Timedelta(days=5), "rv": 2.0, "y": np.log(2.0), "yhat": np.log(4.0), "s2_tr": 0.4, "s2_val": 0.6})


def gen(vals):
    return pd.DataFrame({"ticker": "AAA", "date": D[: len(vals)], "lnf": vals})


def fr(f, ds=D, t="AAA"):
    return pd.DataFrame({"date": ds, "ticker": t, "rv": 1.0, "f": f})


def test_geo_mean_izvestnyj_otvet():
    g = G.geo_mean([fr([1.0, 2.0, 1.0, 4.0]), fr([4.0, 2.0, 1.0, 4.0])])
    assert np.allclose(np.exp(g["lnf"]), [2.0, 2.0, 1.0, 4.0])  # √(1·4) = 2


def test_geo_mean_stroka_bez_zerna_i_nepolozhitelnyj_f_ne_vhodyat():
    a, b = fr([1.0, 2.0, 0.0, 4.0]), fr([4.0, 2.0, 1.0, 4.0]).iloc[[0, 1, 3]]  # у первого зерна f = 0 в 3-й строке, у второго нет 3-й строки
    g = G.geo_mean([a, b.assign(f=[4.0, 2.0, 4.0])])
    assert list(g["date"]) == [D[0], D[1], D[3]]
    assert np.isfinite(g["lnf"]).all()
    with pytest.raises(ValueError):
        G.geo_mean([])
    with pytest.raises(ValueError):
        G.geo_mean([pd.concat([a, a])])  # повтор (бумага, дата) в зерне


def test_blend_znachenie_v_kazhdoj_forme():
    w, g = 0.25, np.log(1.0)
    rows, has = C.blend(src(), gen([g] * 4), w)
    assert has.all()
    for c in (0.0, 0.3, 0.5):
        want = np.exp((1 - w) * (np.log(4.0) + c * 0.4) + w * g)  # F тикера в форме c, возведённая в 1 − w, умножить на F общей^w
        assert np.allclose(st9_forms.shifted(rows, c)["f"], want), c
    assert np.allclose(ocenka.form_frames(rows)["exp"]["f"], 4.0 ** (1 - w))  # форма exp из ocenka: тот же F


def test_blend_w0_stroki_tikera_w1_obshchaya():
    s, g = src(), gen([0.1, 0.2, 0.3, 0.4])
    r0, _ = C.blend(s, g, 0.0)
    pd.testing.assert_frame_equal(r0, s)
    r1, has = C.blend(s, g, 1.0)
    assert np.allclose(r1["yhat"], [0.1, 0.2, 0.3, 0.4]) and (r1["s2_tr"] == 0).all() and (r1["s2_val"] == 0).all() and has.all()


def test_stroka_bez_obshchej_ostayotsya_strokoj_tikera():
    s, g = src(), gen([0.1, 0.2])  # общая есть только на первые две даты
    r, has = C.blend(s, g, 0.5)
    assert list(has) == [True, True, False, False]
    assert (r["yhat"].to_numpy()[2:] == s["yhat"].to_numpy()[2:]).all() and (r["s2_tr"].to_numpy()[2:] == 0.4).all() and (r["s2_val"].to_numpy()[2:] == 0.6).all()
    assert r["yhat"].iloc[0] == pytest.approx(0.5 * np.log(4.0) + 0.05)


def test_budushchee_obshchej_ne_vliyaet_na_rannyuyu_stroku():
    s = src()
    r0, _ = C.blend(s, gen([0.1, 0.2, 0.3, 0.4]), 0.5)
    r1, _ = C.blend(s, gen([0.1, 0.2, 0.3, 77.0]), 0.5)  # изменена общая на последней дате
    assert np.array_equal(r0["yhat"].to_numpy()[:3], r1["yhat"].to_numpy()[:3]) and r0["yhat"].iloc[3] != r1["yhat"].iloc[3]


def test_sovpadenie_tolko_po_tochnoj_date_i_bumage():
    s = src()
    g = pd.DataFrame({"ticker": "AAA", "date": D + pd.Timedelta(days=10), "lnf": 0.0})  # сдвиг дат: ни одна пара не совпадает (ряд дат подряд, поэтому не на день)
    _, has = C.blend(s, g, 0.5)
    assert not has.any()
    g2 = pd.DataFrame({"ticker": "BBB", "date": D, "lnf": 0.0})
    assert not C.blend(s, g2, 0.5)[1].any()


def test_svodka_ryada_menyaetsya_pri_podmene_znacheniya():
    g = G.geo_mean([fr([1.0, 2.0, 3.0, 4.0])])
    g2 = g.copy()
    g2.loc[2, "lnf"] += 1e-9
    assert G.digest(g) == G.digest(g.iloc[::-1]) and G.digest(g) != G.digest(g2)
