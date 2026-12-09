"""Круг 20, часть Г (Z46, К23): слой Сг2 (`pravila_sg2`) на синтетике с известным ответом: слагаемое равно q·c·g² самого прошлогоднего события, g² — со строки h1 в день гэпа (а не со строки той же ленты, как в части А);
на h1 слой совпадает с Сг; нет строки h1 — слагаемого нет, строка помечена; мутация (г) — g² гэпа текущего года (крючок `pravila_sg.vybrat_gap_g2`).
Календарь — рабочие дни с 2017-01-02; одна бумага AAA; горизонт 5 сессий. Старый гэп — индекс 100 (2017-05-22), его годовщина — 2018-05-22 (индекс 361)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_sg as SG, pravila_sg2 as SG2

CAL = pd.bdate_range("2017-01-02", periods=900).to_numpy("datetime64[ns]")
H, G0, A0 = 5, 100, 361


def gap(i, ann) -> dict:
    return dict(ticker="AAA", gap=pd.Timestamp(CAL[i]), announce_pit=pd.Timestamp(CAL[ann]), svod_pit=pd.Timestamp(CAL[ann]))


def panel(g2: dict, h: int, start=0, stop=700) -> pd.DataFrame:
    """Строки (date — сессия i, tp — i + h); `g2` — записанное g² на строке с tp = индекс."""
    i = np.arange(start, stop)
    return pd.DataFrame(dict(ticker="AAA", date=CAL[i], tp=CAL[i + h], div_s_g2=[g2.get(int(j) + h, 0.0) for j in i]))


def idx(P, col) -> np.ndarray:
    return np.searchsorted(CAL, P[col].to_numpy("datetime64[ns]"))


def test_g2_beretsya_so_stroki_h1_v_den_gapa_a_ne_so_stroki_toj_zhe_lenty():
    """Событие известно в день гэпа (строка h1 — 0,04), а за 5 сессий до него — нет (строка h5 — 0): Сг даёт слагаемое 0, Сг2 — q·c·0,04."""
    ev, P5, H1 = pd.DataFrame([gap(G0, 60)]), panel({}, 5), panel({G0: 0.04}, 1)
    c = np.full(len(P5), 1.7)
    a, b = SG.sloj(P5, ev, CAL, c), SG2.sloj(P5, H1, ev, CAL, c)
    assert a["metka"].any() and (a["term"] == 0).all()  # часть А: g² строки h5 с tp = G0 равно нулю
    assert (b["metka"] == a["metka"]).all()  # метка и q не зависят от источника g²
    m = b["metka"]
    assert m.any() and (b["g2"][m] == 0.04).all() and (b["g2"][~m] == 0).all()
    np.testing.assert_allclose(b["term"][m], b["q"][m] * 1.7 * 0.04, rtol=1e-14)
    assert (b["term"][~m] == 0).all() and b["term"].max() > 0
    np.testing.assert_allclose(SG2.slagaemoe(b, c), b["term"], rtol=0, atol=0)
    assert not np.allclose(SG2.slagaemoe(b, 2 * c), b["term"]) and SG2.slagaemoe(b, 0.0).max() == 0.0  # c входит множителем


def test_q_i_popadanie_ne_zavisyat_ot_istochnika_g2():
    ev = pd.DataFrame([gap(G0, 60), gap(A0, 358), gap(622, 600)])
    P5 = panel({G0: 0.04, A0: 0.06, 622: 0.05}, 5)
    a, b = SG.sloj(P5, ev, CAL, np.ones(len(P5))), SG2.sloj(P5, panel({G0: 0.04, A0: 0.07, 622: 0.05}, 1), ev, CAL, np.ones(len(P5)))
    for k in ("metka", "popal", "q", "n", "a"):
        np.testing.assert_array_equal(a[k], b[k])
    assert a["popal"][idx(P5, "tp") == A0].all() and b["a"].max() >= 1
    t, m = idx(P5, "tp"), b["metka"]
    assert m.any() and (b["g2"][m & (t <= A0 + 10)] == 0.04).all()  # g² прошлогоднего гэпа 100 со строки h1 (0,04), а не гэпа 361 (0,07 на h1, 0,06 на h5)


def test_net_stroki_h1_slagaemogo_net_no_stroka_pomechena_i_vhodit_v_q():
    ev, P5 = pd.DataFrame([gap(G0, 60)]), panel({G0: 0.04}, 5)
    H1 = panel({G0: 0.04}, 1, start=120)  # h1 начинается позже дня гэпа: строки с tp = G0 нет
    a, b = SG.sloj(P5, ev, CAL, np.ones(len(P5))), SG2.sloj(P5, H1, ev, CAL, np.ones(len(P5)))
    assert b["metka"].any() and (b["metka"] == a["metka"]).all() and (b["term"] == 0).all() and (b["g2"] == 0).all() and (a["term"] > 0).any()
    np.testing.assert_array_equal(a["n"], b["n"])  # строки помечены и входят в q


def test_na_h1_sg2_ravno_sg_pobitno():
    ev, P1 = pd.DataFrame([gap(G0, 60), gap(A0, 358)]), panel({G0: 0.04, A0: 0.06}, 1)
    c = np.linspace(1, 2, len(P1))
    a, b = SG.sloj(P1, ev, CAL, c), SG2.sloj(P1, P1, ev, CAL, c)
    for k in ("metka", "g2", "q", "term", "popal"):
        np.testing.assert_array_equal(a[k], b[k])
    assert a["term"].max() > 0


def test_klyuch_h1_dolzhen_byt_unikalen():
    P = panel({G0: 0.04}, 1)
    with pytest.raises(ValueError):
        SG2.g2_h1(P, pd.concat([P, P.iloc[:3]], ignore_index=True))


def proverit_g2_proshlogo_a_ne_tekushchego():
    """Прошлогодний гэп 100 (g² 0,04 на h1); гэп текущего года 363 объявлен на 356 (g² 0,09 на h1): на строках метки до объявления g² — прошлогоднее, 0,04."""
    ev, P5, H1 = pd.DataFrame([gap(G0, 60), gap(363, 356)]), panel({}, 5), panel({G0: 0.04, 363: 0.09}, 1)
    r = SG2.sloj(P5, H1, ev, CAL, np.ones(len(P5)))
    ok = r["metka"] & (idx(P5, "date") < 356)
    assert ok.any() and (r["g2"][ok] == 0.04).all()
    assert (r["term"][ok] > 0).all()


def test_g2_proshlogo_gapa_izvestnyj_otvet():
    proverit_g2_proshlogo_a_ne_tekushchego()


def test_mutaciya_g_g2_tekushchego_gapa_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(SG, "vybrat_gap_g2", lambda Gp, Gc: Gc)
        with pytest.raises(AssertionError):
            proverit_g2_proshlogo_a_ne_tekushchego()
