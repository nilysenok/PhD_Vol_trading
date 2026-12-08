"""Круг 13 (Z23, К16): слой Уст — устойчивые веса ансамбля. Известные ответы: порог 4 (строгое «больше»), P1 — геометрическое среднее пула строки, выборка оценки P2 (окно до исключения), P3, P2с (общие и свои веса), отбор P4 — по сохранённым известным строкам,
веса строк 1/(P·n сохранённых строк бумаги); режим `net` совпадает с общим кодом; контроль — то же число случайных строк (зерно 20261209); «прогноз на d не меняется при подмене rv со строк tp > d и рядов пула со строк date > d» (синтетика);
мутации (в) исключение по rv строк tp > d либо по прогнозу другого ряда. (Мутации (г), (д), (е) и настоящие ряды — в `test_krug13_g13`, `test_krug13_sr`.)"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ea as EA, pravila_p as PP, pravila_p3 as P3, pravila_ust as PU, smes as S

COLS = list(PP.BAZA)


def sint(nd=260, nt=3, seed=0, kazhd=17, det=False):
    """nt бумаг × nd дат (будни, h1); три ряда пула: A (точный), 1,3·A, 1,5·A; rv = уровень·шум; каждая `kazhd`-я строка бумаги — скачок rv = 12·уровень (P1 ≈ 1,25 уровня → rv > 4·P1).
    `det` — без шума: нормальные строки rv = A (A лучше всех на обычных строках, C — на строках скачков)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=nd + 1)
    rows = []
    for i in range(nt):
        for j in range(nd):
            c = 1e-4 * (1.0 if det else np.exp(0.2 * rng.normal()))
            k = np.array([1.0, 1.3, 1.5]) * (1.0 if det else np.exp(0.1 * rng.normal(size=3)))
            rv = (12.0 if j % kazhd == kazhd - 1 else 1.0) * c * (1.0 if det else np.exp(0.3 * rng.normal()))
            rows.append(dict(ticker=f"T{i}", date=cal[j], tp=cal[j + 1], rv=rv, **dict(zip(COLS, c * k))))
    return pd.DataFrame(rows)


def kandidat(pul):
    """Первая дата месяца с ≥ 126 известными датами, не последняя: номер j0 календаря пула."""
    return int([j for j in pul.nach if pul.R.nk[j] >= S.MIN_ISTORIYA][-3])


def vruchnuyu(pul, j0, W=None):
    """Известные строки (tp ≤ D[j0]; последние W на бумагу до исключения), не отмеченные скачком; веса строк 1/(P·n сохранённых строк бумаги)."""
    R = pul.R
    idx = []
    for i, (a, _) in enumerate(R.sl):
        k = int(R.k[j0, i])
        idx += list(range(a + (0 if W is None else max(0, k - W)), a + k))
    idx = np.array([r for r in idx if pul.keep[r]])
    ti = R.ti[idx]
    n = np.bincount(ti, minlength=R.nt)
    return idx, 1.0 / (n[ti] * (n > 0).sum())


# ---- определение скачка ----------------------------------------------------------------------------------------------------------------------
def test_porog_4_strogo_bolshe_i_p1_geometricheskoe_srednee_puli():
    assert PU.POROG == 4.0 and PU.SEED == 20261209
    np.testing.assert_array_equal(PU.maska_skachkov([4.0, 4.0000001, 3.9, 8.0], [1.0, 1.0, 1.0, 2.0]), [False, True, False, False])  # rv = 4·P1 — не скачок; 8 = 4·2 — не скачок
    df = sint()
    pul = PU.PulUst(df, COLS)
    np.testing.assert_allclose(pul.p1, np.exp(np.log(pul.X).mean(axis=1)), rtol=1e-14)
    np.testing.assert_array_equal(pul.skachok, pul.rv > 4.0 * pul.p1)
    assert 0.03 < pul.skachok.mean() < 0.09 and (pul.keep == ~pul.skachok).all()  # 1 строка из 17 (≈ 5,9 %)


def test_mutaciya_v_prognoz_drugogo_ryada_lovitsya_izvestnym_otvetom(monkeypatch):
    rv, p1 = np.array([5.0, 5.0, 5.0]), np.array([1.0, 10.0, 1.0])
    np.testing.assert_array_equal(PU.maska_skachkov(rv, p1), [True, False, True])  # известный ответ: rv > 4·P1 своей строки
    df = sint(det=True, nd=60, nt=2)
    df.loc[10, COLS] *= 10.0  # у строки 10 уровень пула в 10 раз выше: её rv = 12·уровень строки 9 — для своей строки не скачок
    df.loc[10, "rv"] = 1e-4 * 12.0
    pul = PU.PulUst(df, COLS)
    assert not pul.skachok[10] and (pul.skachok == (pul.rv > 4.0 * pul.p1)).all()
    mut = lambda rv, p1: np.asarray(rv) > PU.POROG * np.roll(np.asarray(p1), 1)  # noqa: E731 — прогноз соседней строки вместо P1 строки
    with monkeypatch.context() as mp:
        mp.setattr(PU, "maska_skachkov", mut)
        assert (PU.maska_skachkov(rv, p1) != [True, False, True]).any()  # мутант с известным ответом не сходится
        assert PU.PulUst(df, COLS).skachok[10]  # и отмечает строку 10 по прогнозу соседней: тест «скачок по P1 своей строки» падает


# ---- выборка оценки и веса ----------------------------------------------------------------------------------------------------------------
def test_stroki_ocenki_bez_skachkov_okno_do_isklyucheniya_i_vesa_strok():
    pul = PU.PulUst(sint(), COLS)
    j0 = kandidat(pul)
    for W in (None, 50):
        idx, om = pul.stroki(j0, W)
        mi, mo = vruchnuyu(pul, j0, W)
        np.testing.assert_array_equal(np.sort(idx), np.sort(mi))
        np.testing.assert_allclose(om[np.argsort(idx)], mo[np.argsort(mi)], rtol=1e-14)
        assert not pul.skachok[idx].any() and om.sum() == pytest.approx(1.0)
    idx50, _ = pul.stroki(j0, 50)
    assert len(idx50) < 3 * 50 and len(idx50) > 3 * 40  # окно — 50 последних известных строк до исключения: после исключения строк меньше 50 на бумагу
    full = PU.PulUst(sint(), COLS, "net")
    assert len(full.stroki(j0, None)[0]) > len(pul.stroki(j0, None)[0])  # в режиме net строки скачков остаются


def test_ves_p2_p3_ravny_ruchnomu_raschetu_na_sohranyonnyh_strokah_i_otlichayutsya_ot_net():
    df = sint()
    pul, net = PU.PulUst(df, COLS), PU.PulUst(df, COLS, "net")
    j0 = kandidat(pul)
    idx, om = vruchnuyu(pul, j0)
    for log in (False, True):
        w = PP.minimum_simpleksa_k((pul.LX if log else pul.X)[idx], pul.rv[idx], om, log)
        np.testing.assert_allclose(pul.ves_p2(j0, None, log), w, atol=1e-9)
        assert np.abs(pul.ves_p2(j0, None, log) - net.ves_p2(j0, None, log)).max() > 1e-3  # исключение меняет веса
    np.testing.assert_allclose(P3.vesa_p3(pul)[j0], P3.minimum_p3(pul.X[idx], pul.rv[idx], om), atol=1e-9)
    assert np.abs(P3.vesa_p3(pul)[j0] - P3.vesa_p3(net)[j0]).max() > 1e-3


def test_p4_otbor_ryadov_po_sohranyonnym_strokam():
    """Без шума: на обычных строках лучше всех A (потеря 0), на строках скачков — C; в среднем по всем строкам лучший C, по сохранённым — A."""
    df = sint(det=True)
    pul, net = PU.PulUst(df, COLS), PU.PulUst(df, COLS, "net")
    j0 = kandidat(pul)
    np.testing.assert_array_equal(pul.ves_p4(j0, 1), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(net.ves_p4(j0, 1), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(pul.ves_p4(j0, 3), [1 / 3] * 3)


def test_p2s_svoi_vesa_bumagi_po_sohranyonnym_strokam_i_net_ravno_obshchemu_kodu():
    df = sint()
    pul, net, base = PU.PulUst(df, COLS), PU.PulUst(df, COLS, "net"), PP.Pul(df, COLS)
    j0 = kandidat(pul)
    ws = PU.vesa_p2s(pul)[j0]
    R = pul.R
    wc = pul.ves_p2(j0, None, False)
    for i, (a, _) in enumerate(R.sl):
        p = np.arange(a, a + int(R.k[j0, i]))
        p = p[pul.keep[p]]
        wi = PP.minimum_simpleksa_k(pul.X[p], pul.rv[p], np.full(len(p), 1.0 / len(p)), False)
        np.testing.assert_allclose(ws[i], 0.5 * wi + 0.5 * wc, atol=1e-9)
    ref = P3.vesa_p2s(base)
    for j in ref:
        np.testing.assert_array_equal(PU.vesa_p2s(net)[j], ref[j])


def test_rezhim_net_sovpadaet_s_obshchim_kodom():
    df = sint(nd=200)
    a = EA.pravila(df, df, COLS, True)
    with PU.ust("net"):
        b = EA.pravila(df, df, COLS, True)
    assert PP.Pul is not None and a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-12, atol=0)


def test_kontrol_sluchajnye_stroki_to_zhe_chislo_zerno_20261209():
    m = PU.maska_sluchaj(1000, 37)
    assert m.sum() == 37 and (m == PU.maska_sluchaj(1000, 37)).all() and (m != PU.maska_sluchaj(1000, 37, 1)).any()
    df = sint()
    c, p = PU.PulUst(df, COLS, "sluchaj"), PU.PulUst(df, COLS)
    assert c.otmecheno.sum() == p.skachok.sum() and (c.otmecheno != p.skachok).any() and (c.keep == ~c.otmecheno).all()


def test_ust_menyaet_prognoz_vse_stroki_konechny_i_kontekst_vosstanovlen():
    df = sint(nd=200)
    base = EA.pravila(df, df, COLS, False)
    pul0 = PP.Pul
    with PU.ust("skachki"):
        r = EA.pravila(df, df, COLS, False)
    assert PP.Pul is pul0 and P3.vesa_p2s is PU._VESA_P2S  # подстановка снята
    assert np.isfinite(r["F10"]).all() and len(r["F10"]) == len(df)  # итог по всем строкам: прогноз есть и на строках скачков
    assert np.abs(r["F10"] / base["F10"] - 1).max() > 1e-3


# ---- утечка ---------------------------------------------------------------------------------------------------------------------------------------
def podmena(df, d, rv=True):
    d2 = df.copy()
    if rv:
        d2.loc[d2["tp"] > d, "rv"] *= 50.0
    pz = d2["date"] > d
    d2.loc[pz, COLS] = d2.loc[pz, COLS] * 1.7
    return d2


def maks_otlichie(df, d, ok):
    with PU.ust("skachki"):
        a = EA.pravila(df, df, COLS, False)["F10"]
        b = EA.pravila(podmena(df, d), podmena(df, d), COLS, False)["F10"]
    return float(np.abs(a[ok] - b[ok]).max())


def test_utechka_prognoz_na_d_ne_menyaetsya_pri_podmene_rv_tp_posle_d_i_ryadov_posle_d():
    df = sint(nd=230).sort_values(["ticker", "date"]).reset_index(drop=True)
    pul = PU.PulUst(df, COLS)
    d = pd.Timestamp(pul.R.D[kandidat(pul)])  # первая дата месяца: веса месяца оценены на d
    ok = (df["date"] <= d).to_numpy()
    assert ok.sum() > 0.5 * len(df) and (df["tp"] > d).any()
    assert maks_otlichie(df, d, ok) == 0.0
    with PU.ust("skachki"):  # подмена вхолостую не идёт: после d прогнозы меняются
        a = EA.pravila(df, df, COLS, False)["F10"]
        b = EA.pravila(podmena(df, d), podmena(df, d), COLS, False)["F10"]
    assert np.abs(a[~ok] - b[~ok]).max() > 1e-6


def test_mutaciya_v_isklyuchenie_po_rv_stroki_tp_posle_d_lovitsya(monkeypatch):
    df = sint(nd=230).sort_values(["ticker", "date"]).reset_index(drop=True)
    pul = PU.PulUst(df, COLS)
    d = pd.Timestamp(pul.R.D[kandidat(pul)])
    ok = (df["date"] <= d).to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(PU, "maska_skachkov", lambda rv, p1: np.r_[np.asarray(rv)[1:], 0.0] > PU.POROG * np.asarray(p1))  # скачок по rv следующей строки бумаги (tp > d у последней известной)
        assert maks_otlichie(df, d, ok) > 1e-9  # проверка утечки падает: прогноз на d зависит от rv со строк tp > d
