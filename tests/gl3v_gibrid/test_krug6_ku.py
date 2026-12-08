"""Круг 6 (Z09, К09): слой Ку — устойчивый множитель дня недели даты цели. Известные ответы на синтетике (расчёт «в лоб»: усечение 10, нормировка, окно 504 известных дат цели, стягивание n/(n + 100)),
«прогноз на d не меняется при подмене rv со строк tp > d», контроль (перестановка меток дней), мутации (а) строка tp > d в оценке, (г) Ку не нормирован, (д) день недели по дате прогноза; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ku as KU, smes as S

C = np.array([1.2, 1.0, 0.9, 1.3, 1.1])  # rv/f по дню недели цели (пн…пт)


def sint(nt=3, nd=620, seed=0, c=C, lags=(1,)):
    """nt бумаг × будни подряд с 03.01.2022; цель — день через лаг бумаги (в будних днях; лаги бумаг чередуются); rv = f·c[день недели цели] точно (без шума)."""
    cal = pd.bdate_range("2022-01-03", periods=nd + max(lags))
    rng, rows = np.random.default_rng(seed), []
    for i in range(nt):
        lag = lags[i % len(lags)]
        for j in range(nd):
            f = 1e-4 * np.exp(rng.normal(0, 0.2))
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + lag], f=f, rv=f * c[cal[j + lag].dayofweek]))
    d = pd.DataFrame(rows)
    d["iskl"] = False
    return d, cal


def arr(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["f"].to_numpy(float), d["iskl"].to_numpy(bool)


def ku_lob(date, tp, rv, f, iskl, okno=504, k=100, dni=None):
    """Определение «в лоб»: для строки — известные (tp ≤ d) строки группы в последних `okno` известных датах цели; среднее min(rv/f, 10) группы, делённое на то же среднее по всем группам окна; n/(n + k)."""
    dni = pd.DatetimeIndex(tp).dayofweek.to_numpy() if dni is None else dni
    grp = np.where(iskl | (dni > 4), 0, dni + 1)
    r = np.minimum(rv / f, 10.0)
    utp = np.unique(tp)
    m, n = np.ones(len(rv)), np.zeros(len(rv), int)
    for i in range(len(rv)):
        if grp[i] == 0:
            continue
        zn_dat = utp[utp <= date[i]]
        okn = zn_dat[-okno:]
        w = np.isin(tp, okn) & (tp <= date[i]) & (grp > 0)
        g = w & (grp == grp[i])
        if g.any():
            mg = r[g].mean() / r[w].mean()
            m[i], n[i] = 1 + g.sum() / (g.sum() + k) * (mg - 1), int(g.sum())
    return m, n


# ---- известные ответы ----------------------------------------------------------------------------------------------------------------------------
def test_ku_sovpadaet_s_opredeleniem_v_lob_okno_i_styagivanie():
    d, _ = sint(nt=2, nd=90)
    for okno in (30, 504):
        r = KU.sloj_ku(*arr(d)[:4], arr(d)[4], okno=okno)
        m, n = ku_lob(*arr(d), okno=okno)
        np.testing.assert_allclose(r["m"], m, rtol=1e-12)
        assert (r["n"] == n).all()
    r = KU.sloj_ku(*arr(d)[:4], arr(d)[4])
    np.testing.assert_allclose(r["F"], d["f"].to_numpy() * r["m"], rtol=1e-15)


def test_ku_okno_504_dat_na_dlinnom_ryade_i_izvestnyj_otvet():
    d, cal = sint(nt=2, nd=620)
    r = KU.sloj_ku(*arr(d)[:4], arr(d)[4])
    m, n = ku_lob(*arr(d))
    np.testing.assert_allclose(r["m"], m, rtol=1e-11)
    assert (r["n"] == n).all() and n.max() <= 2 * 101  # окно 504 дат цели, 2 бумаги: в группе ≤ 101 даты ·  2 строки
    dd = d["date"].to_numpy("datetime64[ns]")
    i = int(np.flatnonzero((d["ticker"] == 0).to_numpy() & (dd == np.datetime64(cal[600])))[0])
    g = r["grp"][i]
    nn = n[i]
    # аналитически: rv/f = c[день] без шума → среднее группы c[g], среднее всех групп окна — взвешенное по числу строк групп в окне; здесь счёт групп в окне — по календарю
    utp = np.unique(d["tp"].to_numpy("datetime64[ns]"))
    okn = utp[utp <= dd[i]][-504:]
    dow = pd.DatetimeIndex(okn).dayofweek.to_numpy()
    cnt = np.array([(dow == k).sum() for k in range(5)])
    esp = (C * cnt).sum() / cnt.sum()
    assert r["m"][i] == pytest.approx(1 + nn / (nn + 100) * (C[g - 1] / esp - 1), rel=1e-12) and nn == 2 * cnt[g - 1]


def test_ku_usechenie_otnosheniya_10():
    d, cal = sint(nt=1, nd=60, c=np.ones(5))
    rv = d["rv"].to_numpy().copy()
    i0 = 3
    rv[i0] = d["f"].to_numpy()[i0] * 1000.0  # одна дата цели с огромным отношением: в оценку входит 10, не 1000
    r = KU.sloj_ku(d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), rv, d["f"].to_numpy(float), d["iskl"].to_numpy(bool))
    g0 = r["grp"][i0]
    j = int(np.flatnonzero((r["grp"] == g0) & (d["date"].to_numpy("datetime64[ns]") > d["tp"].to_numpy("datetime64[ns]")[i0] + np.timedelta64(8, "D")))[0])
    n = r["n"][j]
    nall = int(((d["tp"].to_numpy("datetime64[ns]") <= d["date"].to_numpy("datetime64[ns]")[j]) & (r["grp"] > 0)).sum())
    mg = ((n - 1) + 10.0) / n / (((nall - 1) + 10.0) / nall)
    assert r["m"][j] == pytest.approx(1 + n / (n + 100) * (mg - 1), rel=1e-12)


def test_ku_normirovan_obshchij_uroven_ne_menyaetsya_i_mutaciya_g(monkeypatch):
    d, _ = sint(nt=2, nd=90, c=np.full(5, 2.0))  # rv = 2·f в любой день: распределения по дням недели нет — множитель 1, а общий уровень (2) слой не трогает
    a = arr(d)
    assert (KU.sloj_ku(*a[:4], a[4])["m"] == pytest.approx(1.0, abs=1e-12))
    d2, _ = sint(nt=2, nd=90)
    r = KU.sloj_ku(*arr(d2)[:4], arr(d2)[4])
    sel = r["grp"] > 0
    i = int(np.flatnonzero(sel)[-1])
    j = np.flatnonzero(sel & (d2["date"].to_numpy("datetime64[ns]") == d2["date"].to_numpy("datetime64[ns]")[i]))
    assert np.mean(r["m"][j]) == pytest.approx(1.0, abs=0.05)  # на дату множители вокруг единицы (среднее по группам близко к 1)
    monkeypatch.setattr(KU, "normirovka", lambda sg, sa: sg)  # (г) Ку не нормирован
    bad = KU.sloj_ku(*a[:4], a[4])
    assert bad["m"][-1] > 1.2  # общий уровень 2 попал в множитель (1 + n/(n + 100)·(2 − 1), n — строки группы в окне)
    assert not np.allclose(bad["m"], 1.0, atol=1e-3)


def test_mutaciya_d_den_nedeli_po_date_prognoza(monkeypatch):
    d, _ = sint(nt=3, nd=200, lags=(1, 3, 3))  # цели бумаг через 1 и 3 будних дня: день цели ≠ день даты прогноза и соответствие дат разное
    a = arr(d)
    ok = KU.sloj_ku(*a[:4], a[4])["m"]
    monkeypatch.setattr(KU, "data_dnya", lambda date, tp: date)  # (д) день недели взят по дате прогноза
    bad = KU.sloj_ku(*a[:4], a[4])["m"]
    m, _ = ku_lob(*a)
    np.testing.assert_allclose(ok, m, rtol=1e-12)
    assert np.abs(bad / ok - 1).max() > 0.02 and not np.allclose(bad, m, rtol=1e-6)  # известный ответ эту мутацию не пропускает


def test_ku_stroki_vyhodnyh_sessij_vne_sloya_i_ne_vliyayut():
    d, _ = sint(nt=2, nd=90)
    iskl = np.zeros(len(d), bool)
    iskl[::6] = True
    d["iskl"] = iskl
    a = arr(d)
    r = KU.sloj_ku(*a[:4], a[4])
    assert (r["m"][iskl] == 1.0).all() and (r["grp"][iskl] == 0).all() and (r["n"][iskl] == 0).all()
    m, n = ku_lob(*a)
    np.testing.assert_allclose(r["m"], m, rtol=1e-12)
    d["iskl"] = False
    r2 = KU.sloj_ku(*arr(d)[:4], arr(d)[4])
    assert not np.allclose(r["m"][~iskl], r2["m"][~iskl], rtol=1e-9)  # исключённые строки входят в оценку, если не исключать


def test_ku_subbota_osnovnoj_sessii_vne_sloya():
    d, _ = sint(nt=1, nd=30)
    d["tp"] = d["tp"].where(d.index != 10, pd.Timestamp("2022-01-29"))  # цель — суббота
    a = arr(d)
    r = KU.sloj_ku(*a[:4], a[4])
    assert r["grp"][10] == 0 and r["m"][10] == 1.0


# ---- утечка -----------------------------------------------------------------------------------------------------------------------------------
def test_ku_ne_menyaetsya_pri_podmene_rv_s_tp_bolshe_d_i_mutaciya_a(monkeypatch):
    d, cal = sint(nt=3, nd=250, lags=(3, 1, 3))
    date, tp, rv, f, iskl = arr(d)

    def raznost(kontrol=False):
        base, out = KU.sloj_ku(date, tp, rv, f, iskl, kontrol)["F"], 0.0
        for dd in (cal[120], cal[200]):  # две даты
            dd = np.datetime64(dd)
            rv2 = np.where(tp > dd, rv * 3.7, rv)
            b = KU.sloj_ku(date, tp, rv2, f, iskl, kontrol)["F"]
            out = max(out, float(np.abs(base[date <= dd] - b[date <= dd]).max()))
        return out

    assert raznost() == 0.0 and raznost(True) == 0.0
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda t, x: np.searchsorted(t, np.asarray(x) + np.timedelta64(30, "D"), side="right"))  # (а) в оценку входят строки с tp до d + 30 дней
    assert raznost() > 1e-9


# ---- контроль --------------------------------------------------------------------------------------------------------------------------------
def test_kontrol_perestanovka_metok_ostayutsya_chastoty_i_privyazka_k_dnyu_razrushena():
    d, _ = sint(nt=3, nd=300)
    date, tp = d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]")
    iskl = np.zeros(len(d), bool)
    iskl[::9] = True
    g0, g1 = KU.gruppy(date, tp, iskl), KU.gruppy(date, tp, iskl, True)
    assert (g1 == KU.gruppy(date, tp, iskl, True)).all() and not (g1 == KU.gruppy(date, tp, iskl, True, seed=1)).all()  # одно зерно — одна перестановка
    assert (g1[iskl] == 0).all() and ((g1 > 0) == (g0 > 0)).all()  # исключённые строки и не будни остаются вне слоя
    z0, z1 = KU.gruppy(date, tp, np.zeros(len(d), bool)), KU.gruppy(date, tp, np.zeros(len(d), bool), True)
    u, inv = np.unique(tp, return_inverse=True)
    inv = inv.reshape(-1)
    lab0 = np.array([z0[inv == k][0] for k in range(len(u))])
    lab1 = np.array([z1[inv == k][0] for k in range(len(u))])
    assert all(len(set(z1[inv == k])) == 1 for k in range(len(u)))  # метка — свойство даты цели: одна на дату
    assert sorted(lab1) == sorted(lab0)  # те же частоты меток
    assert (lab1 != lab0).mean() > 0.5  # привязка метки к дню недели разрушена


def test_kontrol_ne_vidit_dnya_nedeli_vyigrysh_ischezaet():
    """На синтетике, где rv/f задано днём недели цели, настоящий Ку снижает QLIKE, контроль — нет."""
    d, _ = sint(nt=3, nd=620, c=np.array([0.6, 1.0, 1.0, 1.0, 1.9]))
    date, tp, rv, f, iskl = arr(d)
    q = lambda F: float(np.mean(rv / F - np.log(rv / F) - 1)[()])  # noqa: E731
    base, ku, kk = f, KU.sloj_ku(date, tp, rv, f, iskl)["F"], KU.sloj_ku(date, tp, rv, f, iskl, True)["F"]
    pozdno = date >= np.datetime64("2023-06-01")
    L = lambda F: float(np.mean((rv / F - np.log(rv / F) - 1)[pozdno]))  # noqa: E731
    assert L(ku) < L(base) - 0.01 and L(kk) > L(base) - 0.002  # настоящий выигрыш есть, у контроля его нет
    assert q(ku) < q(base)


# ---- плохие входы ----------------------------------------------------------------------------------------------------------------------------
def test_ku_plohie_vhody_i_pustaya_lenta():
    d, _ = sint(nt=1, nd=30)
    for bad in ({"rv": 0.0}, {"rv": -1.0}, {"rv": np.nan}, {"f": 0.0}, {"f": np.nan}):
        d2 = d.copy()
        d2.loc[3, list(bad)] = list(bad.values())
        with pytest.raises(ValueError):
            KU.sloj_ku(*arr(d2)[:4], arr(d2)[4])
    e = KU.sloj_ku(*(x[:0] for x in arr(d)))
    assert len(e["F"]) == 0 and len(e["m"]) == 0
    r = KU.sloj_ku(*arr(d)[:4], np.ones(len(d), bool))  # все строки вне слоя — множитель 1
    assert (r["m"] == 1.0).all()
