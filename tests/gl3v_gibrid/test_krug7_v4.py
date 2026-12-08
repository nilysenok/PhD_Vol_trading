"""Круг 7 (Z10, К10): слой В4 — множитель ячейки В2 с априором из рабочих суббот. Известные ответы на синтетике (расчёт «в лоб»: априор a = 1 + n/(n + 30)·(r̄ − 1) по известным строкам рабочих суббот;
В2, где «1» в обоих стягиваниях заменена a), «В4 без априора = В2», «множитель на d не меняется при подмене rv со строк tp > d и календаря строк date > d», мутации (в) априор не замещается оценкой В2,
(г) рабочая суббота определена по датам после d, (а) в оценку входит строка tp > d; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_v as V, pravila_v4 as V4, smes as S

RATIO = {"rab": 2.0, 1: 1.5, 2: 3.0, 3: 2.5}  # rv/f: цель в рабочую субботу; ячейки (1,0), (0,1), (1,1)


def vyh_dnya(day: pd.Timestamp) -> float:
    """Сессия выходного дня: воскресенье; суббота — в нечётные недели (чётные недели — рабочая суббота)."""
    return float(day.dayofweek == 6 or (day.dayofweek == 5 and (day.isocalendar()[1] % 2 == 1)))


def sint(nt=3, nd=260, lag=2, seed=0, start="2025-01-06"):
    """nt бумаг × календарные даты подряд (7 дней в неделю); цель — через lag дней; rv/f — по ячейке и «цель в рабочую субботу» (без шума), множитель бумаги (1 + 0,1·i)."""
    cal = pd.date_range(start, periods=nd + lag)
    rng, rows = np.random.default_rng(seed), []
    for i in range(nt):
        for j in range(nd):
            d, t = cal[j], cal[j + lag]
            vd, vt = vyh_dnya(d), vyh_dnya(t)
            kod = int(V.nomer_yacheyki([vd], [vt])[0])
            rab = t.dayofweek == 5 and vt == 0
            f = 1e-4 * np.exp(rng.normal(0, 0.2))
            r = RATIO["rab"] if rab else RATIO.get(kod, 1.0)
            rows.append(dict(ticker=i, date=d, tp=t, f=f, rv=f * r * (1 + 0.1 * i), vyh_d=vd, vyh_tp=vt))
    return pd.DataFrame(rows)


def arr(d):
    return d["ticker"].to_numpy(), d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["f"].to_numpy(float), d["vyh_d"].to_numpy(float), d["vyh_tp"].to_numpy(float)


def v4_lob(ti, date, tp, rv, f, vd, vt, k=30):
    """Определение «в лоб»: a — по известным строкам рабочих суббот (по цели; для ячеек 1 и 3 — по дате прогноза), m — В2 с a вместо 1 в обоих стягиваниях."""
    n = len(rv)
    yach = V.nomer_yacheyki(vd, vt)
    sat_d = (pd.DatetimeIndex(date).dayofweek == 5) & (vd == 0)
    sat_t = (pd.DatetimeIndex(tp).dayofweek == 5) & (vt == 0)
    m, a_out, nyach_out = np.ones(n), np.ones(n), np.zeros(n, int)
    for i in range(n):
        if yach[i] == 0:
            continue
        fl = sat_d if yach[i] in (1, 3) else sat_t
        zs = fl & (tp <= date[i])
        ns = int(zs.sum())
        a = 1.0 + ns / (ns + k) * (np.mean(rv[zs] / f[zs]) - 1.0) if ns else 1.0
        zn = (yach == yach[i]) & (tp <= date[i])
        nn, nb = int(zn.sum()), int((zn & (ti == ti[i])).sum())
        if nn:
            sred = np.mean([np.mean(rv[zn & (ti == t)] / f[zn & (ti == t)]) for t in np.unique(ti[zn])])
            mo = a + nn / (nn + k) * (sred - a)
        else:
            mo = a
        svoj = np.mean(rv[zn & (ti == ti[i])] / f[zn & (ti == ti[i])]) if nb else mo
        m[i], a_out[i], nyach_out[i] = mo + nb / (nb + k) * (svoj - mo), a, nn
    return m, a_out, nyach_out


# ---- рабочая суббота и априор ----------------------------------------------------------------------------------------------------------------
def test_rabochaya_subbota_izvestnyj_otvet():
    dni = pd.to_datetime(["2025-03-08", "2025-03-08", "2025-03-09", "2025-03-10", "2025-03-15"])  # сб, сб, вс, пн, сб
    r = V4.rabochaya_subbota(dni.to_numpy("datetime64[ns]"), [0, 1, 0, 0, 0])
    assert list(r) == [True, False, False, False, True]  # суббота с vyh = 0 — рабочая; воскресенье и будни — нет


def test_apriory_izvestnyj_otvet_tolko_izvestnye_stroki():
    d = sint(nt=2, nd=120)
    ti, date, tp, rv, f, vd, vt = arr(d)
    fl = V4.rabochaya_subbota(tp, vt)
    a, n = V4.apriory(date, tp, rv, f, fl)
    for i in (5, 60, 150, len(d) - 1):
        zs = fl & (tp <= date[i])
        ns = int(zs.sum())
        assert n[i] == ns
        ozhid = 1.0 + ns / (ns + 30) * (np.mean(rv[zs] / f[zs]) - 1.0) if ns else 1.0
        assert a[i] == pytest.approx(ozhid, rel=1e-12)
    assert n[0] == 0 and a[0] == 1.0  # нет известных строк — a = 1


# ---- множитель ---------------------------------------------------------------------------------------------------------------------------------
def test_v4_sovpadaet_s_opredeleniem_v_lob():
    d = sint(nt=3, nd=200)
    ti, date, tp, rv, f, vd, vt = arr(d)
    r = V4.mnozhiteli_v4(ti, date, tp, rv, f, vd, vt)
    m, a, ny = v4_lob(ti, date, tp, rv, f, vd, vt)
    np.testing.assert_allclose(r["m"], m, rtol=1e-12)
    np.testing.assert_allclose(r["a"], a, rtol=1e-12)
    assert (r["n_yach"] == ny).all()
    assert (r["m"][r["yach"] == 0] == 1.0).all()
    assert np.abs(r["a"] - 1.0).max() > 0.2  # априор в данных не пуст — тест различает слои


def test_v4_do_nakopleniya_stroki_yachejki_ravno_apriory_a_s_nakopleniem_ravno_v2():
    d = sint(nt=3, nd=300)
    ti, date, tp, rv, f, vd, vt = arr(d)
    r = V4.mnozhiteli_v4(ti, date, tp, rv, f, vd, vt)
    pust = (r["yach"] > 0) & (r["n_yach"] == 0)
    assert pust.any() and np.allclose(r["m"][pust], r["a"][pust], rtol=1e-12)  # строк ячейки ещё нет — m = a
    pozdno = (r["yach"] > 0) & (r["n_yach"] > 150)
    assert pozdno.any() and (np.abs(r["m"] - r["m_v2"])[pozdno] <= 0.15 * np.abs(r["a"] - 1.0)[pozdno] + 1e-12).all()  # априор вытеснен оценкой В2


def test_v4_bez_rabochih_subbot_ravno_v2():
    d = sint(nt=3, nd=200)
    d["vyh_tp"] = np.where(pd.DatetimeIndex(d["tp"]).dayofweek == 5, 1.0, d["vyh_tp"])  # все субботы — выходные сессии: рабочих нет
    d["vyh_d"] = np.where(pd.DatetimeIndex(d["date"]).dayofweek == 5, 1.0, d["vyh_d"])
    ti, date, tp, rv, f, vd, vt = arr(d)
    r = V4.mnozhiteli_v4(ti, date, tp, rv, f, vd, vt)
    assert (r["a"] == 1.0).all() and (r["n_subbot"] == 0).all()
    np.testing.assert_allclose(r["m"], r["m_v2"], rtol=1e-14)


def test_stroki_iskl_ne_vhodyat_v_ocenku_yachejki():
    d = sint(nt=2, nd=150)
    ti, date, tp, rv, f, vd, vt = arr(d)
    iskl = (np.arange(len(d)) % 7 == 0)
    a = V4.mnozhiteli_v4(ti, date, tp, rv, f, vd, vt, iskl)
    rv2 = rv.copy()
    rv2[iskl] *= 5.0  # исключённые строки (ДВ) — искажённый rv не должен менять оценку В2 по прочим строкам
    b = V4.mnozhiteli_v4(ti, date, tp, rv2, f, vd, vt, iskl)
    np.testing.assert_allclose(a["m_v2"], b["m_v2"], rtol=1e-12)


def test_v4_plohie_vhody():
    d = sint(nt=2, nd=40)
    ti, date, tp, rv, f, vd, vt = arr(d)
    for rv_bad, f_bad in ((np.where(np.arange(len(rv)) == 3, 0.0, rv), f), (np.where(np.arange(len(rv)) == 3, np.nan, rv), f), (rv, np.where(np.arange(len(f)) == 3, -1.0, f))):
        with pytest.raises(ValueError):
            V4.mnozhiteli_v4(ti, date, tp, rv_bad, f_bad, vd, vt)
    with pytest.raises(ValueError):
        V4.mnozhiteli_v4(ti, date, tp, rv, f, np.where(np.arange(len(vd)) == 2, 0.5, vd), vt)  # признак не 0/1
    r = V4.mnozhiteli_v4(ti[:0], date[:0], tp[:0], rv[:0], f[:0], vd[:0], vt[:0])
    assert len(r["m"]) == 0


# ---- утечка и мутации --------------------------------------------------------------------------------------------------------------------------
def podmena(d, D):
    """rv со строк tp > D ×3,7; календарь (признак выходной сессии) строк date > D — перевёрнут. Календарь строк date ≤ D не трогаем: он известен заранее."""
    d2 = d.copy()
    d2.loc[d2["tp"] > D, "rv"] *= 3.7
    for c in ("vyh_d", "vyh_tp"):
        d2.loc[d2["date"] > D, c] = 1.0 - d2.loc[d2["date"] > D, c]
    return d2


def utechka(d, daty):
    ti, date, tp, rv, f, vd, vt = arr(d)
    base, out = V4.mnozhiteli_v4(ti, date, tp, rv, f, vd, vt), 0.0
    for D in daty:
        D = pd.Timestamp(D)
        b = V4.mnozhiteli_v4(*arr(podmena(d, D)))
        ok = date <= np.datetime64(D)
        out = max(out, float(np.abs(base["m"][ok] - b["m"][ok]).max()), float(np.abs(base["a"][ok] - b["a"][ok]).max()))
    return out


DATY = ("2025-05-14", "2025-08-20")  # среда (между рабочей субботой 10.05 и воскресеньем) и середина лета


def test_utechka_v4_ne_zavisit_ot_budushchego():
    assert utechka(sint(nt=3, nd=260), DATY) == 0.0  # m и a на d не меняются при подмене rv (tp > d) и календаря строк date > d


def test_mutaciya_a_stroka_tp_posle_d_v_ocenke_vidna(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(10, "D"), side="right"))
        assert utechka(sint(nt=3, nd=260), DATY) > 1e-9


def test_mutaciya_v_apriory_ne_zameshchaetsya_ocenkoj_v2_vidna(monkeypatch):
    d = sint(nt=3, nd=300)
    ti, date, tp, rv, f, vd, vt = arr(d)
    m_lob = v4_lob(ti, date, tp, rv, f, vd, vt)[0]
    with monkeypatch.context() as mp:
        mp.setattr(V4, "popravka", lambda a, n_yach, nb: np.asarray(a, float) - 1.0)  # априор добавляется без затухания
        bad = V4.mnozhiteli_v4(ti, date, tp, rv, f, vd, vt)["m"]
    assert np.abs(bad - m_lob).max() > 0.1


def test_mutaciya_g_rabochaya_subbota_po_datam_posle_d_vidna(monkeypatch):
    """Мутация: суббота считается рабочей по признаку той же субботы следующей недели (дата позже d). Настоящее определение смотрит только на признак самой даты."""
    d = sint(nt=3, nd=260)

    def s_zaglyadom(rows):
        tab = dict(zip(pd.DatetimeIndex(rows["date"]), rows["vyh_d"]))

        def f(day, vyh):
            dd = pd.DatetimeIndex(np.asarray(day, "datetime64[ns]"))
            sled = np.array([tab.get(x + pd.Timedelta(days=7), v) for x, v in zip(dd, np.asarray(vyh, float))])
            return (dd.dayofweek.to_numpy() == 5) & (sled == 0)
        return f

    def raschet(rows, D, mut):
        with monkeypatch.context() as mp:
            if mut:
                mp.setattr(V4, "rabochaya_subbota", s_zaglyadom(rows))
            return V4.mnozhiteli_v4(*arr(rows))

    D = pd.Timestamp("2025-05-22")  # четверг: строки с датой D имеют цель в субботу 24.05 (выходную), рабочая суббота 17.05 уже известна, а признак 24.05 (дата позже D) подменён
    ok = d["date"].to_numpy("datetime64[ns]") <= np.datetime64(D)
    razn = {mut: float(np.abs(raschet(d, D, mut)["a"][ok] - raschet(podmena(d, D), D, mut)["a"][ok]).max()) for mut in (False, True)}
    assert razn[False] == 0.0  # настоящее определение: подмена дат позже d ничего не меняет
    assert razn[True] > 1e-9  # мутация по датам позже d — меняет априор на строках до d
