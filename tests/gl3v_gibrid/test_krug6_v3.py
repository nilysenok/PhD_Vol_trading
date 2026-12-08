"""Круг 6 (Z09, К09): слой В3 — ячейки сессий выходного дня по дню недели цели и даты прогноза. Известные ответы на синтетике (расчёт «в лоб» по определению), код ячейки,
совпадение с В2 без дополнения, исключение строк (ДВ) из оценки, мутация «день недели по другой дате», плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_dv as DV, pravila_v as V, pravila_v2 as V2, pravila_v3 as V3

RATIO = {206: 1.5, 207: 2.5, 160: 1.8, 170: 2.2}  # rv/f по коду ячейки (лаг 2 дня: пт → вс, чт → сб, сб → пн, вс → вт)


def sint_vyh(nt=3, nd=150, lags=(2, 2, 3), seed=0):
    """nt бумаг × календарные даты подряд (7 дней в неделю) с 03.03.2025; цель — дата + лаг бумаги (2, 2, 3 дня: одна цель приходит от разных дат); vyh — суббота или воскресенье; rv/f задано кодом ячейки В3 и бумагой (без шума)."""
    cal = pd.date_range("2025-03-03", periods=nd + max(lags))
    rng, rows = np.random.default_rng(seed), []
    for i in range(nt):
        for j in range(nd):
            d, t = cal[j], cal[j + lags[i % len(lags)]]
            vd, vt = float(d.dayofweek >= 5), float(t.dayofweek >= 5)
            kod = int(V3.kod_yachejki([d], [t], [vd], [vt])[0])
            f = 1e-4 * np.exp(rng.normal(0, 0.2))
            rows.append(dict(ticker=i, date=d, tp=t, f=f, rv=f * RATIO.get(kod, 1.0) * (1 + 0.1 * i), vyh_d=vd, vyh_tp=vt, kod=kod))
    return pd.DataFrame(rows)


def arr(d):
    return d["ticker"].to_numpy(), d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["f"].to_numpy(float)


def v_lob(ti, date, tp, rv, f, kod, iskl=None, k=30, kb=30):
    """Определение «в лоб»: известные строки той же ячейки (tp ≤ d, кроме исключённых); общий — среднее средних по бумагам, n/(n + k); бумаги — к общему, n_б/(n_б + kb)."""
    n = len(rv)
    m, nbo, mo = np.ones(n), np.zeros(n, int), np.ones(n)
    iskl = np.zeros(n, bool) if iskl is None else np.asarray(iskl, bool)
    for i in range(n):
        if kod[i] == 0:
            continue
        zn = (kod == kod[i]) & (tp <= date[i]) & ~iskl
        if not zn.any():
            continue
        s = {t: np.mean(rv[zn & (ti == t)] / f[zn & (ti == t)]) for t in np.unique(ti[zn])}
        nn, nb = int(zn.sum()), int((zn & (ti == ti[i])).sum())
        mo[i] = 1 + nn / (nn + k) * (np.mean(list(s.values())) - 1)
        m[i] = mo[i] + nb / (nb + kb) * (s.get(ti[i], mo[i]) - mo[i])
        nbo[i] = nb
    return m, nbo, mo


# ---- код ячейки -------------------------------------------------------------------------------------------------------------------------------
def test_kod_yachejki_izvestnyj_otvet():
    d = pd.to_datetime(["2025-07-04", "2025-07-04", "2025-07-05", "2025-07-05", "2025-07-06", "2025-07-02"])  # пт, пт, сб, сб, вс, ср
    t = pd.to_datetime(["2025-07-05", "2025-07-06", "2025-07-06", "2025-07-07", "2025-07-07", "2025-07-03"])  # сб, вс, вс, пн, пн, чт
    vd, vt = [0, 0, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]
    kod = V3.kod_yachejki(d, t, vd, vt)
    assert kod.tolist() == [206, 207, 367, 160, 170, 0]  # номер·100 + (день даты + 1)·10 + (день цели + 1); суббота — 5 → 6, воскресенье — 6 → 7


def test_kod_yachejki_plohie_priznaki():
    d = pd.to_datetime(["2025-07-04"])
    with pytest.raises(ValueError):
        V3.kod_yachejki(d, d + pd.Timedelta(days=1), [2.0], [0.0])


# ---- множитель: известные ответы ---------------------------------------------------------------------------------------------------------------
def test_v3_sovpadaet_s_opredeleniem_v_lob_i_den_nedeli_razdelyaet_yachejku():
    d = sint_vyh()
    ti, date, tp, rv, f = arr(d)
    r = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"])
    kod = d["kod"].to_numpy()
    assert (r["kod"] == kod).all() and set(kod[kod > 0]) == set(RATIO)  # ячейка (0,1) разделена на сб и вс, (1,0) — по дню даты прогноза
    m, nb, mo = v_lob(ti, date, tp, rv, f, kod)
    np.testing.assert_allclose(r["m"], m, rtol=1e-12)
    np.testing.assert_allclose(r["m_ob"], mo, rtol=1e-12)
    assert (r["nb"] == nb).all()
    i = int(np.flatnonzero((kod == 206) & (ti == 0))[-1])  # аналитически: общий — 1 + n/(n + 30)·(среднее по бумагам 1,5·(1 + 0,1·i) − 1)
    n = int(((kod == 206) & (tp <= date[i])).sum())
    assert r["m_ob"][i] == pytest.approx(1 + n / (n + 30) * (1.5 * np.mean([1.0, 1.1, 1.2]) - 1))
    assert r["m"][(kod == 206)][-1] > 1.0 and (r["m"][kod == 0] == 1.0).all()  # вне ячеек множитель 1


def test_v3_otlichaetsya_ot_v2_i_bez_dopolneniya_ravno_v2():
    d = sint_vyh()
    ti, date, tp, rv, f = arr(d)
    r3 = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"])
    r2 = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"], podyach=False)
    ref = V2.mnozhiteli_bumag(ti, date, tp, rv, f, V.nomer_yacheyki(d["vyh_d"], d["vyh_tp"]))
    for a, b in zip((r2["m"], r2["nb"], r2["m_ob"]), ref):
        assert (a == b).all()  # без дополнения и без исключений — В2 побитово
    assert np.abs(r3["m"] / r2["m"] - 1).max() > 0.05  # день недели меняет множитель: сб и вс в одной ячейке В2 смешаны


def test_stroki_iskl_ne_vhodyat_v_ocenku_no_poluchayut_mnozhitel():
    d = sint_vyh()
    ti, date, tp, rv, f = arr(d)
    kod = d["kod"].to_numpy()
    iskl = np.zeros(len(d), bool)
    iskl[np.flatnonzero(kod == 206)[::4]] = True
    r = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"], iskl)
    m, nb, mo = v_lob(ti, date, tp, rv, f, kod, iskl)
    np.testing.assert_allclose(r["m"], m, rtol=1e-12)  # множитель для исключённых строк посчитан (строки не известны сами себе)
    assert (r["m"][iskl] != 1.0).any()
    keep = ~iskl  # те же множители у остальных строк, если исключённых строк в ленте нет совсем
    r2 = V3.mnozhiteli_v3(ti[keep], date[keep], tp[keep], rv[keep], f[keep], d["vyh_d"][keep], d["vyh_tp"][keep])
    np.testing.assert_allclose(r["m"][keep], r2["m"], rtol=1e-12)


def test_v3_izvestnye_tolko_tp_ne_pozzhe_d():
    d = sint_vyh()
    ti, date, tp, rv, f = arr(d)
    r = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"])
    i = int(np.flatnonzero(d["kod"] == 207)[0])
    assert r["nb"][i] == 0 and r["m"][i] == 1.0  # первая строка ячейки: известных строк нет


def test_mutaciya_den_nedeli_po_date_prognoza_vidna(monkeypatch):
    d = sint_vyh()
    ti, date, tp, rv, f = arr(d)
    kod = d["kod"].to_numpy()
    ok = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"])["m"]
    monkeypatch.setattr(V3, "den_celi", lambda date, tp: pd.DatetimeIndex(np.asarray(date, "datetime64[ns]")).dayofweek.to_numpy())  # (д) день недели по дате прогноза вместо даты цели
    bad = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"])
    assert (bad["kod"] != kod).any() and np.abs(bad["m"] / ok - 1).max() > 0.05
    assert not np.allclose(bad["m"], v_lob(ti, date, tp, rv, f, kod)[0], rtol=1e-6)  # известный ответ эту мутацию не пропускает


# ---- плохие входы ----------------------------------------------------------------------------------------------------------------------------
def test_v3_plohie_vhody():
    d = sint_vyh(nd=40)
    for bad in ({"rv": 0.0}, {"rv": -1.0}, {"rv": np.nan}, {"f": 0.0}, {"f": np.nan}):
        d2 = d.copy()
        d2.loc[5, list(bad)] = list(bad.values())
        with pytest.raises(ValueError):
            V3.mnozhiteli_v3(*arr(d2), d2["vyh_d"], d2["vyh_tp"])
    e = V3.mnozhiteli_v3(*(x[:0] for x in arr(d)), d["vyh_d"][:0], d["vyh_tp"][:0])  # пустая лента — пустой результат
    assert len(e["m"]) == 0 and len(e["kod"]) == 0
    assert (V3.mnozhiteli_v3(*arr(d.assign(vyh_d=0.0, vyh_tp=0.0)), np.zeros(len(d)), np.zeros(len(d)))["m"] == 1.0).all()  # выходных сессий нет — слой пуст


def test_v3_ne_menyaetsya_pri_podmene_rv_s_tp_bolshe_d_i_mutaciya_a(monkeypatch):
    d = sint_vyh()
    ti, date, tp, rv, f = arr(d)
    a = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"], d["kod"].to_numpy() == 206)["m"]

    def raznost():
        out = 0.0
        for dd in ("2025-05-04", "2025-06-14"):  # воскресенье и суббота (даты выходных сессий)
            dd = np.datetime64(pd.Timestamp(dd))
            rv2 = np.where(tp > dd, rv * 3.7, rv)
            b = V3.mnozhiteli_v3(ti, date, tp, rv2, f, d["vyh_d"], d["vyh_tp"], d["kod"].to_numpy() == 206)["m"]
            out = max(out, float(np.abs(a[date <= dd] - b[date <= dd]).max()))
        return out

    assert raznost() == 0.0
    from models_v2.gl3v.gibrid import smes as S
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda t, x: np.searchsorted(t, np.asarray(x) + np.timedelta64(30, "D"), side="right"))  # (а) в оценку входят строки с tp до d + 30 дней
    assert raznost() > 1e-9
    assert DV.NIKOGDA > np.datetime64("2030-01-01")
