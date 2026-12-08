"""Круг 5 (Z08, К08): общий уровень У и календарный слой К — известные ответы на синтетике (медленная эталонная реализация по определению), события даты цели (перерыв ≥ 4 дней,
1–10 января, третий четверг; остановка 28.02–23.03.2022), «прогноз на d не меняется при подмене rv со строк tp > d», перебор, мутации (а) строка tp > d в оценке,
(в) событие по дате d вместо даты цели, (г) второй множитель К не по остаткам, (д) третий четверг посчитан неверно; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import metr, pravila_k as K, pravila_u as U, pravila_v as V, smes as S

# даты квартальной экспирации фьючерсов MOEX 2019–2021 — `data/calendar/expirations.csv` (тип «план», источник — ISS MOEX, правило «третий четверг» сверено 2019–2026)
EKSPIRACIYA_2019_2021 = ["2019-03-21", "2019-06-20", "2019-09-19", "2019-12-19", "2020-03-19", "2020-06-18", "2020-09-17", "2020-12-17", "2021-03-18", "2021-06-17", "2021-09-16", "2021-12-16"]


def sdvig_30(tp, d):
    return np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right")


def sint(nt=3, start="2018-12-03", end="2019-07-31", prazdniki=("2019-01-01", "2019-01-02", "2019-01-03", "2019-01-04", "2019-01-07", "2019-01-08", "2019-05-01", "2019-05-02", "2019-05-03"), seed=0,
         cdow=(1.2, 1.0, 0.9, 1.3, 1.1), cev=(1.0, 1.4, 1.2, 1.5)):
    """nt бумаг × торговые даты (будни без праздников); rv = f·c[день недели цели]·e[событие цели] точно (без шума); календарь событий — независимая простая реализация."""
    cal = pd.bdate_range(start, end).difference(pd.to_datetime(list(prazdniki)))
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(nt):
        for j in range(len(cal) - 1):
            f = 1e-4 * np.exp(rng.normal(0, 0.2))
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], f=f))
    d = pd.DataFrame(rows)
    sob = np.array([sobytie_prostoe(t, cal) for t in d["tp"]])
    d["rv"] = d["f"] * np.array(cdow)[d["tp"].dt.dayofweek.to_numpy()] * np.array(cev)[sob]
    d["sob"] = sob
    return d, cal


def sobytie_prostoe(t, cal):
    """Независимая реализация события даты цели: перерыв (≥ 4 дней с предыдущей торговой даты), 1–10 января, третий четверг квартального месяца."""
    i = list(cal).index(t)
    if i > 0 and (t - cal[i - 1]).days >= 4:
        return 1
    if t.month == 1 and t.day <= 10:
        return 2
    return 3 if (t.weekday() == 3 and t.month in (3, 6, 9, 12) and 15 <= t.day <= 21) else 0


def mnozhitel_etalon(ti, date, tp, rv, f, grp, k):
    """Определение «в лоб»: для каждой строки — известные (tp ≤ d) строки той же группы, средние rv/f по бумагам, среднее по бумагам, стягивание n/(n + k)."""
    n = len(rv)
    m, cnt = np.ones(n), np.zeros(n, int)
    for i in range(n):
        if grp[i] == 0:
            continue
        zn = (grp == grp[i]) & (tp <= date[i])
        if not zn.any():
            continue
        sr = [np.mean(rv[zn & (ti == t)] / f[zn & (ti == t)]) for t in np.unique(ti[zn])]
        cnt[i] = zn.sum()
        m[i] = 1 + cnt[i] / (cnt[i] + k) * (np.mean(sr) - 1)
    return m, cnt


def arr(d):
    return d["ticker"].to_numpy(), d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["f"].to_numpy(float)


# ---- У ------------------------------------------------------------------------------------------------------------------------------------------
def test_u_izvestnyj_otvet_ves_po_bumagam_a_ne_po_strokam_i_styagivanie():
    cal = pd.bdate_range("2019-01-01", periods=40)
    rows = [dict(ticker=0, date=cal[j], tp=cal[j + 1], f=1.0, rv=2.0) for j in range(30)] + [dict(ticker=1, date=cal[j], tp=cal[j + 1], f=1.0, rv=8.0) for j in (0, 1, 29)]  # у бумаги 1 строка даты 29 — цель в будущем
    d = pd.DataFrame(rows)
    ti, date, tp, rv, f = arr(d)
    m, n = U.mnozhitel_u(ti, date, tp, rv, f)
    i = int(np.flatnonzero((d["ticker"] == 0) & (d["date"] == cal[29]))[0])  # к 29-й дате известны 29 строк бумаги 0 (tp ≤ d) и обе строки бумаги 1
    assert n[i] == 29 + 2
    assert m[i] == pytest.approx(1 + 31 / (31 + 1000) * ((2.0 + 8.0) / 2 - 1))  # (2 + 8)/2 = 5, а не среднее по строкам (2·29 + 8·2)/31 = 2,39
    assert n[0] == 0 and m[0] == 1.0  # нет известных строк — множитель 1
    assert (m == m[i]).sum() >= 2 and (m[d["date"] == cal[29]] == m[i]).all()  # на дату один множитель для всех бумаг


def test_u_sovpadaet_s_opredeleniem_v_lob_i_perebor():
    d, _ = sint(nt=4)
    ti, date, tp, rv, f = arr(d)
    m, n = U.mnozhitel_u(ti, date, tp, rv, f)
    me, ne = mnozhitel_etalon(ti, date, tp, rv, f, np.ones(len(d), int), U.K_STYAG_U)
    np.testing.assert_allclose(m, me, rtol=1e-12)
    assert (n == ne).all()
    # честная половина: без стягивания множитель — минимум взвешенного QLIKE (вес строки 1/(P·n бумаги)) среди 4000 значений
    ti2, date2, tp2, rv2, f2 = arr(d)
    mm = U.mnozhitel_u(ti2, date2, tp2, rv2, f2, 1e-12)[0]
    i = len(d) - 1
    zn = tp2 <= date2[i]
    w = np.array([1 / (len(np.unique(ti2[zn])) * (zn & (ti2 == t)).sum()) for t in ti2[zn]])
    L = lambda c: float(np.sum(w * metr.qlike(c * f2[zn], rv2[zn])))  # noqa: E731
    grid = np.linspace(0.5, 2.5, 4000)
    assert L(mm[i]) <= min(L(c) for c in grid) + 1e-12


def test_u_perevernutyj_znak_otnosheniya_lovitsya():
    cal = pd.bdate_range("2019-01-01", periods=30)
    d = pd.DataFrame([dict(ticker=0, date=cal[j], tp=cal[j + 1], f=1.0, rv=2.0) for j in range(25)])
    ti, date, tp, rv, f = arr(d)
    m = U.mnozhitel_u(ti, date, tp, rv, f)[0]
    assert m[-1] > 1.0  # rv > f: множитель выше единицы (f/rv дал бы ниже)


def test_u_plohie_vhody():
    cal = pd.bdate_range("2019-01-01", periods=10)
    d = pd.DataFrame([dict(ticker=0, date=cal[j], tp=cal[j + 1], f=1.0, rv=2.0) for j in range(8)])
    ti, date, tp, rv, f = arr(d)
    for bad in ({"rv": 0.0}, {"rv": -1.0}, {"rv": np.nan}, {"f": 0.0}, {"f": np.nan}):
        d2 = d.copy()
        d2.loc[3, list(bad)] = list(bad.values())
        with pytest.raises(ValueError):
            U.mnozhitel_u(*arr(d2))
    m, n = U.mnozhitel_u(ti[:0], date[:0], tp[:0], rv[:0], f[:0])  # пустая лента — пустой результат, не падение
    assert len(m) == 0 and len(n) == 0


def test_u_ne_menyaetsya_pri_podmene_rv_s_tp_bolshe_d_i_mutaciya_a(monkeypatch):
    d, cal = sint(nt=4)
    ti, date, tp, rv, f = arr(d)
    base = U.mnozhitel_u(ti, date, tp, rv, f)[0]

    def razn(dd):
        rv2 = np.where(tp > np.datetime64(dd), rv * 3.7, rv)
        ok = date <= np.datetime64(dd)
        return float(np.abs(base[ok] - U.mnozhitel_u(ti, date, tp, rv2, f)[0][ok]).max())

    for dd in (cal[60], cal[110]):
        assert razn(dd) == 0.0
    with monkeypatch.context() as mp:  # (а) в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", sdvig_30)
        base = U.mnozhitel_u(ti, date, tp, rv, f)[0]
        assert razn(cal[110]) > 1e-9


# ---- календарь: события даты цели -------------------------------------------------------------------------------------------------------------
def test_tretij_chetverg_izvestnye_daty_ekspiracii_2019_2021_i_mutaciya_d(monkeypatch):
    dni = pd.date_range("2019-01-01", "2021-12-31")

    def proverit():
        assert sorted(dni[K.tretij_chetverg(dni)].strftime("%Y-%m-%d")) == EKSPIRACIYA_2019_2021

    proverit()
    for oshibka in (lambda d: (d.dayofweek == 3) & d.month.isin((3, 6, 9, 12)) & (d.day >= 8) & (d.day <= 14),  # второй четверг
                    lambda d: (d.dayofweek == 3) & d.month.isin((3, 6, 9, 12)) & (d.day >= 22),  # последний
                    lambda d: (d.dayofweek == 3) & d.month.isin((1, 3, 6, 9, 12)) & (d.day >= 15) & (d.day <= 21),  # лишний квартальный месяц
                    lambda d: (d.dayofweek == 4) & d.month.isin((3, 6, 9, 12)) & (d.day >= 15) & (d.day <= 21)):  # пятница
        with monkeypatch.context() as mp:
            mp.setattr(K, "tretij_chetverg", lambda dt, f=oshibka: np.asarray(f(pd.DatetimeIndex(np.asarray(dt, "datetime64[ns]")))))
            with pytest.raises(AssertionError):
                proverit()


def kal_(*s):
    return pd.to_datetime(list(s)).to_numpy("datetime64[ns]")


def test_sobytiya_pereryv_yanvar_ekspiraciya_i_prioritet():
    kal = kal_("2019-12-30", "2019-12-31", "2020-01-09", "2020-01-10", "2020-01-13", "2020-06-11", "2020-06-17", "2020-06-18", "2020-06-19", "2020-06-22")
    s = dict(zip(pd.DatetimeIndex(kal).strftime("%Y-%m-%d"), K.sobytie(kal, kal)))
    assert s["2019-12-30"] == 0 and s["2019-12-31"] == 0  # первая дата календаря: предыдущей нет
    assert s["2020-01-09"] == 1  # перерыв 9 дней: приоритет перерыва над январём
    assert s["2020-01-10"] == 2 and s["2020-01-13"] == 0  # январь 1–10; 13 января — нет
    assert s["2020-06-17"] == 1  # после 6 дней перерыва
    assert s["2020-06-18"] == 3 and s["2020-06-19"] == 0  # экспирация (третий четверг июня); пятница — нет
    assert s["2020-06-22"] == 0  # понедельник после выходных: перерыв 3 дня < 4
    assert K.sobytie(kal_("2020-06-17"), kal)[0] == 1
    k2 = kal_("2020-06-10", "2020-06-18")  # экспирация после перерыва ≥ 4 дней: перерыв приоритетнее
    assert K.sobytie(k2, k2)[1] == 1


def test_ostanovka_torgov_2022_sobytiem_ne_schitaetsya_a_mutaciya_vidna(monkeypatch):
    kal = kal_("2022-02-22", "2022-02-24", "2022-02-25", "2022-03-24", "2022-03-25", "2022-05-04")
    s = dict(zip(pd.DatetimeIndex(kal).strftime("%Y-%m-%d"), K.sobytie(kal, kal)))
    assert s["2022-02-24"] == 0 and s["2022-03-24"] == 0 and s["2022-03-25"] == 0  # перерыв 27 дней — внеплановая остановка, на дату прогноза неизвестная
    assert s["2022-05-04"] == 1  # плановый перерыв (праздники) событием остаётся
    with monkeypatch.context() as mp:
        mp.setattr(K, "NEPLAN", ())
        assert dict(zip(pd.DatetimeIndex(kal).strftime("%Y-%m-%d"), K.sobytie(kal, kal)))["2022-03-24"] == 1  # без правила остановка считалась бы событием


def test_data_vne_kalendarya_otkaz():
    with pytest.raises(ValueError):
        K.pereryv_izvesten(kal_("2020-06-19"), kal_("2020-06-17", "2020-06-18"))


def test_sdvig_kontrolya_na_tri_torgovyh_dnya_nazad_i_nachalo_kalendarya():
    kal = kal_("2020-06-15", "2020-06-16", "2020-06-17", "2020-06-18", "2020-06-19", "2020-06-22")
    r = pd.DatetimeIndex(K.sdvinut(kal, kal, 3)).strftime("%Y-%m-%d").tolist()
    assert r == ["2020-06-15", "2020-06-15", "2020-06-15", "2020-06-15", "2020-06-16", "2020-06-17"]  # до начала календаря — первая дата
    d = pd.Series(pd.bdate_range("2019-04-01", periods=12))
    g1, _ = K.gruppy(d.to_numpy("datetime64[ns]"), d.to_numpy("datetime64[ns]"), d.to_numpy("datetime64[ns]"), np.zeros(12, bool), sdvig=3)
    g0, _ = K.gruppy(d.to_numpy("datetime64[ns]"), d.to_numpy("datetime64[ns]"), d.to_numpy("datetime64[ns]"), np.zeros(12, bool))
    assert (g1[3:] == g0[:-3]).all()  # группа дня недели строки — у даты на три дня раньше


# ---- К: множители ----------------------------------------------------------------------------------------------------------------------------
def gruppy_etalon(d):
    return d["tp"].dt.dayofweek.to_numpy() + 1, d["sob"].to_numpy()


def test_k_gruppy_sovpadayut_s_prostoj_realizaciej_i_vyhodnye_vne_sloya():
    d, cal = sint()
    ti, date, tp, rv, f = arr(d)
    ex = np.zeros(len(d), bool)
    ex[::7] = True
    g1, g2 = K.gruppy(date, tp, K.kalendar_dat(date, tp), ex)
    e1, e2 = gruppy_etalon(d)
    assert (g1 == np.where(ex, 0, e1)).all() and (g2 == np.where(ex, 0, e2)).all()
    assert set(np.unique(g2)) == {0, 1, 2, 3}  # в синтетике есть перерывы, январь и экспирация


def test_k_izvestnyj_otvet_pervyj_mnozhitel_dni_nedeli_bez_sobytij():
    d, cal = sint(start="2019-04-01", end="2019-04-30", prazdniki=(), cev=(1, 1, 1, 1))  # апрель: ни перерывов, ни января, ни экспирации
    ti, date, tp, rv, f = arr(d)
    r = K.sloj_k(ti, date, tp, rv, f, np.zeros(len(d), bool))
    assert (r["m2"] == 1.0).all() and (r["g_sob"] == 0).all()
    i = len(d) - 1  # последняя строка бумаги 2: tp — вторник 30.04 (c = 1,0 → множитель 1 + λ·0), берём понедельник 29.04
    j = int(np.flatnonzero((d["ticker"] == 0) & (d["tp"] == "2019-04-29"))[0])
    n_znaet = int(((d["tp"].dt.dayofweek == 0) & (d["tp"] <= d.loc[j, "date"])).sum())  # известные строки группы «пн» на дату строки j (все бумаги)
    assert n_znaet == r["n1"][j] and n_znaet > 0
    assert r["m1"][j] == pytest.approx(1 + n_znaet / (n_znaet + 100) * (1.2 - 1))  # rv/f = 1,2 у всех строк понедельника: стягивание n/(n + 100)
    assert r["F"][j] == pytest.approx(f[j] * r["m1"][j])


def test_k_sovpadaet_s_opredeleniem_v_lob_oba_mnozhitelya_po_ostatkam():
    d, cal = sint()
    ti, date, tp, rv, f = arr(d)
    ex = np.zeros(len(d), bool)
    ex[5::11] = True
    r = K.sloj_k(ti, date, tp, rv, f, ex)
    g1, g2 = np.where(ex, 0, gruppy_etalon(d)[0]), np.where(ex, 0, gruppy_etalon(d)[1])
    m1, n1 = mnozhitel_etalon(ti, date, tp, rv, f, g1, K.K_STYAG_K)
    m2, n2 = mnozhitel_etalon(ti, date, tp, rv, f * m1, g2, K.K_STYAG_K)  # остатки: rv/(f·m1)
    np.testing.assert_allclose(r["m1"], m1, rtol=1e-12)
    np.testing.assert_allclose(r["m2"], m2, rtol=1e-12)
    np.testing.assert_allclose(r["F"], f * m1 * m2, rtol=1e-12)
    assert (r["n1"] == n1).all() and (r["n2"] == n2).all()
    assert (r["F"][ex] == f[ex]).all() and (r["m1"][g1 == 0] == 1).all() and (r["m2"][g2 == 0] == 1).all()  # вне слоя — без изменений
    assert (r["m2"] != 1).any() and (r["m1"] != 1).any()


def test_k_vyhodnye_stroki_ne_vliyayut_na_ostalnye():
    d, cal = sint()
    ti, date, tp, rv, f = arr(d)
    ex = np.zeros(len(d), bool)
    ex[::9] = True
    a = K.sloj_k(ti, date, tp, rv, f, ex)["F"]
    rv2 = np.where(ex, rv * 50, rv)
    b = K.sloj_k(ti, date, tp, rv2, f, ex)["F"]
    assert (a == b).all()  # у исключённых строк rv в оценку не входит


def test_k_mutaciya_g_vtoroj_mnozhitel_ne_po_ostatkam_vidna(monkeypatch):
    d, cal = sint()
    ti, date, tp, rv, f = arr(d)
    ex = np.zeros(len(d), bool)

    def proverit():
        r = K.sloj_k(ti, date, tp, rv, f, ex)
        m1, _ = mnozhitel_etalon(ti, date, tp, rv, f, gruppy_etalon(d)[0], K.K_STYAG_K)
        m2, _ = mnozhitel_etalon(ti, date, tp, rv, f * m1, gruppy_etalon(d)[1], K.K_STYAG_K)
        np.testing.assert_allclose(r["m2"], m2, rtol=1e-12)

    proverit()
    monkeypatch.setattr(K, "f_dlya_vtorogo", lambda f, m1: np.asarray(f, float))  # (г) остатки считаются по прогнозу до первого множителя
    with pytest.raises(AssertionError):
        proverit()


def test_k_mutaciya_v_sobytie_po_date_d_a_ne_date_celi_vidna(monkeypatch):
    d, cal = sint()
    ti, date, tp, rv, f = arr(d)
    ex = np.zeros(len(d), bool)

    def proverit():
        g1, g2 = K.gruppy(date, tp, K.kalendar_dat(date, tp), ex)
        assert (g1 == gruppy_etalon(d)[0]).all() and (g2 == gruppy_etalon(d)[1]).all()

    proverit()
    monkeypatch.setattr(K, "data_priznaka", lambda date, tp: date)  # (в) признаки по дате прогноза d
    with pytest.raises(AssertionError):
        proverit()


def test_k_ne_menyaetsya_pri_podmene_rv_s_tp_bolshe_d_i_mutaciya_a(monkeypatch):
    d, cal = sint(nt=4)
    ti, date, tp, rv, f = arr(d)
    ex = np.zeros(len(d), bool)
    ex[::13] = True
    kal = K.kalendar_dat(date, tp)

    def razn(dd, sdvig=0):
        a = K.sloj_k(ti, date, tp, rv, f, ex, kal, sdvig)["F"]
        rv2 = np.where(tp > np.datetime64(dd), rv * 3.7, rv)
        ok = date <= np.datetime64(dd)
        return float(np.abs(a[ok] - K.sloj_k(ti, date, tp, rv2, f, ex, kal, sdvig)["F"][ok]).max())

    for dd in (pd.Timestamp("2019-03-01"), pd.Timestamp("2019-06-14")):
        assert razn(dd) == 0.0 and razn(dd, K.SDVIG_K2) == 0.0  # и сам слой, и контроль к2
    with monkeypatch.context() as mp:
        mp.setattr(S, "chislo_izvestnyh", sdvig_30)
        assert razn(pd.Timestamp("2019-06-14")) > 1e-9


def test_k_plohie_vhody_pustaya_lenta_nol_rv_i_znak():
    d, _ = sint(nt=2)
    ti, date, tp, rv, f = arr(d)
    r = K.sloj_k(ti[:0], date[:0], tp[:0], rv[:0], f[:0], np.zeros(0, bool))
    assert len(r["F"]) == 0
    rv0 = rv.copy()
    rv0[10] = 0.0
    with pytest.raises(ValueError):
        K.sloj_k(ti, date, tp, rv0, f, np.zeros(len(d), bool))
    r2 = K.sloj_k(ti, date, tp, rv, f, np.zeros(len(d), bool))
    jj = int(np.flatnonzero(r2["g_dow"] == 1)[-1])
    assert r2["m1"][jj] > 1.0  # rv/f = 1,2 по понедельникам: множитель выше единицы (перепутанный знак f/rv дал бы ниже)
    assert (r2["m1"][r2["g_dow"] == 3] < 1.0).any()  # а по средам rv/f = 0,9 — ниже единицы


def test_k_kontrol_k2_sobytie_ischezaet_a_den_nedeli_sohranyaetsya_kak_perestanovka_metok():
    """Контроль (признаки на 3 торговых дня раньше). Событие даты цели сдвиг разрушает — выигрыш исчезает. День недели при сдвиге на 3 торговых дня в календаре без праздников — перестановка меток
    (мн. оцениваются по данным), поэтому эффект дня недели контроль сохраняет: свойство контроля карточки, а не ошибка кода (в отчёте)."""
    ex = lambda d: np.zeros(len(d), bool)  # noqa: E731
    # событие: синтетика только с эффектом событий (k = 1: без стягивания); проверка — строки цели 20.06.2019 (экспирация), известны события 21.03 и до
    d, _ = sint(nt=6, end="2019-07-31", cdow=(1, 1, 1, 1, 1), cev=(1.0, 2.0, 1.5, 1.8))
    ti, date, tp, rv, f = arr(d)
    kal, strojki = K.kalendar_dat(date, tp), tp == np.datetime64("2019-06-20")
    L = lambda F: metr.qlike(F[strojki], rv[strojki]).mean()  # noqa: E731
    nast, kontrol = L(K.sloj_k(ti, date, tp, rv, f, ex(d), kal, 0, 1.0)["F"]), L(K.sloj_k(ti, date, tp, rv, f, ex(d), kal, K.SDVIG_K2, 1.0)["F"])
    assert nast < 0.05 * L(f) and kontrol > 0.5 * L(f)  # настоящий слой снимает ошибку на событии, контроль — нет
    # день недели: календарь без праздников, эффект дня недели; контроль даёт почти тот же выигрыш (перестановка меток)
    d, _ = sint(nt=4, start="2019-04-01", end="2019-06-14", prazdniki=(), cev=(1, 1, 1, 1))
    ti, date, tp, rv, f = arr(d)
    kal, pozdnie = K.kalendar_dat(date, tp), date >= np.datetime64("2019-05-15")
    L = lambda F: metr.qlike(F[pozdnie], rv[pozdnie]).mean()  # noqa: E731
    nast, kontrol = L(K.sloj_k(ti, date, tp, rv, f, ex(d), kal)["F"]), L(K.sloj_k(ti, date, tp, rv, f, ex(d), kal, K.SDVIG_K2)["F"])
    assert nast < L(f) and kontrol < L(f) and abs(kontrol - nast) < 0.1 * L(f)
