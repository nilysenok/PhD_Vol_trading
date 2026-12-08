"""Круг 14 (Z24, К17): слой Ос. Известные ответы: общий скачок — не менее 5 разных бумаг со скачком rv ≥ 4·f в день t; число дат общего календаря от последнего общего скачка и ячейки 0 / 1–5 / 6–22; множитель ячейки «в лоб» (среднее по бумагам, n/(n + 30),
пересчёт в первый день месяца, строки гэпа и выходных сессий не входят), до 252 известных дат множитель — единица, контроль со сдвигом номеров общих скачков на 250; «прогноз на d не меняется при подмене rv со строк tp > d и ряда h1 со строк date > d»;
мутации (г) общий скачок дня d + 1 в состоянии строки d и порог «5 бумаг» заменён на 1, (д) множитель оценён со строками tp > d, (е) множитель применён к слагаемому g² и к строкам выходных сессий."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_os as OS, pravila_ps as PPS

TICKERS = tuple("ABCDEFG")
ND = 300
# номер дня t (tp строки h1) → бумаги со скачком: 100, 270 и 275 — пять бумаг, 280 — четыре, 290 — все семь
SKACHKI = {100: "ABCDE", 270: "ABCDE", 275: "ABCDE", 280: "ABCD", 290: "ABCDEFG"}
OBSHCHIE = (100, 270, 275, 290)


def sint_h1(seed=0, skachki=None):
    """Ряд h1 (ticker, date, tp, rv, f): будни подряд, f = 1e-4, rv = f·r, r ∈ (0,8; 1,6); скачок r = 6 у бумаг `skachki[n]` в день с номером n (tp строки)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=ND + 1)
    rows = []
    for t in TICKERS:
        for j in range(ND):
            r = 6.0 if t in (skachki or SKACHKI).get(j + 1, "") else rng.uniform(0.8, 1.6)
            rows.append(dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j, rv=1e-4 * r, f=1e-4))
    return pd.DataFrame(rows), cal


def sint_panel(H, seed=1):
    """Строки панели по строкам ряда h1: Э⁰ случайное, rv = Э⁰·ln-норм., гэп каждая 11-я строка бумаги, выходные — каждая 13-я."""
    rng = np.random.default_rng(seed)
    d = H[["ticker", "date", "tp", "j"]].copy().reset_index(drop=True)
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    d["rv"] = d["E0"] * np.exp(rng.normal(0.1, 0.5, len(d)))
    d["gap"], d["ex"] = (d["j"] % 11 == 5).astype(float), (d["j"] % 13 == 7)
    d["g2"] = 3e-5 * d["gap"]
    d["E"] = d["E0"] + d["g2"]
    return d


def sost(d, H, sdvig=0):
    """Ячейки Ос по строкам панели: общие скачки ряда h1 → число дат общего календаря → ячейка."""
    return OS.yach_os(OS.sostoyanie(d["date"], OS.obshchie_skachki(PPS.skachki(H)), PPS.kalendar_obshchij(H), sdvig))


def nk_row(d):
    """Известные даты строки: tp каждой даты — следующая, поэтому nk на дату с номером j равно j."""
    return d["j"].to_numpy()


def args(d, yach, nk=None):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float),
            np.asarray(yach), d["gap"].to_numpy(), d["ex"].to_numpy(), nk_row(d) if nk is None else nk)


def oracle_m(d, yach):
    """Множитель «в лоб»: d₀ — первая дата панели в месяце строки; известные строки — tp ≤ d₀, та же ячейка, не гэп и не выходные; по бумагам среднее rv/Э⁰, среднее по бумагам с известными строками, 1 + n/(n + 30)(среднее − 1); до 252 известных дат — 1."""
    eff = np.where(~((d["gap"] == 1) | d["ex"]), yach, 0).astype(int)
    D = np.sort(d["date"].unique())
    mes = pd.Series(D).dt.to_period("M")
    d0 = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    out = np.ones(len(d))
    for i, r in enumerate(d.itertuples()):
        if eff[i] == 0 or r.j < 252:
            continue
        t0 = d0[pd.Period(r.date, "M")]
        k = (d["tp"].to_numpy() <= t0) & (eff == eff[i])
        if not k.any():
            continue
        q = (d["rv"] / d["E0"])[k].groupby(d["ticker"][k]).mean()
        out[i] = 1.0 + k.sum() / (k.sum() + 30.0) * (q.mean() - 1.0)
    return out


# ---- общие скачки и состояние ------------------------------------------------------------------------------------------------------------------
def test_obshchij_skachok_ne_menee_5_raznyh_bumag_i_chislo_bumag_po_dnyam():
    H, cal = sint_h1()
    sk = PPS.skachki(H)
    n = OS.chislo_bumag(sk)
    assert OS.POROG_BUMAG == 5 and {cal[k]: len(v) for k, v in SKACHKI.items()} == n.to_dict()
    np.testing.assert_array_equal(OS.obshchie_skachki(sk), np.array([cal[k] for k in OBSHCHIE], "datetime64[ns]"))  # 4 бумаги (день 280) — не общий
    H2 = H.copy()
    H2.loc[(H2["ticker"] == "A") & (H2["tp"] == cal[275]), "rv"] = 1e-4 * 3.999  # 3,999 — не скачок: в день 275 остаётся четыре бумаги
    assert len(OS.obshchie_skachki(PPS.skachki(H2))) == 3
    H3 = H.copy()
    H3.loc[(H3["ticker"] == "E") & (H3["tp"] == cal[270]), "rv"] = 1e-4 * 4.0  # ровно 4 — скачок (порог включительно): пять бумаг остаются
    assert len(OS.obshchie_skachki(PPS.skachki(H3))) == 4


def test_sostoyanie_chislo_dat_ot_posledneho_obshchego_skachka_i_yacheiki():
    H, cal = sint_h1()
    d = sint_panel(H).query("ticker == 'A'").reset_index(drop=True)
    k = OS.sostoyanie(d["date"], OS.obshchie_skachki(PPS.skachki(H)), PPS.kalendar_obshchij(H))
    want = []
    for j in d["j"]:
        prev = [t for t in OBSHCHIE if t <= j]
        want.append(j - prev[-1] if prev else -1)  # день 280 (четыре бумаги) в состояние не входит; в день скачка (дата строки = t) k = 0
    np.testing.assert_array_equal(k, want)
    np.testing.assert_array_equal(OS.yach_os([-1, 0, 1, 5, 6, 22, 23]), [0, 1, 2, 2, 3, 3, 0])


def test_kontrol_sdvig_250_nomerov_obshchih_skachkov_tsiklicheski():
    H, cal = sint_h1()
    d = sint_panel(H).query("ticker == 'A'").reset_index(drop=True)
    k = OS.sostoyanie(d["date"], OS.obshchie_skachki(PPS.skachki(H)), PPS.kalendar_obshchij(H), OS.SDVIG_KONTROL)
    ps = sorted((np.array(OBSHCHIE) + 250) % (ND + 1))  # в календаре 301 дата: места 49, 219, 224, 239
    want = [j - [p for p in ps if p <= j][-1] if any(p <= j for p in ps) else -1 for j in d["j"]]
    assert OS.SDVIG_KONTROL == 250 and ps == [49, 219, 224, 239]
    np.testing.assert_array_equal(k, want)


# ---- множитель ячейки --------------------------------------------------------------------------------------------------------------------------
def test_mnozhitel_v_lob_do_252_dat_edinica_gep_i_vyhodnye_ne_menyayutsya():
    H, _ = sint_h1()
    d = sint_panel(H)
    y = sost(d, H)
    r = OS.sloj_os(*args(d, y))
    np.testing.assert_allclose(r["m"], oracle_m(d, y), rtol=1e-12)
    assert np.abs(r["m"] - 1).max() > 0.01 and (r["n"] > 0).any() and (y[d["j"] < 252] > 0).any() and (r["m"][d["j"] < 252] == 1.0).all()  # слой не вырожден; до 252 дат множитель — единица, хотя состояние есть
    assert (r["m_ocenka"] if "m_ocenka" in r else r["m"])[d["j"] >= 252].max() > 1.0
    np.testing.assert_allclose(r["E"], d["E"] * r["m"], rtol=1e-14)
    np.testing.assert_allclose(r["E0"], d["E0"] * r["m"], rtol=1e-14)
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    assert (r["m"][bad] == 1).all() and (r["yach"][bad] == 0).all()  # g² и ячейки выходных сессий не тронуты


def test_mnozhitel_postoyanen_v_mesyace():
    H, _ = sint_h1()
    d = sint_panel(H)
    r = OS.sloj_os(*args(d, sost(d, H), nk=np.full(len(d), 300)))  # без порога дат: множитель оценивается с самого начала
    g = pd.DataFrame(dict(m=r["m"], mes=d["date"].dt.to_period("M"), y=r["yach"])).query("y > 0").groupby(["mes", "y"])["m"].nunique()
    assert (g == 1).all() and len(g) > 3


def test_plohie_vhody_otkaz():
    H, _ = sint_h1()
    d = sint_panel(H)
    a = list(args(d, sost(d, H)))
    a[2] = a[2].copy()
    a[2][3] = 0.0
    with pytest.raises(ValueError):
        OS.sloj_os(*a)


# ---- утечка и мутации (г), (д), (е) ------------------------------------------------------------------------------------------------------------
def podmena(d, H, k):
    """rv со строк tp > даты номер k ×3,7 (панель и ряд h1); f ряда h1 и Э⁰ со строк date > k ×1,7."""
    x, h = d.copy(), H.copy()
    x.loc[x["j"] + 1 > k, "rv"] *= 3.7
    h.loc[h["j"] + 1 > k, "rv"] *= 3.7
    h.loc[h["j"] > k, "f"] *= 1.7
    m = x["j"] > k
    x.loc[m, "E0"] *= 1.7
    x["E"] = x["E0"] + x["g2"]
    return x, h


def seria(d, H):
    return OS.sloj_os(*args(d, sost(d, H)))


def utechka(d, H, k=285):
    a = seria(d, H)
    x, h = podmena(d, H, k)
    b = seria(x, h)
    ok = (d["j"] <= k).to_numpy()
    return max(float(np.abs(a[s][ok] - b[s][ok]).max()) for s in ("E", "E0", "m", "n", "yach")), a, (len(OS.obshchie_skachki(PPS.skachki(H))), len(OS.obshchie_skachki(PPS.skachki(h))))


@pytest.mark.parametrize("k", [284, 285, 292])
def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya(k):
    H, _ = sint_h1()
    d = sint_panel(H)
    u, a, (n1, n2) = utechka(d, H, k)
    ok = (d["j"] <= k).to_numpy()
    assert u == 0.0 and np.abs(a["m"][ok] - 1).max() > 0.01  # слой действует на проверяемых строках
    assert n1 != n2  # подмена меняет набор общих скачков: проверка не вхолостую


def test_mutaciya_g_skachok_dnya_d_plyus_1_v_sostoyanii_stroki_d(monkeypatch):
    H, _ = sint_h1()
    d = sint_panel(H)
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "granica_izvestnosti", lambda poz: poz + 1)
        assert utechka(d, H, k=284)[0] > 0  # день 285 в подмене — общий скачок: в состояние строки даты 284 он войти не должен


def test_mutaciya_g_porog_5_bumag_zamenen_na_1(monkeypatch):
    H, cal = sint_h1()
    with monkeypatch.context() as mp:
        mp.setattr(OS, "POROG_BUMAG", 1)
        got = OS.obshchie_skachki(PPS.skachki(H))
    assert len(got) == 5 and cal[280] in got  # известный ответ (четыре общих дня) нарушен: день с четырьмя бумагами стал общим


def test_mutaciya_d_mnozhitel_so_strokami_tp_bolshe_d(monkeypatch):
    H, _ = sint_h1()
    d = sint_panel(H)
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert utechka(d, H)[0] > 0


def test_mutaciya_e_mnozhitel_na_g2_i_vyhodnye_lovitsya(monkeypatch):
    H, _ = sint_h1()
    d = sint_panel(H)
    y = sost(d, H)
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "maska_primeneniya", lambda gap, ex: np.ones(len(gap), bool))
        r = OS.sloj_os(*args(d, y))
    assert np.abs(r["m"][bad] - 1).max() > 1e-3 and np.abs(r["m"] - oracle_m(d, y)).max() > 1e-3  # мутант трогает g² и выходные и расходится с «в лоб»
