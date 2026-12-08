"""Круг 9 (Z13, К12): варианты Лп, Лб, Л+ — известные ответы («в лоб» на независимой реализации), Лб при одной бумаге = Лп, Л+ = max(1, Лп), контроль (сдвиг 250 дат),
«множитель на d не меняется при подмене rv со строк tp > d, f со строк date > d»; мутации (а) строка tp > d в оценке σ², (в) Лб без общей половины, (г) Л+ без ограничения снизу единицей,
(д) нормировка σ̄² по всей выборке вместо прошлого; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug9_g9 as G, pravila_l as PL, pravila_lp as LP, smes as S
from tests.gl3v_gibrid.test_krug8_l import arr, oracle, sint_l

BAZA_ST = (0.5, 1.0, 1.5, 2.2)  # разброс ошибок бумаг — у бумаг он разный (иначе Лб = Лп)


def sint_b(nt=4, nd=330, seed=3):
    """Как `sint_l`, но у бумаг разный разброс ошибок (BAZA_ST·0,3); в последней шестой части дат разброс всех бумаг вдвое выше, у бумаги 0 — ещё втрое; сдвиг уровня +0,2 → −0,2 посередине."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=nd + 1)
    rows = []
    for i in range(nt):
        for j in range(nd):
            sd = 0.3 * BAZA_ST[i] * (2.0 if j >= 5 * nd // 6 else 1.0) * (3.0 if (i == 0 and j >= 5 * nd // 6) else 1.0)
            f = 1e-4 * np.exp(rng.normal(0, 0.3))
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], f=f, rv=f * np.exp((0.2 if j < nd // 2 else -0.2) + sd * rng.normal())))
    return pd.DataFrame(rows)


def tid(d):
    return pd.Categorical(d["ticker"]).codes


def oracle_lb(d, dolya=0.5, polur=22, min_dat=126):
    """Лб «в лоб» (pandas, без накопительных сумм и bincount): множитель на строку."""
    date, tp = pd.DatetimeIndex(d["date"]), pd.DatetimeIndex(d["tp"])
    e, tk = np.log(d["rv"].to_numpy() / d["f"].to_numpy()), d["ticker"].to_numpy()
    D = np.sort(date.unique())
    dj = np.searchsorted(D, date.to_numpy())
    tmin = pd.Series(tp.to_numpy(), index=date).groupby(level=0).min()
    m = np.ones(len(d))
    for j, dd in enumerate(D):
        known, nk = tp <= dd, int((tmin <= dd).sum())
        if not known.any() or nk < min_dat:
            continue
        w = 0.5 ** ((j - dj) / polur)
        sq = (e - e[known].mean()) ** 2
        o2, ob = (w * sq)[known].sum() / w[known].sum(), sq[known].mean()
        for i in np.unique(tk):
            ki = known & (tk == i)
            s2, sb2 = o2, ob
            if ki.any():
                sqi = (e - e[ki].mean()) ** 2
                s2, sb2 = (1 - dolya) * (w * sqi)[ki].sum() / w[ki].sum() + dolya * o2, (1 - dolya) * sqi[ki].mean() + dolya * ob
            m[(dj == j) & (tk == i)] = np.exp(0.5 * (s2 - sb2))
    return m


def lb(d, **kw):
    return LP.mnozhiteli_lb(*arr(d)[:3], arr(d)[3], tid(d), **kw)


# ---- известные ответы -------------------------------------------------------------------------------------------------------------------------
def test_lp_eto_sloj_l_na_oshibkah_itogovoj_cepochki():
    d = sint_b()
    np.testing.assert_array_equal(LP.mnozhiteli_lp(*arr(d))["m"], PL.mnozhiteli_l(*arr(d))["m"])
    np.testing.assert_allclose(LP.mnozhiteli_lp(*arr(d))["m"], oracle(d), rtol=1e-11)
    assert np.abs(LP.mnozhiteli_lp(*arr(d))["m"] - 1).max() > 0.05


def test_lb_sovpadaet_s_opredeleniem_v_lob_i_otlichaetsya_ot_lp():
    d = sint_b(nt=4, nd=300)
    r = lb(d)
    np.testing.assert_allclose(r["m"], oracle_lb(d), rtol=1e-10)
    assert np.abs(r["m"] - LP.mnozhiteli_lp(*arr(d))["m"]).max() > 0.05  # у бумаг разный разброс — множители разные
    assert (r["m"][d["date"] < d["date"].unique()[100]] == 1).all()  # до накопления 126 дат — единица
    m0 = r["m"][(d["ticker"] == 0).to_numpy() & (d["date"] > d["date"].unique()[270]).to_numpy()]
    m3 = r["m"][(d["ticker"] == 3).to_numpy() & (d["date"] > d["date"].unique()[270]).to_numpy()]
    assert abs(m0.mean() - m3.mean()) > 0.1 and min(m0.mean(), m3.mean()) > 1.05  # недавний разброс у всех выше обычного, у бумаг по-разному (множитель — абсолютное превышение σ² над σ̄² бумаги)


def test_lb_odna_bumaga_ravna_lp_i_dolya_1_ravna_lp(monkeypatch):
    d = sint_b(nt=4, nd=300)
    d1 = d[d["ticker"] == 2].reset_index(drop=True)
    np.testing.assert_allclose(lb(d1)["m"], LP.mnozhiteli_lp(*arr(d1))["m"], rtol=1e-12)  # «своё» = «общее»
    with monkeypatch.context() as mp:
        mp.setattr(LP, "DOLYA_OBSHCHEJ", 1.0)
        np.testing.assert_allclose(lb(d)["m"], LP.mnozhiteli_lp(*arr(d))["m"], rtol=1e-12)


def test_postoyannaya_velichina_oshibok_dayot_edinitsu_vo_vseh_variantah():
    d = sint_l(rezhim=False)
    znak = np.where(d["ticker"] % 2 == 0, 1.0, -1.0)
    f = d["f"].to_numpy()
    a = (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), f * np.exp(0.5 * znak), f)
    v = G.varianty(*a, tid(d))
    for k in ("Lp", "Lb", "Lplus"):
        np.testing.assert_allclose(v["m"][k], 1.0, atol=1e-12)


def test_lplus_ravno_max_edinicy_i_lp_i_lplus_menshe_edinicy_ne_byvaet():
    d = sint_l(sd2=(0.9, 0.3))  # разброс 0,9 → 0,3: множитель Лп в конце ниже единицы
    lp, lpl = LP.mnozhiteli_lp(*arr(d)), LP.mnozhiteli_lplus(*arr(d))
    assert lp["m_date"][-1] < 0.95 and (lp["m_date"] < 1).any()
    np.testing.assert_array_equal(lpl["m_date"], np.maximum(1.0, lp["m_date"]))
    np.testing.assert_array_equal(lpl["m"], np.maximum(1.0, lp["m"]))
    assert lpl["m"].min() == 1.0 and (lpl["m"] >= 1.0).all()
    d2 = sint_l()  # разброс растёт: Л+ = Лп там, где множитель выше единицы
    a, b = LP.mnozhiteli_lp(*arr(d2))["m"], LP.mnozhiteli_lplus(*arr(d2))["m"]
    np.testing.assert_array_equal(b[a >= 1], a[a >= 1])


def test_kontrol_sdvig_250_dat_dlya_lp_lb_lplus():
    d = sint_b(nt=4, nd=400)
    T = len(np.unique(d["date"]))
    v = G.varianty(*arr(d), tid(d))
    assert PL.SDVIG_KONTROL == 250 and v["T"] == T
    np.testing.assert_array_equal(v["k"]["Lp"], PL.mnozhiteli_l(*arr(d), sdvig=250)["m"])
    np.testing.assert_array_equal(v["k"]["Lplus"], LP.mnozhiteli_lplus(*arr(d), sdvig=250)["m"])
    np.testing.assert_array_equal(v["k"]["Lb"], lb(d, sdvig=250)["m"])
    base = lb(d)
    np.testing.assert_array_equal(lb(d, sdvig=250)["M"], base["M"][(np.arange(T) - 250) % T])  # m_контр[j] = m[j − 250 mod T], все бумаги сразу
    assert np.abs(v["k"]["Lb"] - v["m"]["Lb"]).max() > 0.05 and np.abs(v["k"]["Lplus"] - v["m"]["Lplus"]).max() > 0.02


# ---- мутации ----------------------------------------------------------------------------------------------------------------------------------
def test_mutaciya_v_lb_bez_obshchej_poloviny(monkeypatch):
    d = sint_b(nt=4, nd=300)
    base = oracle_lb(d)
    with monkeypatch.context() as mp:
        mp.setattr(LP, "DOLYA_OBSHCHEJ", 0.0)  # σ² бумаги — только своё
        mut = lb(d)["m"]
    assert np.abs(mut - base).max() > 0.02  # тест различает
    np.testing.assert_allclose(lb(d)["m"], base, rtol=1e-10)
    np.testing.assert_allclose(oracle_lb(d, dolya=0.0), mut, rtol=1e-10)  # мутация — именно «только своё»


def test_mutaciya_g_lplus_bez_ogranicheniya_snizu(monkeypatch):
    d = sint_l(sd2=(0.9, 0.3))
    base = np.maximum(1.0, oracle(d))
    np.testing.assert_allclose(LP.mnozhiteli_lplus(*arr(d))["m"], base, rtol=1e-11)
    with monkeypatch.context() as mp:
        mp.setattr(LP, "NIZ", 0.0)  # max(0, m) = m: ограничения нет
        mut = LP.mnozhiteli_lplus(*arr(d))["m"]
    assert np.abs(mut - base).max() > 0.05 and mut.min() < 1.0


def norm_po_vsej_vyborke(monkeypatch, d):
    """Мутация (д): σ̄² (равные веса) считается по всем строкам выборки, в том числе будущим, а не по известным строкам."""
    date, tp, rv, f = arr(d)
    e, tk = np.log(rv / f), tid(d)
    orig_kv, orig_sv = PL._kvadraty, LP._svoi

    def kv(w, ee, eb):
        return orig_kv(np.ones(len(e)), e, e.mean()) if np.ptp(w) == 0 else orig_kv(w, ee, eb)

    def sv(tk_, w, ee, nt):
        return orig_sv(tk, np.ones(len(e)), e, nt) if np.ptp(w) == 0 else orig_sv(tk_, w, ee, nt)

    monkeypatch.setattr(PL, "_kvadraty", kv)
    monkeypatch.setattr(LP, "_svoi", sv)


def test_mutaciya_d_normirovka_sb2_po_vsej_vyborke(monkeypatch):
    d = sint_b(nt=4, nd=300)
    base_lp, base_lb = oracle(d), oracle_lb(d)
    with monkeypatch.context() as mp:
        norm_po_vsej_vyborke(mp, d)
        mut_lp, mut_lb = LP.mnozhiteli_lp(*arr(d))["m"], lb(d)["m"]
    assert np.abs(mut_lp - base_lp).max() > 0.02 and np.abs(mut_lb - base_lb).max() > 0.02  # тест различает


def podmena(d, dd):
    d2 = d.copy()
    d2.loc[d2["tp"].to_numpy("datetime64[ns]") > dd, "rv"] *= 3.7
    d2.loc[d2["date"].to_numpy("datetime64[ns]") > dd, "f"] *= 1.7
    return d2


def tri(d):
    return G.varianty(*arr(d), tid(d))["m"]


@pytest.mark.parametrize("data", ["2018-09-14", "2019-01-18"])
def test_mnozhiteli_na_d_ne_menyayutsya_pri_podmene_budushchego(data):
    d, dd = sint_b(), np.datetime64(pd.Timestamp(data))
    d2, ok = podmena(d, dd), d["date"].to_numpy("datetime64[ns]") <= dd
    a, b = tri(d), tri(d2)
    for k in a:
        np.testing.assert_array_equal(a[k][ok], b[k][ok])
        assert np.abs(a[k][ok] - 1).max() > 0  # на проверяемом отрезке множитель действует (тест не тривиален)


def test_mutaciya_a_stroka_tp_posle_d_v_ocenke_lovitsya(monkeypatch):
    d, dd = sint_b(), np.datetime64(pd.Timestamp("2019-01-18"))
    d2, ok = podmena(d, dd), d["date"].to_numpy("datetime64[ns]") <= dd
    with monkeypatch.context() as mp:
        mp.setattr(S, "chislo_izvestnyh", lambda tp, x: np.searchsorted(tp, np.asarray(x) + np.timedelta64(30, "D"), side="right"))  # в оценку входят строки с tp до d + 30 дней
        a, b = tri(d), tri(d2)
        assert all(np.abs(a[k][ok] - b[k][ok]).max() > 1e-6 for k in ("Lp", "Lb", "Lplus"))
        assert np.abs(lb(d)["m"] - oracle_lb(d)).max() > 1e-6


# ---- плохие входы -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("plohoj", [0.0, -1e-4, np.nan, np.inf])
def test_plohie_vhody_otkaz(plohoj):
    d = sint_b(nt=2, nd=40)
    for kol in ("rv", "f"):
        x = d.copy()
        x.loc[3, kol] = plohoj
        for fn in (lambda y: LP.mnozhiteli_lp(*arr(y)), lambda y: LP.mnozhiteli_lplus(*arr(y)), lambda y: lb(y)):
            with pytest.raises(ValueError):
                fn(x)
    with pytest.raises(ValueError):
        lb(d.iloc[0:0])  # пустая лента
