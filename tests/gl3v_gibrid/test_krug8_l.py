"""Круг 8 (Z12, К11): слой Л и вариант Л2 — поправка на разброс ошибок. Известные ответы («в лоб» на независимой реализации), множитель 1 при постоянной величине ошибок, 1 до 126 известных дат, знак отклика на рост разброса,
«множитель на d не меняется при подмене rv со строк tp > d, f и s со строк date > d», контроль (циклический сдвиг на 250 дат); мутации (а) строка tp > d в оценке σ², (б) без нормировки на σ̄², (в) ошибки не центрированы,
(д) полураспад в строках вместо дат; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_l as PL, smes as S


def sint_l(nt=4, nd=330, seed=0, rezhim=True, sd2=(0.3, 0.9)):
    """nt бумаг × будни подряд, цель — следующий будний день (h1). Ошибка e = ln(rv/f) = сдвиг уровня (+0,2 → −0,2 посередине) + разброс: sd2[0] в первых трёх четвертях, sd2[1] в последней (режим)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=nd + 1)
    sd = np.where(np.arange(nd) < 3 * nd // 4, sd2[0], sd2[1]) if rezhim else np.full(nd, 0.3)
    sh = np.where(np.arange(nd) < nd // 2, 0.2, -0.2)
    rows, s = [], np.cumsum(rng.normal(0, 1, nd))
    for i in range(nt):
        for j in range(nd):
            e = sh[j] + sd[j] * rng.normal()
            f = 1e-4 * np.exp(rng.normal(0, 0.3))
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], f=f, rv=f * np.exp(e), s=s[j]))
    return pd.DataFrame(rows)


def arr(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["f"].to_numpy(float)


def oracle(d, bucket=False, polur=22, min_dat=126):
    """Определение «в лоб» (pandas, без накопительных сумм): множитель на строку."""
    date, tp = pd.DatetimeIndex(d["date"]), pd.DatetimeIndex(d["tp"])
    e = np.log(d["rv"].to_numpy() / d["f"].to_numpy())
    D = np.sort(date.unique())
    dj = np.searchsorted(D, date.to_numpy())
    tmin = pd.Series(tp.to_numpy(), index=date).groupby(level=0).min()
    s = d["s"].to_numpy() if "s" in d else None
    m = np.ones(len(d))
    for j, dd in enumerate(D):
        known = (tp <= dd)
        nk = int((tmin <= dd).sum())
        if not known.any() or nk < min_dat:
            continue
        eb = e[known].mean()
        sq = (e - eb) ** 2
        sb2 = sq[known].mean()
        rows = np.flatnonzero(dj == j)
        if not bucket:
            w = 0.5 ** ((j - dj[known]) / polur)
            m[rows] = np.exp(0.5 * ((w * sq[known]).sum() / w.sum() - sb2))
        else:
            q1, q2 = np.quantile(s[dj <= j], [1 / 3, 2 / 3])
            bk = (s > q1).astype(int) + (s > q2)
            for r in rows:
                kb = known & (bk == bk[r])
                m[r] = np.exp(0.5 * ((sq[kb].mean() if kb.any() else sb2) - sb2))
    return m


# ---- известные ответы -------------------------------------------------------------------------------------------------------------------------
def test_mnozhitel_l_sovpadaet_s_opredeleniem_v_lob():
    d = sint_l()
    r = PL.mnozhiteli_l(*arr(d))
    np.testing.assert_allclose(r["m"], oracle(d), rtol=1e-11)
    assert np.abs(r["m"] - 1).max() > 0.05 and (r["m"][d["date"] < d["date"].unique()[100]] == 1).all()  # множитель действует, но не раньше накопления дат


def test_postoyannaya_velichina_oshibok_dayot_edinitsu_i_normirovka_vazhna(monkeypatch):
    d = sint_l(rezhim=False)
    znak = np.where(d["ticker"] % 2 == 0, 1.0, -1.0)  # e = ±0,5 при любом знаке: σ² = σ̄² = 0,25 в любой момент
    f = d["f"].to_numpy()
    r = PL.mnozhiteli_l(d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), f * np.exp(0.5 * znak), f)
    np.testing.assert_allclose(r["m"], 1.0, atol=1e-12)  # разброс постоянен: средний уровень не меняется
    with monkeypatch.context() as mp:
        mp.setattr(PL, "mnozhitel", lambda s2, sb2: np.exp(0.5 * s2))  # (б) без нормировки на σ̄²
        r2 = PL.mnozhiteli_l(d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), f * np.exp(0.5 * znak), f)
        assert r2["m"].max() == pytest.approx(np.exp(0.5 * 0.25), rel=1e-9) and r2["m"].max() > 1.1  # средний уровень сдвинут на exp(σ²/2)


def test_mutaciya_b_bez_normirovki_sdvigaet_srednij_uroven(monkeypatch):
    d = sint_l()
    base = np.log(PL.mnozhiteli_l(*arr(d))["m_date"])
    assert abs(base[np.isfinite(base)].mean()) < 0.1  # нормировка: средний логарифм множителя около нуля
    with monkeypatch.context() as mp:
        mp.setattr(PL, "mnozhitel", lambda s2, sb2: np.exp(0.5 * s2))
        mut = PL.mnozhiteli_l(*arr(d))
        assert np.abs(mut["m"] - oracle(d)).max() > 0.1 and np.nanmean(np.log(mut["m_date"][mut["nk"] >= 126])) > 0.05  # уровень в среднем вырос на σ²/2


def test_znak_otklika_rost_razbrosa_dayot_bolshe_edinicy_padenie_menshe():
    d = sint_l()  # разброс 0,3 → 0,9 в последней четверти
    m = PL.mnozhiteli_l(*arr(d))["m_date"]
    assert m[-1] > 1.1  # недавние ошибки крупнее обычного
    assert PL.mnozhiteli_l(*arr(sint_l(sd2=(0.9, 0.3))))["m_date"][-1] < 0.95  # разброс 0,9 → 0,3: недавние ошибки мельче обычного — множитель ниже единицы


def test_do_126_izvestnyh_dat_mnozhitel_edinica():
    d = sint_l()
    r = PL.mnozhiteli_l(*arr(d))
    nk = r["nk"]
    assert (r["m_date"][nk < 126] == 1.0).all() and (r["m_date"][nk >= 126] != 1.0).all() and 120 < (nk < 126).sum() < 135


def test_mutaciya_v_oshibki_ne_centrirovany(monkeypatch):
    d = sint_l()  # сдвиг уровня ошибок +0,2 → −0,2: от центрирования зависит σ² − σ̄²
    base = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(PL, "centr", lambda S1, n: 0.0 * S1)
        mut = PL.mnozhiteli_l(*arr(d))["m"]
    assert np.abs(mut - base).max() > 5e-3  # без центрирования — другой множитель
    np.testing.assert_allclose(PL.mnozhiteli_l(*arr(d))["m"], base, rtol=1e-11)


def test_mutaciya_d_poluraspad_v_strokah_vmesto_dat(monkeypatch):
    d = sint_l()
    base = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(PL, "vozrast", lambda j, dj, n: n - np.arange(n))  # возраст — ранг строки среди известных (4 бумаги: 22 строки ≈ 5,5 дат)
        mut = PL.mnozhiteli_l(*arr(d))["m"]
    assert np.abs(mut - base).max() > 0.02
    # полураспад в датах: вес строки 22 дат назад вдвое меньше веса вчерашней (при равных ошибках сводится к множителю одного уровня)
    assert PL.POLURASPAD == 22 and 0.5 ** (22 / PL.POLURASPAD) == 0.5


# ---- утечка -----------------------------------------------------------------------------------------------------------------------------------
def podmena(d, dd):
    d2 = d.copy()
    d2.loc[d2["tp"].to_numpy("datetime64[ns]") > dd, "rv"] *= 3.7
    pz = d2["date"].to_numpy("datetime64[ns]") > dd
    d2.loc[pz, "f"] *= 1.7
    d2.loc[pz, "s"] += 50.0
    return d2


@pytest.mark.parametrize("data", ["2018-09-14", "2019-01-18"])
def test_mnozhitel_na_d_ne_menyaetsya_pri_podmene_budushchego(data):
    d, dd = sint_l(), np.datetime64(pd.Timestamp(data))
    d2, ok = podmena(d, dd), d["date"].to_numpy("datetime64[ns]") <= dd
    for fn in (lambda x: PL.mnozhiteli_l(*arr(x))["m"], lambda x: PL.mnozhiteli_l2(*arr(x), x["s"].to_numpy(float))["m"]):
        np.testing.assert_array_equal(fn(d)[ok], fn(d2)[ok])
    assert np.abs(PL.mnozhiteli_l(*arr(d))["m"][ok] - 1).max() > 0  # на проверяемом отрезке множитель действует (не тривиальный тест)


def test_mutaciya_a_stroka_tp_posle_d_v_ocenke_lovitsya(monkeypatch):
    d, dd = sint_l(), np.datetime64(pd.Timestamp("2019-01-18"))
    d2, ok = podmena(d, dd), d["date"].to_numpy("datetime64[ns]") <= dd
    with monkeypatch.context() as mp:
        mp.setattr(S, "chislo_izvestnyh", lambda tp, x: np.searchsorted(tp, np.asarray(x) + np.timedelta64(30, "D"), side="right"))  # в оценку входят строки с tp до d + 30 дней
        assert np.abs(PL.mnozhiteli_l(*arr(d))["m"][ok] - PL.mnozhiteli_l(*arr(d2))["m"][ok]).max() > 1e-6
        assert np.abs(PL.mnozhiteli_l(*arr(d))["m"] - oracle(d)).max() > 1e-6


# ---- контроль и Л2 ----------------------------------------------------------------------------------------------------------------------------
def test_kontrol_tsiklicheskij_sdvig_na_250_dat():
    d = sint_l(nd=400)
    a, k = PL.mnozhiteli_l(*arr(d)), PL.mnozhiteli_l(*arr(d), sdvig=PL.SDVIG_KONTROL)
    T = len(a["m_date"])
    assert PL.SDVIG_KONTROL == 250
    np.testing.assert_array_equal(k["m_date"], a["m_date"][(np.arange(T) - 250) % T])  # m_контр[j] = m[j − 250 mod T]
    assert np.abs(k["m"] - a["m"]).max() > 0.05  # привязка ко времени разрушена
    np.testing.assert_array_equal(k["s2"], a["s2"])  # сдвигается только множитель


def test_l2_sovpadaet_s_opredeleniem_v_lob_i_odna_korzina_dayot_edinitsu():
    d = sint_l(nt=3, nd=300)
    r = PL.mnozhiteli_l2(*arr(d), d["s"].to_numpy(float))
    np.testing.assert_allclose(r["m"], oracle(d, bucket=True), rtol=1e-10)
    assert np.abs(r["m"] - 1).max() > 0.05
    one = PL.mnozhiteli_l2(*arr(d), np.full(len(d), 3.0))["m"]  # состояние постоянно: одна корзина, σ² корзины = σ̄²
    np.testing.assert_allclose(one, 1.0, atol=1e-12)


def test_l2_otklik_na_korzinu_bolshoj_razbros_pri_vysokom_s():
    d = sint_l(nt=3, nd=300, rezhim=False)
    s = np.where(d["date"].rank(method="dense") % 3 == 0, 5.0, np.where(d["date"].rank(method="dense") % 3 == 1, 1.0, 3.0))
    sdv = np.where(s == 5.0, 1.2, 0.2)  # в высокой корзине ошибки крупнее
    rng = np.random.default_rng(1)
    rv = d["f"].to_numpy() * np.exp(sdv * rng.normal(size=len(d)))
    m = PL.mnozhiteli_l2(d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), rv, d["f"].to_numpy(float), s)["m"]
    k = (d["date"] > d["date"].unique()[200]).to_numpy()
    assert m[k & (s == 5.0)].mean() > 1.1 and m[k & (s == 1.0)].mean() < 0.95


# ---- плохие входы -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("plohoj", [0.0, -1e-4, np.nan, np.inf])
def test_plohie_vhody_otkaz(plohoj):
    d = sint_l(nt=2, nd=40)
    for kol in ("rv", "f"):
        x = d.copy()
        x.loc[3, kol] = plohoj
        with pytest.raises(ValueError):
            PL.mnozhiteli_l(*arr(x))
        with pytest.raises(ValueError):
            PL.mnozhiteli_l2(*arr(x), x["s"].to_numpy(float))
    with pytest.raises(ValueError):
        PL.mnozhiteli_l(*arr(d.iloc[0:0]))  # пустая лента
    s = d["s"].to_numpy(float).copy()
    s[2] = np.nan
    with pytest.raises(ValueError):
        PL.mnozhiteli_l2(*arr(d), s)
