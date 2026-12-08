"""Круг 7 (Z10, К10): слой ДК — коэффициент c дивидендного слагаемого. Известные ответы (c — минимум QLIKE на известных строках гэпа, стягивание n/(n + 30), c = 1 при n < 20, F = m·Э⁰ + c·g²),
«c на d не меняется при подмене rv со строк tp > d», контроль (сдвиг цели на 3 торговых дня), мутации (а) в оценку входит строка tp > d, (б) c применён ко всему прогнозу вместо слагаемого g²; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_dk as DK, smes as S


def sint_gep(nt=4, nd=900, c0=0.6, seed=0, shag=30, start="2017-01-03"):
    """nt бумаг × будни подряд; гэп (g² > 0) у каждой бумаги раз в `shag` дней (цель — следующий день); rv = F⁰ + c0·g² точно (без шума) — QLIKE-оптимум ровно в c0; строки без гэпа: rv = F⁰."""
    cal = pd.bdate_range(start, periods=nd + 1)
    rng, rows = np.random.default_rng(seed), []
    for i in range(nt):
        for j in range(nd):
            gap = float((j + 3 * i) % shag == 7)
            f0 = 1e-4 * np.exp(rng.normal(0, 0.1))
            g2 = 3e-5 * gap * (1 + 0.1 * (j % 5))
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], F0=f0, g2=g2, gap=gap, rv=f0 + c0 * g2))
    return pd.DataFrame(rows), cal


def arr(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["F0"].to_numpy(float), d["g2"].to_numpy(float), d["rv"].to_numpy(float), (d["gap"] == 1).to_numpy()


def c_lob(F0, g2, rv):
    """Определение «в лоб»: перебор c на частой сетке [0, 20] с шагом 0,001 — без scipy."""
    cs = np.arange(0.0, 20.0005, 0.001)
    v = [(rv / (F0 + c * g2) + np.log(F0 + c * g2)).sum() for c in cs]
    return float(cs[int(np.argmin(v))])


# ---- оценка ĉ и стягивание --------------------------------------------------------------------------------------------------------------------
def test_ocenka_c_izvestnyj_otvet_tochnyj_optimum_i_granicy():
    rng = np.random.default_rng(1)
    F0, g2 = 1e-4 * np.exp(rng.normal(0, 0.2, 40)), 3e-5 * np.exp(rng.normal(0, 0.3, 40))
    for c0 in (0.6, 2.5, 1.0):
        assert DK.ocenka_c(F0, g2, F0 + c0 * g2) == pytest.approx(c0, abs=1e-6)  # rv = F⁰ + c0·g² — минимум QLIKE ровно в c0
    assert DK.ocenka_c(F0, g2, F0) == pytest.approx(0.0, abs=1e-6)  # слагаемое не нужно — ĉ = 0 (граница)
    assert DK.ocenka_c(F0, g2, F0 + 100 * g2) == pytest.approx(DK.C_MAX, abs=1e-6)  # слишком большой — упирается в C_MAX
    rv = F0 * np.exp(rng.normal(0, 0.5, 40)) + 0.4 * g2  # с шумом: сравнение с перебором «в лоб»
    assert DK.ocenka_c(F0, g2, rv) == pytest.approx(c_lob(F0, g2, rv), abs=2e-3)
    assert DK.ocenka_c(F0[:1], g2[:1], np.array([F0[0] + 0.3 * g2[0]])) == pytest.approx(0.3, abs=1e-6)  # одна строка: c = (rv − F⁰)/g²
    assert np.isnan(DK.ocenka_c([], [], []))


def test_styanut_izvestnyj_otvet_i_poroga():
    assert DK.styanut(3.0, 19) == 1.0  # меньше 20 известных строк — 1
    assert DK.styanut(3.0, 20) == pytest.approx(1 + 20 / 50 * 2)
    assert DK.styanut(0.0, 170) == pytest.approx(1 - 170 / 200)
    assert DK.styanut(1.0, 500) == 1.0


# ---- c по месяцам: «в лоб» ---------------------------------------------------------------------------------------------------------------------
def test_koefficienty_sovpadayut_s_opredeleniem_v_lob_i_menyayutsya_raz_v_mesyac():
    d, cal = sint_gep()
    date, tp, F0, g2, rv, gap = arr(d)
    k = DK.koefficienty(date, tp, F0, g2, rv, gap)
    cc = k["c"]
    mes = pd.Series(pd.DatetimeIndex(date).year * 100 + pd.DatetimeIndex(date).month)
    assert (pd.Series(cc).groupby(mes.to_numpy()).nunique() == 1).all()  # внутри месяца c одно
    for q in (5, 12, 20, 30):
        d0 = k["mesyacy"]["d0"].iloc[q].to_datetime64()
        zn = gap & (tp <= d0)  # известные на первый торговый день месяца
        n = int(zn.sum())
        ozhid = 1.0 if n < 20 else 1 + n / (n + 30) * (c_lob(F0[zn], g2[zn], rv[zn]) - 1)
        assert k["mesyacy"]["n_izvestnyh"].iloc[q] == n
        assert k["mesyacy"]["c"].iloc[q] == pytest.approx(ozhid, abs=2e-3)
    assert (cc[date < np.datetime64("2017-06-01")] == 1.0).all()  # первые месяцы: меньше 20 строк — c = 1
    n_k = int(k["mesyacy"]["n_izvestnyh"].iloc[-1])
    assert cc[-1] == pytest.approx(1 + n_k / (n_k + 30) * (0.6 - 1), abs=1e-4)  # в конце истории ĉ = 0,6 точно, c — стянутое


def test_koefficienty_stroka_s_tp_posle_pervogo_dnya_mesyaca_ne_izvestna():
    d, _ = sint_gep(nt=2, nd=400, shag=7)
    date, tp, F0, g2, rv, gap = arr(d)
    k = DK.koefficienty(date, tp, F0, g2, rv, gap)["mesyacy"]
    for r in k.itertuples():
        zn = gap & (tp <= r.d0.to_datetime64())
        assert r.n_izvestnyh == int(zn.sum())  # строка гэпа, цель которой в этом месяце после первого дня, в оценку месяца не входит
    assert (np.diff(k["n_izvestnyh"]) >= 0).all()


def test_koefficienty_g2_nol_ne_schitaetsya_i_plohie_vhody():
    d, _ = sint_gep(nt=2, nd=300, shag=10)
    date, tp, F0, g2, rv, gap = arr(d)
    g0 = g2.copy()
    g0[gap] = 0.0  # g нет (NaN → g² = 0): строки гэпа без слагаемого не несут информации
    k = DK.koefficienty(date, tp, F0, g0, rv, gap)
    assert (k["mesyacy"]["n_izvestnyh"] == 0).all() and (k["c"] == 1.0).all()
    with pytest.raises(ValueError):  # нулевой или отрицательный Э⁰ — ошибка входа, а не молчаливый ноль
        DK.koefficienty(date, tp, np.where(gap, -1.0, F0), g2, rv, gap)


# ---- формула -----------------------------------------------------------------------------------------------------------------------------------
def test_formula_i_primenit_izvestnyj_otvet():
    m, E, E0, g2, gap, c = (np.array(x, float) for x in ([2.0, 2.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [0.1, 0.1, 0.1], [1, 0, 1], [0.6, 0.6, 0.6]))
    F = DK.primenit(m, E, E0, g2, gap, c)
    np.testing.assert_allclose(F, [2 * 0.5 + 0.6 * 0.1, 2.0, 0.5 + 0.06], rtol=1e-15)  # m·Э⁰ + c·g² на гэпе; m·Э на прочих
    assert abs(c[0] * (m[0] * E0[0] + g2[0]) - F[0]) > 0.3  # c на весь прогноз дал бы 0,66, а не 1,06


# ---- контроль ----------------------------------------------------------------------------------------------------------------------------------
def test_kontrol_stroki_izvestnyj_otvet_sdvig_na_tri_torgovyh_dnya():
    d, cal = sint_gep(nt=2, nd=60, shag=20)
    gk, mk = DK.kontrol_stroki(d["ticker"].to_numpy(), d["tp"].to_numpy("datetime64[ns]"), d["gap"].to_numpy(), d["g2"].to_numpy())
    gaps = d[d["gap"] == 1]
    assert mk.sum() == len(gaps) and (gk[~mk] == 0).all()
    for r in gaps.itertuples():
        j = list(cal).index(r.tp) + 3  # гэп в цели tp → строка той же бумаги с целью на 3 торговых дня позже
        k = d.index[(d["ticker"] == r.ticker) & (d["tp"] == cal[j])][0]
        assert mk[k] and gk[k] == r.g2 and d.loc[k, "gap"] == 0


def test_kontrol_ocenka_blizka_k_nulyu_a_nastoyashchaya_k_istinnomu_c():
    d, _ = sint_gep(nt=4, nd=900, c0=0.6)
    date, tp, F0, g2, rv, gap = arr(d)
    gk, mk = DK.kontrol_stroki(d["ticker"].to_numpy(), tp, d["gap"].to_numpy(), g2)
    k = DK.koefficienty(date, tp, F0, g2, rv, gap)["mesyacy"].iloc[-1]
    kk = DK.koefficienty(date, tp, F0, gk, rv, mk)["mesyacy"].iloc[-1]
    assert k["c_hat"] == pytest.approx(0.6, abs=1e-4) and kk["c_hat"] == pytest.approx(0.0, abs=1e-6)  # там, где гэпа нет, слагаемое не нужно


# ---- утечка и мутации -------------------------------------------------------------------------------------------------------------------------
def podmena(d, D):
    d2 = d.copy()
    d2.loc[d2["tp"] > D, "rv"] *= 3.7
    d2.loc[d2["date"] > D, ["g2", "F0"]] *= 2.0
    return d2


def utechka(d, daty):
    date, tp, F0, g2, rv, gap = arr(d)
    a, out = DK.koefficienty(date, tp, F0, g2, rv, gap)["c"], 0.0
    for D in daty:
        d2 = podmena(d, pd.Timestamp(D))
        _, _, F2, g22, rv2, gap2 = arr(d2)
        b = DK.koefficienty(date, tp, F2, g22, rv2, gap2)["c"]
        ok = date <= np.datetime64(pd.Timestamp(D))
        out = max(out, float(np.abs(a[ok] - b[ok]).max()))
    return out


def test_utechka_c_ne_zavisit_ot_budushchego_i_mutaciya_a_vidna(monkeypatch):
    d, _ = sint_gep(nt=3, nd=800, c0=0.5)
    daty = ["2018-11-14", "2019-09-12"]
    assert utechka(d, daty) == 0.0  # c на d не меняется при подмене rv со строк tp > d и признаков со строк date > d
    with monkeypatch.context() as mp:  # (а) в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        assert utechka(d, daty) > 1e-9


def test_mutaciya_b_c_na_ves_prognoz_menyaet_formulu(monkeypatch):
    m, E, E0, g2, gap, c = (np.array(x, float) for x in ([1.5] * 3, [1.0] * 3, [0.4] * 3, [0.2] * 3, [1, 1, 0], [0.5] * 3))
    ok = DK.primenit(m, E, E0, g2, gap, c)
    with monkeypatch.context() as mp:
        mp.setattr(DK, "formula", lambda m_, E0_, g2_, c_: np.asarray(c_, float) * (np.asarray(m_, float) * np.asarray(E0_, float) + np.asarray(g2_, float)))  # (б) c ко всему прогнозу
        bad = DK.primenit(m, E, E0, g2, gap, c)
    assert np.abs(bad[:2] / ok[:2] - 1).min() > 0.3 and bad[2] == ok[2]  # на строках гэпа различие большое, на прочих нет
