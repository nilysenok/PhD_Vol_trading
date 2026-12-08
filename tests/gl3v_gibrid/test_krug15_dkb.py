"""Круг 15 (Z25, К18): слой ДКб — коэффициент дивидендного слагаемого по бумагам. Известный ответ (минимум QLIKE при F⁰ = 1, g² = 1 и постоянном rv равен c = rv − 1): c_i = c + n_i/(n_i + 10)·(ĉ_i − c), при n_i < 5 c_i = c, ĉ_i ≥ 0,
пересчёт на первый торговый день месяца только по строкам tp ≤ d₀; контроль — коэффициенты переставлены между бумагами по кругу; ДКб на h22 пуст; ДКб без различий в c_i равен цепочке Г7д на настоящих рядах;
мутации (а) оценка ĉ_i со строками tp > d₀ (синтетика и настоящие ряды), (б) при n_i < 5 берётся ĉ_i, (е) слой применён к h22."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import cepochka_s as CS, div_dop as DD, krug3_g3 as K3, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G13, krug15_g15 as G, pravila_dkb as DKB, pravila_dk as DK

ND = 120
RV = {0: 3.0, 1: 2.0, 2: 0.5}  # ĉ = rv − 1: 2,0; 1,0; −0,5 → 0 (границa c ≥ 0)
GAP = {0: range(2, 120, 4), 1: range(3, 120, 6), 2: (10, 50, 90)}  # строки гэпа по бумагам: 30, 20 и 3 строки


def sint(rv_pozzhe=1.0, d_pozzhe=None):
    """Три бумаги, будни подряд, tp — следующий будень; на строках гэпа F⁰ = 1, g² = 1, rv — по бумаге (3; 2; 0,5); `rv_pozzhe` — множитель rv строк с датой цели позже даты номер `d_pozzhe`."""
    cal = pd.bdate_range("2018-01-02", periods=ND + 1)
    rows = []
    for t in range(3):
        for j in range(ND):
            g = j in GAP[t]
            rows.append(dict(tid=t, date=cal[j], tp=cal[j + 1], j=j, F0=1.0, g2=1.0 if g else 0.0, gap=float(g), rv=(RV[t] if g else 1.0) * (rv_pozzhe if (d_pozzhe is not None and j + 1 > d_pozzhe) else 1.0)))
    return pd.DataFrame(rows)


def chisla(d, **kw):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["F0"].to_numpy(), d["g2"].to_numpy(), d["rv"].to_numpy(), d["gap"].to_numpy() == 1, d["tid"].to_numpy(), np.ones(len(d)))


def oracle(d, perest=0):
    """c_i «в лоб»: на первый торговый день месяца d₀ по строкам гэпа бумаги с tp ≤ d₀: n_i, ĉ_i = max(0, rv − 1) (постоянный rv), c = 1."""
    d0 = DK.nachalo_mesyaca(d["date"].to_numpy("datetime64[ns]"))
    out = np.ones(len(d))
    for q in np.unique(d0):
        for t in range(3):
            k = ((d["tid"] == t) & (d["gap"] == 1) & (d["tp"].to_numpy("datetime64[ns]") <= q)).sum()
            ch = max(0.0, RV[t] - 1.0)
            out[(d0 == q) & (d["tid"] == (t - perest) % 3).to_numpy()] = 1.0 if k < 5 else 1.0 + k / (k + 10) * (ch - 1.0)
    return out


def test_ci_izvestnyj_otvet_styazhenie_n_chetyre_pyat_i_ghat_ne_nizhe_nulya():
    d = sint()
    r = DKB.koef_po_bumagam(*chisla(d))
    np.testing.assert_allclose(r["c"], oracle(d), rtol=0, atol=2e-4)  # ĉ_i — на сетке 0,01 с уточнением: допуск 2e-4
    t = r["tab"]
    assert (t["c_hat"].dropna() >= 0).all() and (t[t["bumaga"] == 2]["c_hat"].dropna().max() < 1e-3)  # бумага 2: минимум при c < 0 — граница 0
    assert (t.loc[t["n_i"] < 5, "c_i"] == t.loc[t["n_i"] < 5, "c"]).all() and (t["n_i"] >= 5).any() and (t["n_i"] < 5).any()  # n_i < 5 — c; оба случая встречаются
    big = t[(t["bumaga"] == 0) & (t["n_i"] >= 5)].iloc[-1]
    assert big["c_i"] == pytest.approx(1.0 + big["n_i"] / (big["n_i"] + 10) * (2.0 - 1.0), abs=2e-4)  # ручной ответ: ĉ = 2, c = 1


def test_kontrol_koefficienty_pereostavleny_mezhdu_bumagami_po_krugu():
    d = sint()
    a, k = DKB.koef_po_bumagam(*chisla(d)), DKB.koef_po_bumagam(*chisla(d), perest=1)
    np.testing.assert_allclose(k["c"], oracle(d, 1), rtol=0, atol=2e-4)
    assert np.abs(k["c"] - a["c"]).max() > 0.1  # контроль отличается от настоящего слоя


def test_ocenka_tolko_po_izvestnym_strokam_budushchee_ne_vlyaet():
    d = sint()
    k = 80
    a = DKB.koef_po_bumagam(*chisla(d))["c"]
    b = DKB.koef_po_bumagam(*chisla(sint(rv_pozzhe=5.0, d_pozzhe=k)))["c"]
    ok = (d["date"] <= pd.bdate_range("2018-01-02", periods=ND + 1)[k]).to_numpy()
    assert np.array_equal(a[ok], b[ok]) and np.abs(a[~ok] - b[~ok]).max() > 0.1  # до даты k — без изменений, после — меняется


def test_mutaciya_a_ocenka_so_strokami_tp_bolshe_d0_lovitsya(monkeypatch):
    d = sint()
    k = 80
    ok = (d["date"] <= pd.bdate_range("2018-01-02", periods=ND + 1)[k]).to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(DKB, "izvestnye_b", lambda tp_sorted, mes: np.full(len(mes), len(tp_sorted)))
        a, b = DKB.koef_po_bumagam(*chisla(d))["c"], DKB.koef_po_bumagam(*chisla(sint(rv_pozzhe=5.0, d_pozzhe=k)))["c"]
        assert np.abs(a - oracle(d)).max() > 0.05  # известный ответ нарушен
        assert np.abs(a[ok] - b[ok]).max() > 0.1  # утечка: подмена будущего меняет прошлое


def test_mutaciya_b_pri_n_menshe_pyati_beretsya_ghat_a_ne_c_lovitsya(monkeypatch):
    d = sint()
    n4 = DKB.koef_po_bumagam(*chisla(d))
    assert (n4["c"][(d["tid"] == 2).to_numpy()] == 1.0).all()  # у бумаги 2 три строки гэпа: c_i = c
    with monkeypatch.context() as mp:
        mp.setattr(DKB, "styanut_b", lambda c, ch, n: float(ch) if n < 5 else c + n / (n + 10) * (ch - c))
        m = DKB.koef_po_bumagam(*chisla(d))
    assert np.abs(m["c"][(d["tid"] == 2).to_numpy()] - 1.0).max() > 0.1


def test_styanut_b_znacheniya():
    assert DKB.styanut_b(1.0, 3.0, 4) == 1.0 and DKB.styanut_b(1.0, 3.0, 5) == pytest.approx(1.0 + 5 / 15 * 2.0) and DKB.styanut_b(2.0, 0.0, 10) == pytest.approx(1.0)


def test_plohie_vhody_otkaz():
    d = sint()
    a = list(chisla(d))
    a[4] = a[4].copy()
    a[4][2] = 0.0  # rv = 0 на строке гэпа
    with pytest.raises(ValueError):
        DKB.koef_po_bumagam(*a)


# ---- настоящие ряды: ДКб без различий в c_i равен цепочке Г7д; на h22 слой пуст ----------------------------------------------------------------
@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


def srez(h, a, b):
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


def test_dkb_bez_razlichij_v_ci_ravno_cepochke_g7d_i_sloj_dejstvuet(ktx, monkeypatch):
    df, cols = srez(5, "2017-01-03", "2019-12-31")
    x = CS.podgotovka(5, df, cols, ktx)
    g7d = G7.cepochka7(x["E"], x["E0"], x["c"], 1, 1)[0]
    f, ex, _ = DKB.cepochka_dkb(x["E"], x["E0"], x["c"])
    assert np.abs(f / g7d - 1).max() > 1e-4 and (ex["dkb_c"] != ex["dk_c"]).any()  # слой действует: у части бумаг n_i ≥ 5
    with monkeypatch.context() as mp:
        mp.setattr(DKB, "MIN_STROK_B", 10 ** 9)
        f0, _, _ = DKB.cepochka_dkb(x["E"], x["E0"], x["c"])
    np.testing.assert_array_equal(f0, g7d)  # c_i = c везде — Г7д побитно
    gap = x["c"]["gap"] == 1
    assert (f[~gap] == g7d[~gap]).all()  # вне строк гэпа прогноз не меняется


def test_dkb_na_h22_pust_i_mutaciya_e_sloj_na_h22_lovitsya(ktx, monkeypatch):
    assert DKB.gorizonty_dkb() == (1, 5) and CS.spisok_variantov(22)["G15_DKb"][1] == (0, 0) and CS.spisok_variantov(5)["G15_DKb"][1] == (1, 0) and "G15_DKb_k" not in CS.spisok_variantov(22)
    df, cols = srez(22, "2017-01-03", "2025-12-31")
    r = G.schitat_h(22, df, cols, ktx, {k: v for k, v in CS.spisok_variantov(22).items() if k in ("G7d", "G15_DKb")})
    np.testing.assert_array_equal(r["F"]["G15_DKb"], r["F"]["G7d"])  # на h22 слой пуст
    assert (CS.podgotovka(22, df, cols, ktx)["c"]["gap"] == 1).sum() == 0  # в настоящих данных h22 строк гэпа нет: по числам мутация (е) не видна, её ловит состав варианта
    with monkeypatch.context() as mp:
        mp.setattr(DKB, "GORIZONTY", (1, 5, 22))
        assert CS.spisok_variantov(22)["G15_DKb"][1] == (1, 0) and "G15_DKb_k" in CS.spisok_variantov(22)  # мутация (е): слой включён на h22 — проверка состава выше падает


def test_dkb_utechka_nastoyashchie_ryady_i_mutaciya_a(ktx, monkeypatch):
    a, b = G.DATY_UTECHKI["2022-01-24"]
    df, cols = srez(5, a, b)
    x = CS.podgotovka(5, df, cols, ktx)
    d = np.datetime64(pd.Timestamp("2022-01-24"))
    d2, k2 = G.podmena15(df, cols, ktx, d)
    y = CS.podgotovka(5, d2, cols, k2)
    ok = df["date"].to_numpy("datetime64[ns]") <= d
    f, ex, _ = DKB.cepochka_dkb(x["E"], x["E0"], x["c"])
    g, ey, _ = DKB.cepochka_dkb(y["E"], y["E0"], y["c"])
    assert np.array_equal(f[ok], g[ok]) and np.array_equal(ex["dkb_c"][ok], ey["dkb_c"][ok]) and (ex["dkb_c"][ok] != ex["dk_c"][ok]).any()  # прогноз на d не меняется; слой действует
    with monkeypatch.context() as mp:
        mp.setattr(DKB, "izvestnye_b", lambda tp_sorted, mes: np.full(len(mes), len(tp_sorted)))
        f, ex, _ = DKB.cepochka_dkb(x["E"], x["E0"], x["c"])
        g, ey, _ = DKB.cepochka_dkb(y["E"], y["E0"], y["c"])
    assert not np.array_equal(ex["dkb_c"][ok], ey["dkb_c"][ok])  # мутация (а): утечка видна
