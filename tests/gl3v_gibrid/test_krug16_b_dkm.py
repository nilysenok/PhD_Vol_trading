"""Круг 16, часть Б (Z28, К19): слой ДКм — ДКб со стягиванием n_i/(n_i + 5). Известный ответ (минимум QLIKE при F⁰ = 1, g² = 1 и постоянном rv равен c = rv − 1): c_i = c + n_i/(n_i + 5)·(ĉ_i − c), при n_i < 5 c_i = c, ĉ_i ≥ 0;
со стягиванием 10 слой воспроизводит ДКб до бита; контроль — коэффициенты переставлены между бумагами по кругу; оценка только по строкам tp ≤ d₀; слой на h22 пуст;
мутации (в) стягивание n/(n + 30), (а) оценка ĉ_i со строками tp > d₀ (через оценку ДКб), на настоящих рядах — «прогноз на d не меняется при подмене rv со строк tp > d»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug16_b as G, pravila_dk as DK, pravila_dkb as DKB, pravila_dkm as DKM

ND = 120
RV = {0: 3.0, 1: 2.0, 2: 0.5}  # ĉ = rv − 1: 2,0; 1,0; −0,5 → 0 (граница c ≥ 0)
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


def chisla(d):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["F0"].to_numpy(), d["g2"].to_numpy(), d["rv"].to_numpy(), d["gap"].to_numpy() == 1, d["tid"].to_numpy(), np.ones(len(d)))


def oracle(d, K=5, perest=0):
    """c_i «в лоб»: на первый торговый день месяца d₀ по строкам гэпа бумаги с tp ≤ d₀: n_i, ĉ_i = max(0, rv − 1) (постоянный rv), c = 1; стягивание n/(n + K)."""
    d0 = DK.nachalo_mesyaca(d["date"].to_numpy("datetime64[ns]"))
    out = np.ones(len(d))
    for q in np.unique(d0):
        for t in range(3):
            k = ((d["tid"] == t) & (d["gap"] == 1) & (d["tp"].to_numpy("datetime64[ns]") <= q)).sum()
            ch = max(0.0, RV[t] - 1.0)
            out[(d0 == q) & (d["tid"] == (t - perest) % 3).to_numpy()] = 1.0 if k < 5 else 1.0 + k / (k + K) * (ch - 1.0)
    return out


def test_ci_izvestnyj_otvet_styazhenie_n_plyus_pyat():
    d = sint()
    r = DKM.koef_po_bumagam_m(*chisla(d))
    np.testing.assert_allclose(r["c"], oracle(d), rtol=0, atol=2e-4)  # ĉ_i — на сетке 0,01 с уточнением: допуск 2e-4
    t = r["tab"]
    assert DKM.K_STYAG_M == 5 and (t["c_hat"].dropna() >= 0).all()
    assert (t.loc[t["n_i"] < 5, "c_i"] == t.loc[t["n_i"] < 5, "c"]).all() and (t["n_i"] >= 5).any() and (t["n_i"] < 5).any()
    big = t[(t["bumaga"] == 0) & (t["n_i"] >= 5)].iloc[-1]
    assert big["c_i"] == pytest.approx(1.0 + big["n_i"] / (big["n_i"] + 5) * (2.0 - 1.0), abs=2e-4)  # ручной ответ: ĉ = 2, c = 1
    assert np.abs(r["c"] - oracle(d, K=10)).max() > 0.01  # не стягивание ДКб (n/(n + 10))


def test_so_styazheniem_10_ravno_dkb_do_bita(monkeypatch):
    d = sint()
    with monkeypatch.context() as mp:
        mp.setattr(DKM, "K_STYAG_M", 10)
        m = DKM.koef_po_bumagam_m(*chisla(d))
    b = DKB.koef_po_bumagam(*chisla(d))
    assert np.array_equal(m["c"], b["c"]) and np.array_equal(m["tab"]["c_hat"].to_numpy(), b["tab"]["c_hat"].to_numpy(), equal_nan=True)
    assert np.abs(DKM.koef_po_bumagam_m(*chisla(d))["c"] - b["c"]).max() > 0.01  # при 5 — другие числа: сравнение не вхолостую


def test_kontrol_koefficienty_pereostavleny_mezhdu_bumagami_po_krugu():
    d = sint()
    a, k = DKM.koef_po_bumagam_m(*chisla(d)), DKM.koef_po_bumagam_m(*chisla(d), perest=1)
    np.testing.assert_allclose(k["c"], oracle(d, perest=1), rtol=0, atol=2e-4)
    assert np.abs(k["c"] - a["c"]).max() > 0.1


def test_ocenka_tolko_po_izvestnym_strokam_budushchee_ne_vlyaet():
    d = sint()
    k = 80
    a = DKM.koef_po_bumagam_m(*chisla(d))["c"]
    b = DKM.koef_po_bumagam_m(*chisla(sint(rv_pozzhe=5.0, d_pozzhe=k)))["c"]
    ok = (d["date"] <= pd.bdate_range("2018-01-02", periods=ND + 1)[k]).to_numpy()
    assert np.array_equal(a[ok], b[ok]) and np.abs(a[~ok] - b[~ok]).max() > 0.1


def test_mutaciya_v_styazhenie_n_plyus_30_lovitsya(monkeypatch):
    d = sint()
    with monkeypatch.context() as mp:
        mp.setattr(DKM, "K_STYAG_M", 30)
        assert np.abs(DKM.koef_po_bumagam_m(*chisla(d))["c"] - oracle(d)).max() > 0.05


def test_mutaciya_a_ocenka_so_strokami_tp_bolshe_d0_lovitsya(monkeypatch):
    d = sint()
    k = 80
    ok = (d["date"] <= pd.bdate_range("2018-01-02", periods=ND + 1)[k]).to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(DKB, "izvestnye_b", lambda tp_sorted, mes: np.full(len(mes), len(tp_sorted)))
        a, b = DKM.koef_po_bumagam_m(*chisla(d))["c"], DKM.koef_po_bumagam_m(*chisla(sint(rv_pozzhe=5.0, d_pozzhe=k)))["c"]
        assert np.abs(a - oracle(d)).max() > 0.05 and np.abs(a[ok] - b[ok]).max() > 0.1


def test_dkm_na_h22_pust_i_kontrolya_net():
    s22, s5 = G.spisok(22), G.spisok(5)
    assert s22["G16b_DKm"] == ((), None) and "G16b_DKm_k" not in s22  # ряд равен Г7д
    assert s5["G16b_DKm"] == (("DKm",), None) and s5["G16b_DKm_k"] == (("DKm",), "DKm")
    assert set(s22) == {"G7d", "G16b_Pu", "G16b_Pu_k", "G16b_Osu", "G16b_Osu_k", "G16b_DKm"}
