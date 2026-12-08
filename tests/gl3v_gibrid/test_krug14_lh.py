"""Круг 14 (Z24, К17): слой Лх. Известные ответы: v из слоя Лп (`pravila_l`), τ — квантиль 95 % v строк строго прошлых дат (строки, а не даты), множитель exp(0,5·max(0, v − τ)) не ниже единицы, до 252 известных дат и до определения v — единица, контроль со сдвигом ряда v на 250 дат;
«прогноз на d не меняется при подмене rv со строк tp > d и f со строк date > d»; мутации (а) квантиль по всей выборке или с датой d, (в) множитель двусторонний; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import hvost as HV, pravila_l as PL, pravila_lh as LH

TICKERS = ("A", "B", "C")
ND = 430
VSPLESK = range(300, 322)


def sint(seed=0):
    """Лента (будни, tp — следующий будень), f ≈ 1e-4, ln(rv/f) ~ N(0; 0,3) и N(0; 1,2) в датах 300–321 (всплеск разброса); у бумаги C выпала пятая часть строк (число строк на дату неравное: квантиль по строкам ≠ по датам)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=ND + 1)
    rows = []
    for t in TICKERS:
        for j in range(ND):
            if t == "C" and rng.uniform() < 0.2:
                continue
            f = 1e-4 * float(np.exp(rng.normal(0.0, 0.1)))
            rows.append(dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j, f=f, rv=f * float(np.exp(rng.normal(0.0, 1.2 if j in VSPLESK else 0.3)))))
    return pd.DataFrame(rows)


def args(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["f"].to_numpy(float)


def oracle(d, sdvig=0):
    """Лх «в лоб»: v по датам — слой Лп; τ_j — np.quantile(v строк с датой < j, 0,95) по строкам; m = exp(0,5·max(0, v − τ)) при v, τ — числах и ≥ 252 известных датах."""
    r = PL.mnozhiteli_l(*args(d))
    v = r["s2"] - r["sb2"]
    if sdvig:
        v = np.roll(v, sdvig)
    dj, nk = r["dj"], r["nk"]
    vs, m = v[dj], np.ones(len(d))
    for i in range(len(d)):
        j = dj[i]
        pr = vs[dj < j]
        pr = pr[np.isfinite(pr)]
        if np.isfinite(vs[i]) and len(pr) and nk[j] >= 252:
            m[i] = np.exp(0.5 * max(0.0, vs[i] - np.quantile(pr, 0.95)))
    return m, vs


def test_lh_v_lob_odnostoronnij_i_do_252_dat_edinica():
    d = sint()
    r = LH.sloj_lh(*args(d))
    m, v = oracle(d)
    np.testing.assert_allclose(r["m"], m, rtol=1e-11)
    nk = PL.kalendar(*args(d)[:2])[2][d["j"].to_numpy()]
    assert (r["m"] >= 1.0).all() and (r["m"] > 1.0).any() and (r["m"][nk < 252] == 1.0).all()  # слой действует; множитель не ниже единицы; до 252 дат — единица
    assert np.isnan(v[nk < 126]).all() and (r["m"][~np.isfinite(v)] == 1.0).all()  # v определено с 126 известных дат
    np.testing.assert_array_equal(r["srab"], r["m"] > 1.0)


def test_lh_kvantil_po_strokam_a_ne_po_datam():
    d = sint()
    r = PL.mnozhiteli_l(*args(d))
    v = (r["s2"] - r["sb2"])[r["dj"]]
    j = 380
    pr = v[(r["dj"] < j) & np.isfinite(v)]
    pr_dat = np.unique(v[(r["dj"] < j) & np.isfinite(v)])  # по датам (уникальные v)
    assert np.quantile(pr, 0.95) != np.quantile(pr_dat, 0.95)  # чтения различимы на этих данных
    L = LH.sloj_lh(*args(d))
    i = int(np.flatnonzero(d["j"].to_numpy() == j)[0])
    assert L["tau"][i] == np.quantile(pr, 0.95) and L["v"][i] == v[i]


def test_lh_kontrol_sdvig_ryada_v_250_dat():
    d = sint()
    r = LH.sloj_lh(*args(d), sdvig=LH.SDVIG_KONTROL)
    m, vs = oracle(d, 250)
    assert LH.SDVIG_KONTROL == 250
    np.testing.assert_allclose(r["m"], m, rtol=1e-11)
    assert np.abs(r["m"] - LH.sloj_lh(*args(d))["m"]).max() > 1e-3


def test_lh_plohie_vhody_otkaz():
    d = sint()
    a = list(args(d))
    a[3] = a[3].copy()
    a[3][5] = 0.0
    with pytest.raises(ValueError):
        LH.sloj_lh(*a)
    with pytest.raises(ValueError, match="пуст"):
        LH.sloj_lh(*(np.array([], dtype=x.dtype) for x in args(d)))


# ---- утечка и мутации (а), (в) -----------------------------------------------------------------------------------------------------------------
def podmena(d, k):
    """rv со строк tp > даты номер k ×30 (разброс ошибок выше всплеска 300–321: меняет и v, и квантиль всей выборки); f со строк date > k ×1,7."""
    x = d.copy()
    x.loc[x["j"] + 1 > k, "rv"] *= 30.0
    x.loc[x["j"] > k, "f"] *= 1.7
    return x


def dmax(a, b):
    return float(np.max(np.where(np.isnan(a) & np.isnan(b), 0.0, np.nan_to_num(np.abs(a - b), nan=np.inf))))


def utechka(d, k=400):
    a, b = LH.sloj_lh(*args(d)), LH.sloj_lh(*args(podmena(d, k)))
    ok = (d["j"] <= k).to_numpy()
    return max(dmax(a[s][ok], b[s][ok]) for s in ("m", "v", "tau")), a, b


def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya():
    d = sint()
    u, a, b = utechka(d)
    ok = (d["j"] <= 400).to_numpy()
    assert u == 0.0 and a["srab"][ok].any()  # слой действует на проверяемых строках
    assert np.abs(a["m"][~ok] - b["m"][~ok]).max() > 1e-3  # после d подмена результат меняет: проверка не вхолостую


@pytest.mark.parametrize("side", ["right", "vsya"])
def test_mutaciya_a_kvantil_po_vsej_vyborke_ili_s_datoj_d_lovitsya(monkeypatch, side):
    d = sint()
    m, _ = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(HV, "konec_proshlogo", (lambda ds, T: np.searchsorted(ds, np.arange(T), side="right")) if side == "right" else (lambda ds, T: np.full(T, len(ds))))
        u, a, _ = utechka(d)
    assert np.abs(a["m"] - m).max() > 1e-4  # известный ответ нарушен
    assert side == "right" or u > 0  # по всей выборке — утечка из будущего


def test_mutaciya_v_mnozhitel_dvustoronnij_lovitsya(monkeypatch):
    d = sint()
    m, _ = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(LH, "odnostoronnij", lambda u: u)
        r = LH.sloj_lh(*args(d))
    assert r["m"].min() < 1.0 and np.abs(r["m"] - m).max() > 1e-3  # множитель опускается ниже единицы и расходится с известным ответом
