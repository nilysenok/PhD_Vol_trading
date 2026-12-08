"""Круг 11 (Z16, К14): слой Кр — односторонняя подтяжка к короткому горизонту. Известный ответ «в лоб» (pandas, цикл по датам), ручной пример, выбор столбцов S (k < h), контроль (сдвиг ln S на 250 строк по бумагам),
0 до 126 известных дат и вне месяца пересчёта, оценка κ на синтетике с известным ответом, «прогноз на d не меняется при подмене rv со строк tp > d и прогнозов со строк date > d»; мутации (а) строка tp > d в оценке κ,
(б) b по всей выборке, (в) подтяжка двусторонняя, (г) в S ряд своего или более длинного горизонта, (е) слой применён к слагаемому g²; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_kr as PK, smes as S


def sint_kr(nt=4, nd=330, seed=0, informativnyj=True, lag=5):
    """nt бумаг × будни подряд (цель — следующий будний день). ln v — случайное блуждание рынка + своё; прогноз E0 видит уровень lag дат назад (медленный), ряд S (ln) — текущий уровень + шум (`informativnyj`) либо шум около E0.
    E = E0 + g² на строках гэпа (каждая 40-я строка)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=nd + 1)
    rynok = np.cumsum(rng.normal(0, 0.10, nd))
    rows = []
    for i in range(nt):
        svoj = np.cumsum(rng.normal(0, 0.05, nd))
        for j in range(nd):
            ln, k = np.log(1e-4) + rynok[j] + svoj[j], max(j - lag, 0)
            e0 = np.log(1e-4) + rynok[k] + svoj[k] + 0.1 * rng.normal()
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], rv=np.exp(ln + 0.2 * rng.normal()), E0=np.exp(e0), g2=4e-5 * float(j % 40 == 7),
                             lnS=(ln if informativnyj else e0) + 0.1 * rng.normal()))
    d = pd.DataFrame(rows)
    d["E"] = d["E0"] + d["g2"]
    return d


def args(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["ticker"].to_numpy(), d["E"].to_numpy(float), d["E0"].to_numpy(float), d["lnS"].to_numpy(float)


def oracle_kr(d, kappa, sdvig=0):
    """ln F* «в лоб»: x = ln S − ln F (ln S сдвинут по бумагам на `sdvig` строк), b на дату строки — среднее x по всем строкам с датой ≤ даты строки (цикл), z = max(0, x − b), ln F* = ln F + κ·z."""
    lnf, s = np.log(d["E0"].to_numpy()), d["lnS"].to_numpy().copy()
    if sdvig:
        for t in d["ticker"].unique():
            m = (d["ticker"] == t).to_numpy()
            s[m] = np.roll(s[m], sdvig)
    x, dates = s - lnf, d["date"].to_numpy()
    b = np.array([x[dates <= dt].mean() for dt in dates])
    return lnf + kappa * np.maximum(0.0, x - b)


# ---- известные ответы -------------------------------------------------------------------------------------------------------------------------
def test_formula_v_lob_fiksirovannaya_kappa_i_odnostoronnost():
    d = sint_kr()
    T = d["date"].nunique()
    r = PK.sloj_kr(*args(d), kappa=np.full(T, 0.4))
    np.testing.assert_allclose(np.log(r["E0"]), oracle_kr(d, 0.4), rtol=0, atol=1e-12)
    np.testing.assert_allclose(r["E"] / d["E"], r["E0"] / d["E0"], rtol=1e-13)  # Э умножено на то же отношение
    assert (r["E0"] >= d["E0"] * (1 - 1e-14)).all() and (r["E0"] > d["E0"] * (1 + 1e-9)).any()  # подтяжка только вверх и не вырождена
    z0 = PK.sloj_kr(*args(d), kappa=np.zeros(T))
    np.testing.assert_array_equal(z0["E0"], d["E0"].to_numpy())  # κ = 0 — ряд без изменений
    np.testing.assert_allclose(np.log(PK.sloj_kr(*args(d), kappa=np.ones(T))["E0"]), oracle_kr(d, 1.0), atol=1e-12)


def test_nebolshoj_primer_rukami():
    cal = pd.bdate_range("2018-01-02", periods=4)
    d = pd.DataFrame(dict(ticker=[0, 0, 0, 1, 1, 1], date=list(cal[:3]) * 2, tp=list(cal[1:]) * 2, rv=1.0, E0=1.0, lnS=[0.3, 0.1, -0.2, 0.1, 0.5, 0.0]))
    d["E"] = d["E0"]
    r = PK.sloj_kr(*args(d), kappa=np.full(3, 0.5))
    # ln F = 0, x = ln S; b по датам: (0,3 + 0,1)/2 = 0,2; (0,3 + 0,1 + 0,1 + 0,5)/4 = 0,25; сумма всех шести / 6 = 0,8/6
    b = np.array([0.2, 0.25, 0.8 / 6])
    z = np.maximum(0.0, d["lnS"].to_numpy() - np.tile(b, 2))
    np.testing.assert_allclose(z, [0.1, 0.0, 0.0, 0.0, 0.25, 0.0], atol=1e-15)
    np.testing.assert_allclose(np.log(r["E0"]), 0.5 * z, atol=1e-15)
    np.testing.assert_allclose(r["z"], z, atol=1e-15)


def test_kontrol_ln_s_sdvinut_na_250_strok_po_bumagam():
    d = sint_kr()
    T = d["date"].nunique()
    r = PK.sloj_kr(*args(d), sdvig=PK.SDVIG_KONTROL, kappa=np.full(T, 0.6))
    assert PK.SDVIG_KONTROL == 250
    np.testing.assert_allclose(np.log(r["E0"]), oracle_kr(d, 0.6, 250), atol=1e-12)
    assert np.abs(r["E0"] / PK.sloj_kr(*args(d), kappa=np.full(T, 0.6))["E0"] - 1).max() > 1e-3  # контроль отличается от настоящего слоя


def test_pustoj_sloj_na_gorizonte_bez_ryadov_s():
    d = sint_kr()
    a = list(args(d))
    a[-1] = None
    r = PK.sloj_kr(*a)
    np.testing.assert_array_equal(r["E0"], d["E0"].to_numpy())
    np.testing.assert_array_equal(r["E"], d["E"].to_numpy())
    assert (r["kappa"] == 0).all() and (r["kappa_row"] == 0).all() and r["tab"] is None


# ---- ряды S: только более короткие горизонты --------------------------------------------------------------------------------------------------
COLS = ["f_harj", "f_lgbm", "f_xgb", "f_h1_harj", "f_h1_xgb_opora", "f_h5_lgbm", "f_h22_xgb", "f_harc"]


def test_stolbcy_s_tolko_koroche_gorizonty():
    assert PK.stolbcy_s(COLS, 1) == []  # на h1 слой пуст
    assert PK.stolbcy_s(COLS, 5) == ["f_h1_harj", "f_h1_xgb_opora"]
    assert PK.stolbcy_s(COLS, 22) == ["f_h1_harj", "f_h1_xgb_opora", "f_h5_lgbm"]
    df = pd.DataFrame({"f_h1_harj": [1e-4, 2e-4], "f_h1_xgb_opora": [4e-4, 2e-4], "f_h5_lgbm": [9e-4, 9e-4], "f_harj": [5e-4, 5e-4]})
    np.testing.assert_allclose(PK.ln_s(df, list(df), 5), [np.log(2e-4), np.log(2e-4)], atol=1e-14)  # геометрическое среднее
    assert PK.ln_s(df, ["f_harj"], 5) is None


def test_mutaciya_g_v_s_ryad_svoego_ili_bolee_dlinnogo_gorizonta(monkeypatch):
    df = pd.DataFrame({"f_h1_harj": [1e-4], "f_h5_lgbm": [9e-4], "f_h22_xgb": [7e-4]})
    ok = PK.ln_s(df, list(df), 5)
    with monkeypatch.context() as mp:
        mp.setattr(PK, "koroche", lambda k, h: k <= h)  # мутация: k ≤ h
        assert PK.stolbcy_s(list(df), 5) == ["f_h1_harj", "f_h5_lgbm"] and PK.stolbcy_s(list(df), 22) == list(df)
        assert abs(PK.ln_s(df, list(df), 5)[0] - ok[0]) > 0.5  # тест различает: ln S изменился
    np.testing.assert_allclose(ok, np.log(1e-4))


# ---- оценка κ ---------------------------------------------------------------------------------------------------------------------------------
def test_kappa_nol_do_126_izvestnyh_dat_i_postoyanna_v_mesyace():
    d = sint_kr()
    r = PK.sloj_kr(*args(d))
    tab = r["tab"]
    assert (tab.loc[tab["nk"] < 126, "param"] == 0).all() and (tab.loc[tab["nk"] >= 126, "param"] > 0).any()
    D = np.unique(d["date"].to_numpy("datetime64[ns]"))
    mes = D.astype("datetime64[M]")
    for m in np.unique(mes):
        assert len(np.unique(r["kappa"][mes == m])) == 1  # κ меняется раз в месяц
    assert set(np.round(r["kappa"], 2)) <= set(PK.KAPPA) and len(PK.KAPPA) == 21 and PK.KAPPA[1] == 0.05 and PK.KAPPA[-1] == 1.0 and (r["kappa_row"] >= 0).all()


def vyigrysh_qlike(d, r):
    """Среднее QLIKE Э⁰ минус среднее QLIKE Э⁰* на строках после накопления 126 дат (плюс — слой помог)."""
    late = (d["date"] >= np.sort(d["date"].unique())[140]).to_numpy()
    ql = lambda f: (lambda q: q - np.log(q) - 1)(d["rv"].to_numpy()[late] / f[late])  # noqa: E731
    return float(ql(d["E0"].to_numpy()).mean() - ql(r["E0"]).mean())


def test_kappa_izvestnyj_otvet_informativnyj_ryad_s_i_shum():
    d = sint_kr()
    r = PK.sloj_kr(*args(d))
    assert r["tab"].loc[r["tab"]["nk"] >= 126, "param"].min() >= 0.5  # S видит текущий уровень, прогноз отстаёт на 5 дат: подтяжка выгодна
    assert vyigrysh_qlike(d, r) > 0.005
    dn = sint_kr(informativnyj=False)  # S — шум около прогноза: подтяжка выигрыша не даёт (κ при смещённом прогнозе может быть > 0, но потеря не падает)
    assert vyigrysh_qlike(dn, PK.sloj_kr(*args(dn))) < 0.001
    d = sint_kr()
    d["lnS"] = np.log(d["E0"])  # S = F: подтяжки нет, все кандидаты совпадают, ничья — меньшая κ
    r = PK.sloj_kr(*args(d))
    assert (r["kappa"] == 0).all() and (r["z"] == 0).all()
    np.testing.assert_array_equal(r["E0"], d["E0"].to_numpy())


def test_kappa_ne_zavisit_ot_neizvestnyh_strok():
    d = sint_kr()
    D = np.sort(d["date"].unique())
    r1 = PK.sloj_kr(*args(d))
    d2 = d.copy()
    d2.loc[d2["tp"] > D[200], "rv"] *= 5.0  # строки с tp после даты 200 неизвестны на датах ≤ 200
    r2 = PK.sloj_kr(*args(d2))
    ok = D <= D[200]
    np.testing.assert_array_equal(r1["kappa"][ok], r2["kappa"][ok])


# ---- утечка и мутации -------------------------------------------------------------------------------------------------------------------------
def podmena(d, dt):
    """Копия: rv со строк tp > d ×3,7; прогнозы (Э, Э⁰) со строк date > d — на свой случайный множитель строки, ln S — плюс своя случайная добавка (иначе ln S − ln F и b будущих строк не изменились бы)."""
    x = d.copy()
    x.loc[x["tp"] > dt, "rv"] *= 3.7
    m = (x["date"] > dt).to_numpy()
    rng = np.random.default_rng(5)
    k = rng.uniform(0.6, 1.6, int(m.sum()))
    x.loc[m, "E"] = x.loc[m, "E"].to_numpy() * k
    x.loc[m, "E0"] = x.loc[m, "E0"].to_numpy() * k
    x.loc[m, "lnS"] = x.loc[m, "lnS"].to_numpy() + rng.normal(0, 0.3, int(m.sum()))
    return x


def utechka_kr(d, daty, kappa=None):
    """Макс. |Δ| Э*, Э⁰*, κ на строках с датой ≤ d при подмене будущего."""
    T = d["date"].nunique()
    kw = dict(kappa=None if kappa is None else np.full(T, kappa))
    a, out = PK.sloj_kr(*args(d), **kw), 0.0
    for dt in daty:
        dt = np.datetime64(pd.Timestamp(dt))
        b = PK.sloj_kr(*args(podmena(d, dt)), **kw)
        ok = d["date"].to_numpy("datetime64[ns]") <= dt
        out = max(out, *(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in ("E", "E0", "kappa_row")))
    return out


DATY = ("2018-10-15", "2018-11-16", "2019-02-14")  # поправка на синтетике действует с июня 2018 (126 известных дат)


def test_utechka_sintetika_i_prinuditelnaya_kappa():
    assert PK.sloj_kr(*args(sint_kr()))["kappa"].max() > 0
    assert utechka_kr(sint_kr(), DATY) == 0.0 and utechka_kr(sint_kr(), DATY, kappa=0.5) == 0.0


def kappa_na_pervom_dne_mesyaca(posle):
    """Одна бумага, 200 дат; до первого дня месяца j0 (после ≥ 130 известных дат) rv = F, поэтому любая подтяжка (z > 0 на нечётных строках) только вредит, и по известным строкам κ = 0;
    после j0 rv = F·exp(posle·z): при `posle` = 1 подтяжка выгодна. Возвращает κ на j0."""
    cal = pd.bdate_range("2018-01-02", periods=201)
    D, n = cal[:200], 200
    j0 = int(np.flatnonzero((D.month != np.r_[D.month[1:], 0]) & (np.arange(n) > 130))[0]) + 1
    x = 0.5 * (np.arange(n) % 2)  # ln S − ln F: нечётные строки выше
    z_prib = 0.25 * (np.arange(n) % 2)  # ≈ max(0, x − b), b → 0,25
    after = np.arange(n) >= j0
    E0 = np.full(n, 1e-4)
    rv = E0 * np.exp(posle * z_prib * after)
    r = PK.sloj_kr(D.to_numpy(), cal[1:].to_numpy(), rv, np.zeros(n, int), E0, E0, np.log(E0) + x)
    return float(r["kappa"][j0]), j0


def test_mutaciya_a_kappa_s_strokami_tp_bolshe_d(monkeypatch):
    za, _ = kappa_na_pervom_dne_mesyaca(1.0)
    zb, _ = kappa_na_pervom_dne_mesyaca(0.0)
    assert za == 0.0 and zb == 0.0  # оценка по известным строкам не видит строк после d₀: ответ не зависит от будущего
    with monkeypatch.context() as mp:  # мутация: в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        ma, _ = kappa_na_pervom_dne_mesyaca(1.0)
        mb, _ = kappa_na_pervom_dne_mesyaca(0.0)
    assert ma > 0.0 and mb == 0.0  # κ стала зависеть от rv после d₀ — тест это ловит


def test_mutaciya_b_b_po_vsej_vyborke(monkeypatch):
    d = sint_kr()
    with monkeypatch.context() as mp:
        mp.setattr(PK, "b_proshloe", lambda x, dj, T: np.full(len(x), float(np.mean(x))))  # мутация: b — среднее по всей выборке
        assert utechka_kr(d, DATY, kappa=0.5) > 1e-6
    with monkeypatch.context() as mp:
        mp.setattr(PK, "nakopitelnoe_srednee", lambda x, dj, T: np.full(len(x), float(np.mean(x))))
        assert utechka_kr(d, DATY, kappa=0.5) > 1e-6


def test_mutaciya_v_podtyazhka_dvustoronnyaya(monkeypatch):
    d = sint_kr()
    T = d["date"].nunique()
    ok = PK.sloj_kr(*args(d), kappa=np.full(T, 0.5))
    assert (ok["E0"] >= d["E0"] * (1 - 1e-14)).all()
    with monkeypatch.context() as mp:
        mp.setattr(PK, "odnostoronnyaya", lambda u: np.asarray(u, float))  # мутация: без max(0, ·)
        m = PK.sloj_kr(*args(d), kappa=np.full(T, 0.5))
    assert (m["E0"] < d["E0"] * (1 - 1e-6)).any() and np.abs(np.log(m["E0"] / ok["E0"])).max() > 1e-3  # двусторонняя подтяжка опускает прогноз: тест ловит


def test_mutaciya_e_podtyazhka_primenena_k_slagaemomu_g2(monkeypatch):
    d = sint_kr()
    T = d["date"].nunique()
    d2 = d.assign(g2=d["g2"] * 3.0, E=lambda x: x["E0"] + x["g2"] * 3.0)  # те же Э⁰, другое слагаемое g²
    kap = np.full(T, 0.5)
    a, b = PK.sloj_kr(*args(d), kappa=kap), PK.sloj_kr(*args(d2), kappa=kap)
    np.testing.assert_array_equal(a["E0"], b["E0"])  # Э⁰* не зависит от g²
    gap = (d["g2"] > 0).to_numpy()
    assert gap.any()
    np.testing.assert_allclose(a["E"] / d["E"], a["E0"] / d["E0"], rtol=1e-13)  # g² внутри Э умножается на то же отношение, своей подтяжки у слагаемого нет
    with monkeypatch.context() as mp:
        mp.setattr(PK, "vhod_sloya", lambda E, E0: E)  # мутация: слой применён к ансамблю с g²
        am, bm = PK.sloj_kr(*args(d), kappa=kap), PK.sloj_kr(*args(d2), kappa=kap)
    assert np.abs(am["E0"][gap] - bm["E0"][gap]).max() > 1e-6  # тест ловит: Э⁰* стал зависеть от g²


# ---- плохие входы -----------------------------------------------------------------------------------------------------------------------------
def test_ploxie_vxody():
    d = sint_kr(nd=140)
    a = list(args(d))
    with pytest.raises(ValueError):
        PK.sloj_kr(*[x[:0] for x in a])  # пустая лента
    bad = list(a)
    bad[2] = a[2].copy()
    bad[2][3] = 0.0  # нулевой rv
    with pytest.raises(ValueError):
        PK.sloj_kr(*bad)
    bad = list(a)
    bad[4] = a[4].copy()
    bad[4][5] = -1.0  # отрицательный прогноз
    with pytest.raises(ValueError):
        PK.sloj_kr(*bad)
    perm = np.r_[np.arange(5, len(d)), np.arange(5)]  # строки не по порядку
    with pytest.raises(ValueError):
        PK.sloj_kr(*[x[perm] for x in a])
    with pytest.raises(ValueError):
        PK.ln_s(pd.DataFrame({"f_h1_harj": [1e-4, 0.0]}), ["f_h1_harj"], 5)  # нулевой ряд S
