"""Пакет Z47: цепочки круга 19 (Г19д, Г19р, С19р) на синтетике (быстрые тесты; настоящие ряды — `test_paket_k19_real.py`). Известные ответы: слагаемое Др — после цепочки у Г19р и до Лп у С19р;
слой Дс «без слоя» при нулевых прежних датах = слой Д «без g²»; слагаемое Др остаётся прежним в вариантах «без слоя»; смеси Дс и Др складываются в приращение слоя; параметры слоя Др по месяцам (p̂, a, n);
части слоя Др по видам рекомендаций (утверждённые, отклонённые, перенесённые, изменённые) складываются в приращение слоя на помеченных строках, строка, где действуют две рекомендации, делится поровну.
Мутации «слагаемое Др после Лп», «Лп по ошибкам без слагаемого», «смеси наоборот», «строка не делится между рекомендациями», «знак вклада наоборот» ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug19_ab_tabl as T19, krug7_g7 as G, metr, paket_g7p as P7, paket_k19 as PK, paket_s as PS_, pravila_lp as LP, pravila_rs as PS
from tests.gl3v_gibrid.test_paket import BUMAGI, panel17
from tests.gl3v_gibrid.test_paket_s import rs_gamma_1, sint  # noqa: F401  (rs_gamma_1 — фикстура)


def lenta_sint():
    """Синтетическая лента с «прежними» датами Дс (`div_o_*` = нули) и столбцами c слоя Др (`dr_c`, `dr_c_o`; как после `paket_k19.dannye`)."""
    df, cols, *_ = sint()
    return df.assign(div_o_gap_tp=0.0, div_o_g2=0.0, dr_c=1.0, dr_c_o=1.0), cols


def terms(n: int) -> tuple:
    """Известные слагаемые Др: по датам Дс — 3e-6 на каждой 9-й строке, по прежним датам — 2e-6 на каждой 7-й."""
    i = np.arange(n)
    return np.where(i % 9 == 0, 3e-6, 0.0), np.where(i % 7 == 0, 2e-6, 0.0)


@pytest.fixture
def dr_izvestnoe(monkeypatch):
    """Подмена слоя Др известным рядом (знание фактов не нужно): `sloj_dr`."""
    def f(df, c_row, staroe=False):
        t = terms(len(df))[1 if staroe else 0]
        return dict(term=t, g2=t, phat=np.where(t > 0, 0.5, 0.0), n_ev=(t > 0).astype(int))
    monkeypatch.setattr(PK, "sloj_dr", f)


def poteri(f, rv) -> np.ndarray:
    return np.asarray(metr.qlike(np.asarray(f, float), np.asarray(rv, float)))


def test_g19r_ravna_g19d_plyus_slagaemoe_posle_cepochki(dr_izvestnoe):
    df, cols = lenta_sint()
    fd = PK.cepochka(df, cols, 1, "G19d")[0]
    fr, _, _, ek = PK.cepochka(df, cols, 1, "G19r")
    np.testing.assert_allclose(fr, fd + terms(len(df))[0], rtol=1e-12)
    np.testing.assert_allclose(ek["dr_f0"], fd, rtol=1e-14)
    assert (np.abs(fr / fd - 1) > 1e-6).any() and "dr_term" not in PK.cepochka(df, cols, 1, "G19d")[3]  # слой действует; у Г19д слагаемого нет


def test_s19r_slagaemoe_do_lp_a_lp_po_oshibkam_s_slagaemym(dr_izvestnoe, rs_gamma_1):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 22, "S19r")
    tid, date, tp, rv = c["a"]
    t = terms(len(df))[0]
    L = PS.sloj_rs(date, tp, rv, tid, r["Eplus"], r["Eplus0"], PS.s2_ryada(df))
    f_rs = G.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
    honest = (f_rs + t) * LP.mnozhiteli_lp(date, tp, rv, f_rs + t, 0)["m"]
    np.testing.assert_allclose(f, honest, rtol=1e-12)
    after = f_rs * LP.mnozhiteli_lp(date, tp, rv, f_rs, 0)["m"] + t  # мутация: слагаемое после Лп
    lp_bez = (f_rs + t) * LP.mnozhiteli_lp(date, tp, rv, f_rs, 0)["m"]  # мутация: Лп по ошибкам без слагаемого
    assert np.abs(after / f - 1).max() > 1e-6 and np.abs(lp_bez / f - 1).max() > 1e-6  # тест различает порядок слоёв
    np.testing.assert_allclose(ek["dr_term"], t, rtol=0, atol=0)


def test_dc_bez_sloya_pri_nulevyh_prezhnih_datah_ravno_sloyu_d(dr_izvestnoe):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 1, "G19d")
    out = PK.sloi(df, cols, f, r, c, ek, 1, "G19d")
    np.testing.assert_allclose(out["Дс"], out["Д"], rtol=1e-12)  # нет прежних событий: «без Дс» = «без g² нигде»
    mk = PK.T18.ds_maska(df).to_numpy()
    assert mk.any() and not mk.all()
    np.testing.assert_allclose(out["Дс: помеченные строки"][~mk], f[~mk], rtol=0, atol=0)  # вне помеченных — цепочка
    np.testing.assert_allclose(out["Дс: пересчёт оценок"][mk], f[mk], rtol=0, atol=0)
    np.testing.assert_allclose(out["Дс: помеченные строки"][mk], out["Дс"][mk], rtol=0, atol=0)


def test_smesi_skladyvayutsya_v_prirashchenie_sloya_i_mutaciya_naoborot_lovitsya(dr_izvestnoe):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 1, "G19r")
    out = PK.sloi(df, cols, f, r, c, ek, 1, "G19r")
    L0 = poteri(f, df["rv"])
    for sl in ("Дс", "Др"):
        L, a, b = (poteri(out[k], df["rv"]) for k in (sl, f"{sl}: помеченные строки", f"{sl}: пересчёт оценок"))
        assert (a - L0).sum() + (b - L0).sum() == pytest.approx((L - L0).sum(), abs=1e-9)
    assert abs((poteri(out["Др: помеченные строки"], df["rv"]) - L0).sum()) > 0  # слой Др действует на помеченных строках
    t_new, t_old = terms(len(df))
    mk = PK.T18.ds_maska(df).to_numpy() | (np.abs(t_new - t_old) > PK.EPS)  # помеченные строки Дс: флаг изменён либо слагаемое отличается
    nav = PK.PK18.chasti("Дс", f, out["Дс"], ~mk)  # мутация: смеси на маске наоборот
    ist, mut = (poteri(x["Дс: помеченные строки"], df["rv"]) - L0 for x in (out, nav))
    assert abs(ist.sum() - mut.sum()) > 1e-9 and np.allclose(ist[~mk], 0.0)


def test_slagaemoe_dr_ostayetsya_prezhnim_v_variantah_bez_sloya(dr_izvestnoe):
    df, cols = lenta_sint()
    fd, rd, cd, ed = PK.cepochka(df, cols, 1, "G19d")
    fr, rr, cr, er = PK.cepochka(df, cols, 1, "G19r")
    od, orr = PK.sloi(df, cols, fd, rd, cd, ed, 1, "G19d"), PK.sloi(df, cols, fr, rr, cr, er, 1, "G19r")
    t = terms(len(df))[0]
    for k in P7.SLOI:
        np.testing.assert_allclose(orr[k], od[k] + t, rtol=1e-12)  # слой основы убран, слагаемое то же
    np.testing.assert_allclose(orr["Др"], fd, rtol=1e-14)  # без Др — Г19д
    _, t_old = PK.bez_ds(df, cols, 1, "G19r")
    np.testing.assert_allclose(t_old, terms(len(df))[1], rtol=0, atol=0)  # без Дс слагаемое — по прежним датам


def test_sloi_s19r_sostav_i_bez_dr_ravno_c19d(dr_izvestnoe, rs_gamma_1):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 22, "S19r")
    out = PK.sloi(df, cols, f, r, c, ek, 22, "S19r")
    assert [k for k in out if ":" not in k] == [*PS_.SLOI, "Дс", "Др"] and all(np.isfinite(v).all() and (v > 0).all() for v in out.values())
    np.testing.assert_allclose(out["Др"], PS_.cepochka(df, cols, 22)[0], rtol=1e-14)  # без Др — С19д
    s2 = PS.s2_ryada(df)
    np.testing.assert_allclose(out["Лп"], PS_.sloi_s(r["Eplus"], r["Eplus0"], c, s2, ("Rs",), term=terms(len(df))[0])[0], rtol=1e-12)  # Лп убран, слагаемое то же
    assert PK.zapis("S19r")["ne_vhodit"](1) == ("Рс",) and "ne_vhodit" not in PK.zapis("G19r")
    assert "gruppy" in PK.zapis("G19r") and "gruppy" in PK.zapis("S19r") and "gruppy" not in PK.zapis("G19d")


# ---- параметры слоя Др и части слоя по видам рекомендаций --------------------------------------------------------------------------------------
def rek(t: str, R: str, X: str, gap: str, utv: bool, ishod: str, dps: float = 1.0) -> dict:
    return dict(ticker=t, record_date=pd.Timestamp(gap), gap=pd.Timestamp(gap), R=pd.Timestamp(R), X=pd.Timestamp(X), dps=dps, utv=utv, ishod=ishod)


# две рекомендации одной бумаги в один день гэпа (утверждённая и отклонённая — строка делится поровну), по одной у трёх других бумаг
REKI = [rek(BUMAGI[0], "2019-01-10", "2019-03-05", "2019-02-20", True, "утверждена"), rek(BUMAGI[0], "2019-01-15", "2019-03-05", "2019-02-20", False, "otkloneno"),
        rek(BUMAGI[1], "2019-02-01", "2019-06-03", "2019-05-15", False, "otkloneno"), rek(BUMAGI[2], "2019-04-01", "2019-08-01", "2019-06-12", False, "pereneseno"),
        rek(BUMAGI[3], "2019-04-01", "2019-08-01", "2019-07-10", False, "utverzhdeno_inache"), rek(BUMAGI[4], "2019-04-01", "2019-08-01", "2019-07-24", True, "утверждена")]


@pytest.fixture
def nabor_sint(monkeypatch):
    e = pd.DataFrame(REKI)
    monkeypatch.setattr(PK, "nabor_dr", lambda staroe=False: e)
    return e


def lenta_gruppy():
    """17 бумаг × рабочие даты ноябрь 2018 — декабрь 2019; цепочка = основа + слагаемое на строках действующих рекомендаций (tp = день гэпа, R ≤ date < X; таких строк пять: у первой бумаги действуют две рекомендации);
    основа — rv·0,8, слагаемое — rv·0,15, цепочка — rv·0,95: на этих строках цепочка лучше основы (выигрыш, минус)."""
    P = panel17(pd.bdate_range("2018-11-01", "2019-12-31"), {}, seed=3)
    act = np.zeros(len(P), bool)
    for r in REKI:
        act |= ((P["ticker"] == r["ticker"]) & (P["tp"] == r["gap"]) & (P["date"] >= r["R"]) & (P["date"] < r["X"])).to_numpy()
    f_d = P["rv"].to_numpy() * 0.8
    term = np.where(act, P["rv"].to_numpy() * 0.15, 0.0)
    return P, f_d, term, act


def test_gruppa_vidy_rekomendacij():
    assert PK.gruppa(True, "утверждена") == "утверждённые" and PK.gruppa(False, "otkloneno") == "отклонённые" and PK.gruppa(False, "pereneseno") == "перенесённые"
    assert PK.gruppa(False, "utverzhdeno_inache") == PK.gruppa(False, "изменена") == PK.gruppa(False, "izmeneno") == "изменённые"
    assert PK.gruppa(False, "otozvano") == "отозванные" and PK.gruppa(False, "исход не назван") == "исход не назван"


def test_gruppy_summa_ravna_prirashcheniyu_sloya_na_pomechennyh_strokah_i_delenie_porovnu(nabor_sint):
    P, f_d, term, act = lenta_gruppy()
    assert int(act.sum()) == 5  # строки пяти дней гэпа (R ≤ date < X, tp = день гэпа)
    f = f_d + term
    out = PK.gruppy(P, f, f_d, term, "full")
    m_c = metr.m17(P.assign(f_x=f), "f_x", (2017, 2025))
    m_b = metr.m17(P.assign(f_x=f_d), "f_x", (2017, 2025))
    vse = ("утверждённые", "отклонённые", "перенесённые", "изменённые")
    dec = {g: m_c - out[f"Др: {g}"]["full"] for g in vse}  # вклад вида: М17 цепочки − М17 без вида
    assert sum(dec.values()) == pytest.approx(m_c - m_b, abs=1e-14)  # части складываются в приращение слоя
    assert out["Др: неутверждённые, перенесённые и изменённые (все)"]["full"] == pytest.approx(m_c - sum(dec[g] for g in vse[1:]), abs=1e-14)
    assert all(v < 0 for v in dec.values())  # цепочка лучше основы, у каждого вида — выигрыш (минус)
    # известный ответ: строка бумаги 0 в день гэпа — две рекомендации (утверждённая и отклонённая) делят вклад строки пополам
    L = poteri(f, P["rv"]) - poteri(f_d, P["rv"])
    n = P.groupby("ticker")["rv"].transform("size").to_numpy()
    w = L / (17 * n)
    row = lambda t: w[(P["ticker"] == BUMAGI[t]).to_numpy() & act].sum()  # noqa: E731  (вклад единственной строки бумаги t)
    assert dec["утверждённые"] == pytest.approx(row(4) + row(0) / 2, abs=1e-14) and dec["отклонённые"] == pytest.approx(row(1) + row(0) / 2, abs=1e-14)
    assert dec["перенесённые"] == pytest.approx(row(2), abs=1e-14) and dec["изменённые"] == pytest.approx(row(3), abs=1e-14)


def test_gruppy_mutacii_ne_porovnu_i_znak_naoborot_lovyatsya(nabor_sint):
    P, f_d, term, act = lenta_gruppy()
    f = f_d + term
    out = PK.gruppy(P, f, f_d, term, "full")
    m_c, m_b = (metr.m17(P.assign(f_x=x), "f_x", (2017, 2025)) for x in (f, f_d))
    ist = sum(m_c - out[f"Др: {g}"]["full"] for g in ("утверждённые", "отклонённые", "перенесённые", "изменённые"))
    assert ist == pytest.approx(m_c - m_b, abs=1e-14)
    masks = [mk & (term > 0) for mk in T19.aktivnost(P, pd.DataFrame(REKI))]
    m, v = PK.T18.vklad_strok(P.assign(f_base=f_d, f_chain=f), "base", "chain", (2017, 2025))
    vf = v.reindex(P.index, fill_value=0.0).to_numpy()
    ne_porovnu = sum(float(vf[mk].sum()) for mk in masks)  # мутация: строка с двумя рекомендациями засчитана обеим целиком
    assert abs(ne_porovnu - (m_c - m_b)) > 1e-9  # сумма по видам перестаёт равняться приращению слоя
    assert abs(-ist - (m_c - m_b)) > 1e-9  # мутация «знак наоборот»: сумма перестаёт равняться приращению


def test_gruppy_sreza_perioda_i_vidy_bez_rekomendacij(nabor_sint):
    P, f_d, term, act = lenta_gruppy()
    out = PK.gruppy(P, f_d + term, f_d, term, "full")
    assert set(out["Др: утверждённые"]) == {"full", "full_bez2022"} and set(PK.gruppy(P, f_d + term, f_d, term, "T2019")["Др: утверждённые"]) == {"T2019"}
    assert "Др: отозванные" not in out and "Др: исход не назван" not in out  # видов без рекомендаций в наборе нет
    nol = PK.gruppy(P, f_d, f_d, np.zeros(len(P)), "full")  # слагаемого нет — все части нулевые: М17 без вида = М17 цепочки
    m = metr.m17(P.assign(f_x=f_d), "f_x", (2017, 2025))
    assert all(v["full"] == pytest.approx(m, abs=1e-15) for v in nol.values())


def test_parametry_dr_p_a_n_c_i_slagaemoe_po_mesyacam(dr_izvestnoe, nabor_sint):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 1, "G19r")
    t = PK.mnozhiteli(df, c, r, ek, 1, "G19r")
    sl = t[t["imya"] == "Др: слагаемое"].set_index("klyuch")
    mes = pd.DatetimeIndex(df["date"]).strftime("%Y-%m")
    tt = terms(len(df))[0]
    assert sl.loc["2019-03", "n"] == int(((mes == "2019-03") & (tt > 0)).sum())
    assert sl.loc["2019-03", "znachenie"] == pytest.approx(3e-6, rel=1e-12)
    assert {"Др: p̂", "Др: коэффициент c", "ДК: коэффициент c"} <= set(t["imya"])
    assert (t[t["imya"] == "Др: коэффициент c"]["znachenie"] == 1.0).all()
    ph = t[t["imya"] == "Др: p̂"]
    x = lambda mesyac, k: ph[(ph["klyuch"] == mesyac) & ph["komponenta"].str.startswith(k)].iloc[0]  # noqa: E731
    # первая торговая дата месяца: 01.02.2019 — исходов нет (первые X = 05.03.2019); 01.04.2019 — два исхода 05.03 (утверждена и отклонена): n = 2, a = 1, p̂ = 2/4; 01.07.2019 — плюс исход 03.06: n = 3, a = 1, p̂ = 2/5
    assert (x("2019-02", "p̂").znachenie, x("2019-02", "a").znachenie, x("2019-02", "p̂").n) == (0.5, 0.0, 0)
    assert x("2019-04", "p̂").znachenie == pytest.approx(2 / 4) and x("2019-04", "a").znachenie == 1.0 and x("2019-04", "p̂").n == 2
    assert x("2019-07", "p̂").znachenie == pytest.approx(2 / 5) and x("2019-07", "a").znachenie == 1.0 and x("2019-07", "p̂").n == 3
    assert x("2019-02", "число").znachenie == 3.0 and x("2019-04", "число").znachenie == 6.0  # рекомендаций известно (R ≤ дата): три к 01.02 (R 10.01, 15.01, 01.02), все шесть к 01.04
    bad = df.assign(dr_c=np.arange(len(df)) % 2 + 1.0)  # c меняется внутри месяца — отказ
    with pytest.raises(ValueError):
        PK.dr_parametry(bad, ek)
