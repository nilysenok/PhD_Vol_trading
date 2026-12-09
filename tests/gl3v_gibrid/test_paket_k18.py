"""Пакет Z38: цепочки круга 18 (Г18д, Г18р, С18р) на синтетике (быстрые тесты; настоящие ряды — `test_paket_k18_real.py`). Известные ответы: слагаемое Др — после цепочки у Г18р и до Лп у С18р;
слой Дс «без слоя» при нулевых прежних датах = слой Д «без g²»; слагаемое Др остаётся прежним в вариантах «без слоя»; две смеси Дс и Др складываются в приращение слоя; параметры слоя Др по месяцам.
Мутации «слагаемое Др после Лп», «Лп по ошибкам без слагаемого», «смеси наоборот» ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug7_g7 as G, metr, paket_g7p as P7, paket_k18 as PK, paket_s as PS_, pravila_lp as LP, pravila_rs as PS
from tests.gl3v_gibrid.test_paket_s import rs_gamma_1, sint  # noqa: F401  (rs_gamma_1 — фикстура)


def lenta_sint():
    """Синтетическая лента с «прежними» датами Дс (`div_o_*` = нули) и столбцами c слоя Др (`dr_c`, `dr_c_o`; как после `paket_k18.dannye`)."""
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


def test_g18r_ravna_g18d_plyus_slagaemoe_posle_cepochki(dr_izvestnoe):
    df, cols = lenta_sint()
    fd = PK.cepochka(df, cols, 1, "G18d")[0]
    fr, _, _, ek = PK.cepochka(df, cols, 1, "G18r")
    np.testing.assert_allclose(fr, fd + terms(len(df))[0], rtol=1e-12)
    np.testing.assert_allclose(ek["dr_f0"], fd, rtol=1e-14)
    assert (np.abs(fr / fd - 1) > 1e-6).any() and "dr_term" not in PK.cepochka(df, cols, 1, "G18d")[3]  # слой действует; у Г18д слагаемого нет


def test_s18r_slagaemoe_do_lp_a_lp_po_oshibkam_s_slagaemym(dr_izvestnoe, rs_gamma_1):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 22, "S18r")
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
    f, r, c, ek = PK.cepochka(df, cols, 1, "G18d")
    out = PK.sloi(df, cols, f, r, c, ek, 1, "G18d")
    np.testing.assert_allclose(out["Дс"], out["Д"], rtol=1e-12)  # нет прежних событий: «без Дс» = «без g² нигде»
    mk = PK.T18.ds_maska(df).to_numpy()
    assert mk.any() and not mk.all()
    np.testing.assert_allclose(out["Дс: помеченные строки"][~mk], f[~mk], rtol=0, atol=0)  # вне помеченных — цепочка
    np.testing.assert_allclose(out["Дс: пересчёт оценок"][mk], f[mk], rtol=0, atol=0)
    np.testing.assert_allclose(out["Дс: помеченные строки"][mk], out["Дс"][mk], rtol=0, atol=0)


def test_smesi_skladyvayutsya_v_prirashchenie_sloya_i_mutaciya_naoborot_lovitsya(dr_izvestnoe):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 1, "G18r")
    out = PK.sloi(df, cols, f, r, c, ek, 1, "G18r")
    L0 = poteri(f, df["rv"])
    for sl in ("Дс", "Др"):
        L, a, b = (poteri(out[k], df["rv"]) for k in (sl, f"{sl}: помеченные строки", f"{sl}: пересчёт оценок"))
        assert (a - L0).sum() + (b - L0).sum() == pytest.approx((L - L0).sum(), abs=1e-9)
    assert abs((poteri(out["Др: помеченные строки"], df["rv"]) - L0).sum()) > 0  # слой Др действует на помеченных строках
    t_new, t_old = terms(len(df))
    mk = PK.T18.ds_maska(df).to_numpy() | (np.abs(t_new - t_old) > PK.EPS)  # помеченные строки Дс: флаг изменён либо слагаемое отличается
    nav = PK.chasti("Дс", f, out["Дс"], ~mk)  # мутация: смеси на маске наоборот
    ist, mut = (poteri(x["Дс: помеченные строки"], df["rv"]) - L0 for x in (out, nav))
    assert abs(ist.sum() - mut.sum()) > 1e-9 and np.allclose(ist[~mk], 0.0)


def test_slagaemoe_dr_ostayetsya_prezhnim_v_variantah_bez_sloya(dr_izvestnoe):
    df, cols = lenta_sint()
    fd, rd, cd, ed = PK.cepochka(df, cols, 1, "G18d")
    fr, rr, cr, er = PK.cepochka(df, cols, 1, "G18r")
    od, orr = PK.sloi(df, cols, fd, rd, cd, ed, 1, "G18d"), PK.sloi(df, cols, fr, rr, cr, er, 1, "G18r")
    t = terms(len(df))[0]
    for k in P7.SLOI:
        np.testing.assert_allclose(orr[k], od[k] + t, rtol=1e-12)  # слой основы убран, слагаемое то же
    np.testing.assert_allclose(orr["Др"], fd, rtol=1e-14)  # без Др — Г18д
    _, t_old = PK.bez_ds(df, cols, 1, "G18r")
    np.testing.assert_allclose(t_old, terms(len(df))[1], rtol=0, atol=0)  # без Дс слагаемое — по прежним датам


def test_sloi_s18r_sostav_i_bez_dr_ravno_c18d(dr_izvestnoe, rs_gamma_1):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 22, "S18r")
    out = PK.sloi(df, cols, f, r, c, ek, 22, "S18r")
    assert [k for k in out if ":" not in k] == [*PS_.SLOI, "Дс", "Др"] and all(np.isfinite(v).all() and (v > 0).all() for v in out.values())
    np.testing.assert_allclose(out["Др"], PS_.cepochka(df, cols, 22)[0], rtol=1e-14)  # без Др — С18д
    s2 = PS.s2_ryada(df)
    np.testing.assert_allclose(out["Лп"], PS_.sloi_s(r["Eplus"], r["Eplus0"], c, s2, ("Rs",), term=terms(len(df))[0])[0], rtol=1e-12)  # Лп убран, слагаемое то же
    assert PK.zapis("S18r")["ne_vhodit"](1) == ("Рс",) and "ne_vhodit" not in PK.zapis("G18r")


def test_parametry_dr_p_c_i_slagaemoe_po_mesyacam(dr_izvestnoe):
    df, cols = lenta_sint()
    f, r, c, ek = PK.cepochka(df, cols, 1, "G18r")
    t = PK.mnozhiteli(df, c, r, ek, 1, "G18r")
    sl = t[t["imya"] == "Др: слагаемое"].set_index("klyuch")
    mes = pd.DatetimeIndex(df["date"]).strftime("%Y-%m")
    tt = terms(len(df))[0]
    assert sl.loc["2019-03", "n"] == int(((mes == "2019-03") & (tt > 0)).sum())
    assert sl.loc["2019-03", "znachenie"] == pytest.approx(3e-6, rel=1e-12)
    assert {"Др: p̂", "Др: коэффициент c", "ДК: коэффициент c"} <= set(t["imya"])
    assert (t[t["imya"] == "Др: коэффициент c"]["znachenie"] == 1.0).all()
    bad = df.assign(dr_c=np.arange(len(df)) % 2 + 1.0)  # c меняется внутри месяца — отказ
    with pytest.raises(ValueError):
        PK.dr_parametry(bad, ek)
