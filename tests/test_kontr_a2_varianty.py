"""K4: окно отбора «до года Y». Синтетика, без сети; медленный сквозной прогон — KONTR_SLOW=1."""
import os

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import a_varianty, dannye

CUT = pd.Timestamp("2022-07-01")


def sint(korni=7):
    """Одна бумага, случайное блуждание 2019-01-01 … 2023-06-30. Код пропускает год, если конец окна ≥ конца
    данных, поэтому «как напечатано» считает только 2022, «до года Y» — 2022 и 2023."""
    d = pd.bdate_range("2019-01-01", "2023-06-30")
    rng = np.random.default_rng(korni)
    x = np.zeros(len(d))                       # возврат к среднему (AR(1)), иначе S1/S2 не входят в сделки
    for i in range(1, len(d)):
        x[i] = 0.7 * x[i - 1] + rng.normal(0, 0.02)
    c = 100 * np.exp(x)
    o = np.r_[c[0], c[:-1]]                    # open = прошлое закрытие: красные/зелёные свечи как фильтр S1/S2
    return pd.DataFrame({"ticker": "X", "date": d, "open": o, "high": np.maximum(o, c) * 1.005,
                         "low": np.minimum(o, c) * 0.995, "close": c, "volume": rng.lognormal(13, 0.5, len(d))})


def isportit(ceny):
    """Цены с CUT и позже — умножены на exp(N(0; 0,35)), по строкам (OHLCV вместе)."""
    z = ceny.copy()
    m = (z["date"] >= CUT).values
    k = np.exp(np.random.default_rng(1).normal(0, 0.35, int(m.sum())))
    for c in ("open", "high", "low", "close", "volume"):
        z.loc[m, c] = z.loc[m, c].values * k
    return z


def progon(okno, ceny, sid="S1"):
    sbor = {}
    a = a_varianty._massivy("X", ceny)
    res, _, _, _ = a_varianty._vyzvat(a_varianty.sdelat_funkciyu(okno, sbor), sid, a)
    return sbor, res[2022], a


def parametry(sbor):
    return [(k["sp"], k["rm"], k["ep"], k["sharpe_okno"]) for k in sbor[2022]["kombinacii"]]


def invariantno(okno):
    """Порча цен с 2022-07-01: что обязано остаться прежним, если отбор года 2022 не видит года 2022."""
    ceny = sint()
    s0, p0, a0 = progon(okno, ceny)
    s1, p1, _ = progon(okno, isportit(ceny))
    do = (a0["dates"] < CUT)
    return parametry(s0) == parametry(s1) and bool(np.array_equal(p0[do], p1[do])), s0, p0


def test_do_goda_porcha_ceny_goda_ne_menyaet_parametry_i_pozicii_do_porchi():
    ok, s0, p0 = invariantno("do_goda")
    assert ok
    assert np.count_nonzero(p0) > 0   # тест не пустой: позиции в 2022 есть


def test_mutant_okno_vklyuchaet_god_Y_lovitsya():
    ok, _, _ = invariantno("vkl_god")
    assert not ok   # как в напечатанном коде: порча цен 2022 меняет параметры 2022 — инвариант нарушен


def test_okno_do_goda_konchaetsya_do_pervogo_dnya_goda_Y_a_napechatannoe_vnutri_goda():
    ceny = sint()
    sd, _, _ = progon("do_goda", ceny)
    sv, _, _ = progon("vkl_god", ceny)
    assert sd[2022]["okno_konec"] < pd.Timestamp("2022-01-01")
    assert sd[2022]["okno_konec"] == pd.Timestamp("2021-12-31")
    assert sv[2022]["okno_konec"] == pd.Timestamp("2022-12-30")


def test_kopiya_bez_zameny_ravna_neizmennoi_funkcii_i_pozicii_iz_kombinacij_ravny_progonu():
    poz, par, kontrol = a_varianty.bumaga("X", sint())
    assert kontrol and all(kontrol.values())
    assert {k[3] for k in kontrol} >= {"kopiya=neizmenennaya", 2022}
    assert len(par) == 2 * (1 + 2) * 10 and {p["variant"] for p in par} == set(a_varianty.VARIANTY)
    do = [p for p in par if p["variant"] == "do_goda_Y"]
    assert all(pd.Timestamp(p["okno_konec"]) < pd.Timestamp(f"{p['god']}-01-01") for p in do)
    assert all(pd.Timestamp(p["okno_konec"]) >= pd.Timestamp(f"{p['god']}-01-01") for p in par if p["variant"] != "do_goda_Y")


def test_podmena_stroki_v_iskhodnike_odna():
    import inspect
    from moex_volatility.kontr import pozicii_a
    _, v4 = pozicii_a.zagruzit_kod()
    src = inspect.getsource(v4.approach_a_v4)
    for s in (a_varianty.STROKA_OKNA, a_varianty.STROKA_REZERV, a_varianty.STROKA_TOP10):
        assert src.count(s) == 1


def test_granitsa_otlozhennoj_vyborki_cherez_dannye():
    ceny = dannye.zagruzit_ceny()
    assert ceny["date"].max() < dannye.GRANITSA
    import inspect
    from moex_volatility.kontr import run_a_itog
    assert "dannye.zagruzit_ceny()" in inspect.getsource(run_a_itog.main)


@pytest.mark.skipif(os.environ.get("KONTR_SLOW") != "1", reason="медленный тест: KONTR_SLOW=1")
def test_polnaya_komanda_136_iz_136(tmp_path):
    from moex_volatility.kontr import run_a_itog
    assert run_a_itog.main(["--out", str(tmp_path / "o")]) == 0
    itog = pd.read_csv(tmp_path / "o" / "A2_ITOG.csv")
    assert len(itog) == 13 and (itog["v_predelah_5pct"] == "да").all()
    par = pd.read_csv(tmp_path / "o" / "A2_PARAMETRY.csv")
    do = par[par.variant == "do_goda_Y"]
    assert (pd.to_datetime(do.okno_konec) < pd.to_datetime(do.god.astype(str) + "-01-01")).all()
    assert par["pozicii_iz_kombinacij_ravny_progonu"].all()
