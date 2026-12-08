"""Тесты таблиц разбора потерь Г7п (Z18) на настоящих рядах: размеры, тождества, независимый пересчёт, `--check`."""
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import razbor, razbor_dannye as rd, razbor_tabl as rt, razbor_yadro as ya


@pytest.fixture(scope="module")
def tabl():
    return rt.postroit()


def test_razmery_tablic(tabl):
    assert len(tabl["TOP30_DAT"]) == 270 and (tabl["TOP30_DAT"].groupby(["srez", "h"]).size() == 30).all()
    o = tabl["SKACHKI_ODINOCHNYE"]
    assert len(o) == 240 and set(o["srez"]) == {"T2019", "bez2022"} and (o.groupby(["srez", "h"]).size() == 40).all()
    assert len(tabl["CHASTI"]) == 9 and len(tabl["OBSHCHEE_SVOE"]) == 9 and len(tabl["SKACHKI"]) == 9
    assert len(tabl["KORZINY"]) == 9 * 8 and len(tabl["ZARANEE"]) == 9 * len(rd.FLAGI) and len(tabl["BUMAGI"]) == 9 * 17
    assert len(tabl["GODY"]) == 3 * 9 + 3 * 8 + 3 and set(tabl["GAP_H22"]["h"]) == {22} and len(tabl["GAP_H22"]) == 15
    assert set(tabl["KONCENTRACIYA"]["srez"]) == set(rd.SREZY) and set(tabl["KONCENTRACIYA"]["h"]) == {1, 5, 22}


def test_dolya_10_dat_nezavisimyj_pereschet_t2019_h5(tabl):
    """Доля М17 от 10 дат — прямым счётом по файлу ряда: Σ loss/(17·n бумаги) по дате, 10 наибольших, делить на М17."""
    s = rd.ryad_g7p("T2019", 5)
    s = s.assign(v=s["loss"] / (17 * s.groupby("ticker")["loss"].transform("size")))
    m = s.groupby("ticker")["loss"].mean().mean()
    ожид = 100 * s.groupby("date")["v"].sum().nlargest(10).sum() / m
    got = tabl["KONCENTRACIYA"].query("srez == 'T2019' and h == 5 and kategoriya == '10 дат'")["dolya_pct"].iloc[0]
    assert got == pytest.approx(ожид, abs=1e-9)  # у т2019 по 252 строки на бумагу: доля по строкам совпала бы; мутант ловится на неравных n в test_razbor_yadro


def test_koncentraciya_monotonna(tabl):
    for _, g in tabl["KONCENTRACIYA"].groupby(["srez", "h"]):
        k = g.set_index("kategoriya")
        ds = [k.loc[f"{n} дат", "dolya_pct"] for n in (1, 5, 10, 22)]
        assert ds == sorted(ds) and k["m17_bez"].iloc[:4].is_monotonic_decreasing and (k["m17_bez"] <= k["m17"]).all()


def test_skachki_tozhdestva_i_odinochnye_ne_na_datah_sobytij(tabl):
    s = tabl["SKACHKI"]
    assert (s["n_v_sob"] + s["n_odin"] == s["n_skachki"]).all()
    assert ((s["dolya_v_sob_pct"] + s["dolya_odin_pct"]) <= s["dolya_skachki_pct"] + 1e-9).all()
    d = rd.srez("T2019", 5)
    dat_sob = set(ya.maski_skachkov(d)["dat_sob"])
    o = tabl["SKACHKI_ODINOCHNYE"].query("srez == 'T2019' and h == 5")
    assert (o["r"] > ya.POROG_SKACHKA).all() and o["r"].is_monotonic_decreasing
    assert not set(pd.to_datetime(o["data_prognoza"])) & dat_sob


def test_chasti_summa_i_zaranee_tozhdestva(tabl):
    c = tabl["CHASTI"]
    assert ((c["p1"] + c["p2"] + c["p3"] + c["p4"] - c["D"].clip(lower=0)).abs() < 1e-12).all()
    assert (c["R1"].notna() & c["s1"].notna()).all() and ((c["s3"] >= -1e-12).all())  # оптимальный уровень не ухудшает М17
    z = tabl["ZARANEE"].query("flag == 'gap_tp'")
    assert (z["n"] > 0).all()
    g = tabl["GAP_H22"]
    for _, x in g.groupby("srez"):
        k = x.set_index("kategoriya")
        assert k.loc["известен на d строго", "n"] <= k.loc["известен на d мягко (рек. СД)", "n"] <= k.loc["tp — день гэпа", "n"]
        assert k.loc["известен на d мягко (рек. СД)", "n"] + k.loc["не известен на d никак", "n"] == k.loc["tp — день гэпа", "n"]


def test_check_kod_vozvrata_nol():
    assert razbor.main(["razbor", "--check"]) == 0
