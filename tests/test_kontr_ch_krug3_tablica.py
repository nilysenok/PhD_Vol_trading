"""K9: таблицы круга 3 — лучший невырожденный, сводка, сводная по кругам 1–3, перцентили против W13, сводка параметров больших наборов; файлы `KRUG_3*` в docs согласованы."""
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug3_tablicy as kt3, krug_mera as km, krug_varianty as kv

D = Path("docs/plany/kontr/chestnyj")
POK = [(s, k) for s in ("S1", "S2") for k in km.KL]
E3 = ("zakrytie_d", "otkrytie_d1", "zakrytie_d1")


def stroka(var, e, mera, vyr, pop, s1=0.0, s2=0.0, e1=5.0, e2=5.0):
    return {"variant": var, "imya": var, "ispolnenie": e, "mera_pct": mera, "planka": km.planka(mera), "vyrozhdennyj": vyr, "popytka": pop,
            "S1_sharpe_izbytochnyj": s1, "S2_sharpe_izbytochnyj": s2, "S1_ekspoziciya_pct": e1, "S2_ekspoziciya_pct": e2}


def test_luchshij_nevyrozhdennyj_pri_zakrytii_d_nichya_po_nomeru_popytki_i_otsutstvie():
    df = pd.DataFrame([stroka("X01", "zakrytie_d", 90.0, "да", 94), stroka("X02", "zakrytie_d", 120.0, "нет", 97), stroka("X03", "zakrytie_d", 110.0, "нет", 100),
                       stroka("X04", "otkrytie_d1", 10.0, "нет", 104)])
    assert kt3.luchshij(df) == "X03"                                           # X01 вырожден, X04 — другое исполнение
    df.loc[df.variant == "X03", "mera_pct"] = 120.0
    assert kt3.luchshij(df) == "X02"                                           # ничья по мере — меньший номер попытки
    assert kt3.luchshij(df[df.vyrozhdennyj == "да"]) is None                   # невырожденных нет


def test_svodka_mediany_po_12_i_po_nevyrozhdennym_i_isklyuchenie_vyrozhdennyh_iz_luchshego():
    df = pd.DataFrame([stroka("X01", "zakrytie_d", 80.0, "да", 94, 0.5, 0.5), stroka("X02", "zakrytie_d", 100.0, "нет", 97, 0.1, -0.1), stroka("X03", "zakrytie_d", 140.0, "нет", 100, -0.3, 0.3)])
    s = kt3.svodka(df).iloc[0]
    assert (s.luchshij_nevyrozhdennyj, s.mera_pct, s.luchshij_s_vyrozhdennymi, s.vyrozhdennyh) == ("X02", 100.0, "X01", 1)
    assert s.mediana_mery_12_pct == 100.0 and s.mediana_mery_nevyrozhd_pct == 120.0 and s.mediana_sharpe_S1_12 == 0.1 and s.mediana_sharpe_S1_nevyrozhd == pytest.approx(-0.1)


def test_luchshie_po_krugam_schitaet_vyrozhdennost_dlya_kruga_1_i_ne_beret_W13():
    df1 = pd.DataFrame([stroka("V13", "zakrytie_d", 100.0, "x", 1, e1=0.38, e2=0.0), stroka("V07", "zakrytie_d", 109.4, "x", 2, e1=5.0, e2=3.0)]).drop(columns="vyrozhdennyj")
    df2 = pd.DataFrame([stroka("W13", "zakrytie_d", 50.0, "нет", 91), stroka("W01", "zakrytie_d", 100.4, "нет", 55)])
    r = kt3.luchshie_po_krugam({1: df1, 2: df2, 3: df2.assign(variant=["X01", "X02"], mera_pct=[99.0, 98.0])})
    assert list(r.krug) == [1, 2, 3] and list(r.variant) == ["V07", "W01", "X02"] and list(r.mera_pct) == [109.4, 100.4, 98.0]


def test_protiv_sluchajnogo_perchentili_dlya_kruga_1_2_3():
    p = pd.DataFrame({"ispolnenie": ["zakrytie_d"] * 4, "S1_sharpe_izbytochnyj": [0.0, 1.0, 2.0, 3.0], "S2_sharpe_izbytochnyj": [3.0, 2.0, 1.0, 0.0], "mera_pct": [100.0, 110, 120, 130]})
    r = pd.DataFrame([stroka("A", "zakrytie_d", 105.0, "нет", 1, 2.5, 0.5)])
    out = kt3.protiv_sluchajnogo({1: r, 2: r.assign(variant="B"), 3: r.assign(variant="C")}, p)
    assert list(out.krug) == [1, 2, 3] and list(out.variant) == ["A", "B", "C"]
    assert (out.perc_S1_sharpe == 75.0).all() and (out.perc_S2_sharpe == 25.0).all() and (out.perc_mera == 25.0).all() and (out.povtorov == 4).all()


def test_parametry_bolshogo_nabora_chislo_kombinacij_i_svodka_po_signalu_a_ne_spisok():
    v = kv.KARTA_3[7]                                                              # X08
    seti = lambda sid: ([{"a": 0}, {"a": 1}, {"a": 2}], [0, 1], [0, 1])             # 4 комбинации на сигнал
    x = {"ks": np.array([0, 1, 5, 6, 7]), "ocenki": np.array([0.3, 0.9, 0.1, 0.2, 0.5]), "rezerv": None, "top10": None}
    res = {(v.nomer, e): {"vybory": {("S1", "X", 2022): x, ("S1", "X", 2023): {"ks": np.array([], int), "ocenki": np.array([]), "rezerv": None, "top10": None}}} for e in range(3)}
    with mock.patch.object(dvizhok, "seti", seti):
        t = kt3.tablica_parametrov(v, res)
    assert len(t) == 6 and set(t.variant) == {"X08"}
    a = t[(t.ispolnenie == "zakrytie_d") & (t.god == 2022)].iloc[0]
    assert a.n_kombinacij == 5 and a.n_signalov == 2 and a.signal_modalnyj == '{"a": 1}' and a.dolya_modalnogo_signala == pytest.approx(0.6)
    assert a.max_sharpe_okna == 0.9 and a.summa_vesov == pytest.approx(2.0) and a.dolya_setki_pct == pytest.approx(5 / 12 * 100)
    b = t[(t.ispolnenie == "zakrytie_d") & (t.god == 2023)].iloc[0]
    assert b.n_kombinacij == 0 and b.n_signalov == 0 and b.signal_modalnyj == ""


# ---- файлы круга 3 (читает docs; пропускаются, пока круг не посчитан)
pytestmark_t = pytest.mark.skipif(not (D / "KRUG_3.csv").exists(), reason="таблицы круга 3 не посчитаны")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(D / "KRUG_3.csv")


@pytestmark_t
def test_36_strok_12_variantov_na_3_ispolneniya_popytki_94_129(df):
    assert len(df) == 36 and list(df.variant.unique()) == [v.nomer for v in kv.KARTA_3]
    assert list(df.popytka) == list(range(94, 130)) and list(df.ispolnenie) == list(E3) * 12
    assert (df.chestnost == "да").all() and not df.mera_pct.isna().any() and set(df.vyrozhdennyj) <= {"да", "нет"}


@pytestmark_t
def test_otkloneniya_mera_planka_i_vyrozhdennost_sovpadayut_s_opredeleniem(df):
    for r in df.itertuples():
        zn = {(s, k): getattr(r, f"{s}_{k}") for s, k in POK}
        o = km.otkloneniya(zn)
        for s, k in POK:
            assert getattr(r, f"otkl_{s}_{k}_pct") == pytest.approx(o[(s, k)], abs=1e-9)
        assert r.mera_pct == pytest.approx(km.mera(o), abs=1e-9) and r.planka == km.planka(r.mera_pct)
        assert r.vyrozhdennyj == ("да" if km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct) else "нет")


@pytestmark_t
def test_luchshij_svodka_tikery_parametry_dsr_protiv_sluchajnogo_po_krugam(df):
    best = kt3.luchshij(df)
    sv = pd.read_csv(D / "KRUG_3_svodka.csv")
    if best is None:
        assert sv[sv.ispolnenie == "zakrytie_d"].luchshij_nevyrozhdennyj.iloc[0] == "нет"
        return
    assert df[(df.variant == best) & (df.ispolnenie == "zakrytie_d")].vyrozhdennyj.iloc[0] == "нет"
    assert sv[sv.ispolnenie == "zakrytie_d"].luchshij_nevyrozhdennyj.iloc[0] == best
    t = pd.read_csv(D / "KRUG_3_luchshij_tikery.csv")
    assert set(t.variant) == {best} and len(t) == 17 * 2 * 3 and t.bumaga.nunique() == 17
    assert set(pd.read_csv(D / "KRUG_3_parametry.csv").variant) == {best}
    ds = pd.read_csv(D / "KRUG_3_luchshij_dsr.csv")
    assert set(ds.N_popytok) == {129} and {"W01", "V07", "V01", best} <= set(ds.variant) and len(ds) == 2 * len(set(ds.variant))
    pr = pd.read_csv(D / "KRUG_3_protiv_sluchajnogo.csv")
    assert len(pr) == (18 + 13 + 12) * 3 == 129 and set(pr.krug) == {1, 2, 3} and pr[["perc_S1_sharpe", "perc_S2_sharpe", "perc_mera"]].stack().between(0, 100).all()
    po = pd.read_csv(D / "KRUG_3_luchshie_po_krugam.csv")
    assert len(po) == 9 and list(po.krug) == [1] * 3 + [2] * 3 + [3] * 3 and po[(po.krug == 2) & (po.ispolnenie == "zakrytie_d")].variant.iloc[0] == "W01"
    assert po[(po.krug == 1) & (po.ispolnenie == "zakrytie_d")].variant.iloc[0] == "V07"


@pytestmark_t
def test_rezerv_tolko_X12(df):
    rz = pd.read_csv(D / "KRUG_3_rezerv.csv")
    assert set(rz.variant) == {"X12"}
    g = rz.pivot_table(index=["variant", "ispolnenie", "strategiya"], columns="gruppa", values="n_kletok")
    assert ((g["rezerv"] + g["bez_rezerva"] == g["vse"]) & (g["vse"] == 68)).all()
