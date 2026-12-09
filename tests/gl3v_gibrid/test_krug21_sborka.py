"""Круг 21 (Z48, К24): вторая часть — сборка Г21 и кандидаты Г21р, С21р (`krug21.cepochki_sostava`, `zadacha2`) на настоящих рядах периода т2019 (лента 2017–2019):
пустой состав — K = Г19д, Kr = Г19р и Sr = С19р побитно равны записанным рядам круга 19 `ab/vtoroj`; состав из одного слоя — K равен ряду слоя первой части; сборка Ог-ш + Лп-ш — Лп-ш на ошибках цепочки с Ог-ш; Ог-ш + Ог-у — Ог с обоими условиями (срабатывает там, где сработали оба);
Kr = K + слагаемое Др ≥ 0. Каждый горизонт — отдельный тест (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug16_a as G, krug21 as K, krug7_g7 as G7, krug17_a as A, pravila_kr as PK, pravila_og as OG, pravila_shir as SH, puti

K19_D = puti.REPO / "data/regen/gl3v_gibrid/krug_19/ab/vtoroj"
PER = "T2019"


def cepochki(h: int, sostavy) -> dict:
    """`zadacha2` на ленте т2019: h5 первым (c слоя ДК по месяцам), затем горизонт h."""
    r5 = K.zadacha2((5, PER, sostavy, None))
    return r5 if h == 5 else K.zadacha2((h, PER, sostavy, r5["ctab"]))


def v_god_2019(r: dict, imya: str) -> pd.DataFrame:
    return r["idx"].assign(f=r["F"][imya])[lambda x: x["date"].dt.year == 2019].reset_index(drop=True)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_pustoj_sostav_raven_g19d_g19r_s19r_zapisannym_ryadam_kruga_19(h):
    r = cepochki(h, [()])
    for imya, zap in (("K_osnova", "G19d"), ("Kr_osnova", "G19r"), ("Sr_osnova", "S19r")):
        old, new = pd.read_parquet(K19_D / f"{zap}_{PER}_h{h}.parquet"), v_god_2019(r, imya)
        assert len(old) == len(new) > 0 and (old["ticker"].to_numpy() == new["ticker"].to_numpy()).all() and (old["date"].to_numpy() == new["date"].to_numpy()).all()
        np.testing.assert_array_equal(new["f"].to_numpy(), old["f"].to_numpy(), err_msg=f"{imya} против {zap}")


@pytest.mark.parametrize("h", [5, 22])
def test_odin_sloj_K_raven_ryadu_sloya_pervoj_chasti_i_kr_vyshe_k_na_slagaemoe_dr(h):
    sostavy = [("ogsh",), ("ogu",), ("lpsh",)]
    r = cepochki(h, sostavy)
    F1 = K.zadacha((h, PER))["P"]
    for (l,) in sostavy:
        np.testing.assert_array_equal(r["F"][f"K_{l}"], F1[f"f_G21_{l}"].to_numpy(), err_msg=l)
        assert (r["F"][f"Kr_{l}"] >= r["F"][f"K_{l}"]).all() and (r["F"][f"Kr_{l}"] > r["F"][f"K_{l}"]).any()  # слагаемое Др неотрицательно и где-то положительно


def test_sborka_og_sh_i_lp_sh_i_og_sh_og_u_na_h22():
    h = 22
    r = cepochki(h, [("ogsh", "lpsh"), ("ogsh", "ogu")])
    df, cols = G.dannye(h, PER)
    ktx = K.kontekst21()
    b = A.baza17(df, cols, ktx, "b", {})
    tid, date, tp, rv = b["c"]["a"]
    og = OG.sloj_og(date, tp, rv, tid, b["E"], b["E0"], PK.ln_s(b["d"], cols, h))
    sh, u, both = (SH.primenit_og(og, date, tp, tid, b["E"], b["E0"], us) for us in (("sh",), ("u",), ("sh", "u")))
    assert (both["dln"] > 0).sum() > 0 and (both["srab"] == (sh["srab"] & u["srab"])).all()  # оба условия — пересечение условий
    f_both = G7.cepochka7(both["E"], both["E0"], b["c"], 1, 1)[0]
    np.testing.assert_array_equal(r["F"]["K_ogsh_ogu"], f_both)
    f_sh = G7.cepochka7(sh["E"], sh["E0"], b["c"], 1, 1)[0]
    np.testing.assert_array_equal(r["F"]["K_ogsh_lpsh"], f_sh * SH.sloj_lp(date, tp, rv, tid, f_sh)["m"])  # Лп-ш — последним, на ошибках цепочки с Ог-ш
