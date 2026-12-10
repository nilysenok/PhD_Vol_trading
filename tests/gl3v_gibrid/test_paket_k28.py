"""Договоры пакета Г28 для опор A2 и перенесённых абляций."""
import pandas as pd

from models_v2.gl3v.gibrid import paket, paket_k28 as K28
from models_v2.gl3v.gibrid import pravila_p


def test_a2_na_h22_ispolzuet_proshlye_dostupnye_opory():
    old = pravila_p.BAZA
    cols = ("f_harj", "f_xgb", "f_lgbm", "f_lgbm_bs", "f_h5_lgbm")

    with K28.basis(K28.anchors(cols)):
        assert pravila_p.BAZA == ("f_harj", "f_lgbm_bs", "f_xgb")
    assert pravila_p.BAZA == old
    assert K28.anchors(("f_harj", "f_xgb")) == ("f_harj", "f_xgb")
    assert K28.NAME in paket.PVK.CEPOCHKI


def test_ablyatsii_g21_sopostavleny_s_pulom_perioda():
    baseline = pd.read_csv(K28.REG / "paket/G21/VKLAD_KOMPONENT.csv")
    mask = (baseline["h"] == 5) & (baseline["imya"] == "f_harj")
    expected = baseline.loc[mask].set_index("period")["m17_bez"]

    ablations = K28.gotovye_komponenty(
        [("komp", K28.NAME, "Y2026", 5, "f_harj")]
    )
    assert ablations[0]["m17"] == {
        "full2026": expected["full2026"], "2026_yan_fev": expected["2026_yan_fev"]
    }
