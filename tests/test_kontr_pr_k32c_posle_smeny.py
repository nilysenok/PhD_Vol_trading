"""K32c: вариант, открытый после смены ряда ставки (нет в VOROTA_STAVKA.csv; основные столбцы его VOROTA_<id>.csv и SVOD_OTKRYTIJ.csv — уже основной ряд).
Синтетика с известным ответом, мутант (числа основного ряда приняты за прежние), настоящий каталог (22 и 23 круга)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import paket_stavka as ps, svod_semejstv as sv
from test_kontr_pr_k31_svod import sintetika

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"


def posle_smeny(kat, znak_c1=1, svod_osn=True):
    """К a1/a2/b1 добавляется c1 (круг 1, семейство цены): основной ряд (0.45, 0.5), прежний (-0.1, 0.5) — знак S1 на прежнем ряде не совпал бы."""
    sintetika(kat)
    (kat / "varianty" / "c1.json").write_text(json.dumps({"id": "c1", "semejstvo": "x_a", "S1": {"tf_signala": "1d", "vhod": {"okno": 50}},
                                                          "S2": {"tf_signala": "1d", "vhod": {"okno": 50}}}), encoding="utf-8")
    k = pd.read_csv(kat / "KRUG_1.csv")
    k = pd.concat([k, k[k.variant == "a1"].assign(variant="c1")], ignore_index=True)
    k.to_csv(kat / "KRUG_1.csv", index=False)
    so = pd.read_csv(kat / "SVOD_OTKRYTIJ.csv")
    s1, s2 = (0.45, 0.5) if svod_osn else (-0.1, 0.5)
    so.loc[len(so)] = ["c1", 1, znak_c1, s1, s2, 0.9, 0.8]
    so.to_csv(kat / "SVOD_OTKRYTIJ.csv", index=False)
    pd.DataFrame([("osnovnoj", "zakrytie_t", 0.45, 0.5, -0.1, 0.5)], columns=[
        "srez", "ispolnenie", "S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "S1_sharpe_izbytochnyj_prezhnyaya_stavka",
        "S2_sharpe_izbytochnyj_prezhnyaya_stavka"]).to_csv(kat / "VOROTA_c1.csv", index=False)


def test_priznak_po_soderzhimomu(tmp_path):
    posle_smeny(tmp_path)
    r = ps.Ryady(tmp_path)
    assert ps.posle_smeny(r, "c1") and not ps.posle_smeny(r, "a1")


def test_otkryt_posle_smeny_osnovnoj_ryad_iz_osnovnyh_stolbcov(tmp_path):
    posle_smeny(tmp_path)
    s = sv.postroit(tmp_path, tmp_path).set_index("semejstvo")
    assert s.loc["vse", "otkryto"] == 3
    so = sv.otkrytye(tmp_path, sv.tablica_variantov(tmp_path, 19), 19).set_index("variant")
    c1, a1 = so.loc["c1"], so.loc["a1"]
    assert (c1.S1_sharpe_vorota, c1.S2_sharpe_vorota, c1.S1_sharpe_vorota_prezh) == (0.45, 0.5, -0.1)      # основной — основные столбцы, прежний — суффикс
    assert (c1.znak_oba_sovpali, c1.znak_oba_prezh) == (1, 0)                                               # знак изменился при смене ряда
    assert (a1.S1_sharpe_vorota, a1.S1_sharpe_vorota_prezh) == (0.25, 0.2)                                  # открытый до смены — как раньше (VOROTA_STAVKA.csv)


def test_mutant_osnovnoj_ryad_prinyat_za_prezhnij(tmp_path, monkeypatch):
    posle_smeny(tmp_path)
    monkeypatch.setattr(ps, "posle_smeny", lambda r, v: False)           # мутант: все числа SVOD_OTKRYTIJ.csv — «прежний ряд»
    with pytest.raises(ValueError, match="c1: ворота SVOD_OTKRYTIJ.csv .* ≠ прежний ряд"):
        sv.postroit(tmp_path, tmp_path)


def test_posle_smeny_s_prezhnimi_chislami_v_svode_oshibka(tmp_path):
    posle_smeny(tmp_path, svod_osn=False)                                # в SVOD_OTKRYTIJ.csv у c1 прежние числа — не основной ряд
    with pytest.raises(ValueError, match="c1: ворота SVOD_OTKRYTIJ.csv .* ≠ основной ряд VOROTA_c1.csv"):
        sv.postroit(tmp_path, tmp_path)


def test_posle_smeny_znak_v_svode_ne_po_osnovnomu_oshibka(tmp_path):
    posle_smeny(tmp_path, znak_c1=0)                                     # знак c1 на основном ряде — 1
    with pytest.raises(ValueError, match="c1: знак по SVOD_OTKRYTIJ.csv .* основному ряду"):
        sv.postroit(tmp_path, tmp_path)


def test_svod_23_kruga_nastoyashchij(tmp_path):
    s = sv.postroit(PRAVILA, tmp_path, 23).set_index("semejstvo")
    assert (s.loc["vse", "popytok"], s.loc["vse", "otkryto"]) == (824, 48)
    assert s.loc["razryv_otkr", "otkryto"] == 4                                           # X11, Y07, Y10, AA01 — «разрыв на открытии»
    assert s.loc["ibs", "variantov"] > 0 and s.loc["shirota", "variantov"] > 0
    assert s.loc["vse", "znak_sovpal"] == s.loc["vse", "znak_sovpal_prezh"]               # знак по основному ряду = по прежнему (названо в отчёте)
