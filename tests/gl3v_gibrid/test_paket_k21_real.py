"""Пакет Z50: цепочки круга 21 на настоящих рядах (если ряды есть в копии), быстрые проверки из файлов рядов — без пересчёта цепочек. Сходимость М17 трёх цепочек (числа задания Z50, `krug_21/REZ.csv`) и второго периода
(`krug_21/PERIOD_2026.csv`, пул 2026 года) с независимым счётом из рядов; данные не позже 03.02.2026 (строки 2026 года — только 05.01–03.02.2026); Г21 отличается от Г19д только после первой даты срабатывания слоя Ог-ш,
Г21р и С21р — после Г21р и Г19р так же; на h1 слой пуст (Г21 = Г19д, Г21р = Г19р, С21р = С19р побитно). Пересчёт цепочек и слоёв — `test_paket_k21_real_g21.py`, `_r.py`, `_shirota.py`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_gibrid.test_paket_s import DATA, REG, m17_nezav

K21, K19 = DATA / "krug_21", DATA / "krug_19/ab/vtoroj"
CHISLA = {"G21": {("full", 1): 0.291950, ("full", 5): 0.561565, ("full", 22): 0.661191, ("T2019", 1): 0.225328, ("T2019", 5): 0.332797, ("T2019", 22): 0.395239},
          "G21r": {("full", 1): 0.291805, ("full", 5): 0.560229, ("full", 22): 0.655700, ("T2019", 1): 0.225328, ("T2019", 5): 0.330005, ("T2019", 22): 0.390111},
          "S21r": {("full", 1): 0.287874, ("full", 5): 0.540301, ("full", 22): 0.625513, ("T2019", 1): 0.223816, ("T2019", 5): 0.324369, ("T2019", 22): 0.387703}}
OSNOVA = {"G21": "G19d", "G21r": "G19r", "S21r": "S19r"}  # цепочка без Ог-ш (ряды круга 19)
est = all((K21 / f"{c}_{p}_h{h}.parquet").exists() for c in CHISLA for p in ("full", "T2019", "Y2026", "pul2026_2017_2025") for h in (1, 5, 22)) and all((K19 / f"{c}_full_h1.parquet").exists() for c in OSNOVA.values())
pytestmark = pytest.mark.skipif(not est, reason="нет рядов круга 21 или круга 19 в копии")


def ryad(c: str, per: str, h: int, kat=K21) -> pd.DataFrame:
    return pd.read_parquet(kat / f"{c}_{per}_h{h}.parquet")


@pytest.mark.parametrize("c", list(CHISLA))
def test_m17_ryadov_kruga_21_ravny_chislam_zadaniya_i_rez_csv_nezavisimyj_schet(c):
    rez = pd.read_csv(REG / "krug_21/REZ.csv")
    rez = rez[rez["pravilo"] == c].set_index(["period", "h"])["m17"]
    for (per, h), v in CHISLA[c].items():
        R = ryad(c, per, h)
        m = m17_nezav(R, 2019, 2019) if per == "T2019" else m17_nezav(R)
        assert m == pytest.approx(v, abs=5e-7) and m == pytest.approx(rez[(per, h)], abs=1e-9)


@pytest.mark.parametrize("c", list(CHISLA))
def test_vtoroj_period_ryadov_kruga_21_sovpadaet_s_period_2026_csv(c):
    ref = pd.read_csv(REG / "krug_21/PERIOD_2026.csv")
    ref = ref[(ref["ryad"] == c) & (ref["pul"] == "urezannyj")].set_index(["h", "srez"])
    for h in (1, 5, 22):
        a, y = ryad(c, "pul2026_2017_2025", h), ryad(c, "Y2026", h)
        assert m17_nezav(a) == pytest.approx(ref.loc[(h, "2017_2025"), "m17"], abs=1e-9) and len(a) == ref.loc[(h, "2017_2025"), "n_strok"]
        assert m17_nezav(pd.concat([a, y])) == pytest.approx(ref.loc[(h, "2017_2026"), "m17"], abs=1e-9)
        assert m17_nezav(y) == pytest.approx(ref.loc[(h, "2026_yan_fev"), "m17"], abs=1e-9) and len(y) == ref.loc[(h, "2026_yan_fev"), "n_strok"]
        assert y["date"].min() >= pd.Timestamp("2026-01-05") and y["tp"].max() <= pd.Timestamp("2026-02-03")  # только 05.01–03.02.2026


@pytest.mark.parametrize("c", list(CHISLA))
def test_na_h1_og_sh_pust_i_cepochka_ravna_osnove_pobitno(c):
    for per in ("full", "T2019", "Y2026"):
        a, b = ryad(c, per, 1), ryad(OSNOVA[c], per, 1, K19)
        assert len(a) == len(b)
        # Г21 = Г19д, Г21р = Г19р, С21р = С19р на h1 (слой Ог пуст): на full и т2019 — побитно; на ленте 2026 года c слагаемого Др берётся из слоя ДК h5 цепочки Г21 (не Г19д): на этой ленте c отличается
        # с августа 2022 года (до 1,5e-4), и ряд С21р h1 через Лп отличается от С19р до 1,6e-10 (в `pul2026_2017_2025` Г21р h1 — одна строка, 2,2e-5; проверено: `ctab_h5('Y2026')` Г21 против Г19д)
        np.testing.assert_allclose(a["f"].to_numpy(), b["f"].to_numpy(), rtol=0 if per != "Y2026" else 1e-9, atol=0)


@pytest.mark.parametrize("c", list(CHISLA))
def test_cepochka_menyaetsya_tolko_posle_pervoj_daty_sloya_i_na_h5_h22_menyaetsya(c):
    for h in (5, 22):
        a, b = ryad(c, "full", h).sort_values(["ticker", "date"]), ryad(OSNOVA[c], "full", h, K19).sort_values(["ticker", "date"])
        r = np.abs(a["f"].to_numpy() / b["f"].to_numpy() - 1)
        assert r.max() > 0.01  # слой действует
        d0 = a["date"].to_numpy()[r > 0].min()
        assert (r[a["date"].to_numpy() < d0] == 0).all() and pd.Timestamp(d0) >= pd.Timestamp("2018-01-01")  # до первой даты срабатывания (квантили слоя — с 252 известных дат) цепочки равны побитно


@pytest.mark.parametrize("c", list(CHISLA))
def test_dannye_ne_pozzhe_03_02_2026(c):
    for h in (1, 5, 22):
        for per in ("full", "T2019", "Y2026", "pul2026_2017_2025"):
            R = ryad(c, per, h)
            assert R["date"].max() <= pd.Timestamp("2026-02-03") and R["tp"].max() <= pd.Timestamp("2026-02-03") and R["date"].max() <= pd.Timestamp("2026-02-27")
        assert ryad(c, "Y2026", h)["date"].min() >= pd.Timestamp("2026-01-05")
