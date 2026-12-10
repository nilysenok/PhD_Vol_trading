"""Пакет Z50: таблица слоя Ог-ш по годам (`paket_k21.po_godam_og`) на настоящей ленте full против `krug_21/SHIROTA.csv` (слой «Ог-ш»): число дат ленты, дат с широтой ≥ 0,5, строк, строк срабатывания слоя и исходного Ог по годам
2017–2025 и в целом, перечни дат 2019 и 2022 годов (h22: 2019 — 16.05.2019, 9 строк; 2022 — 17 дат широты, 242 строки срабатывания). Пересчёт идёт из панелей и фактов, не из файлов таблицы. Здесь — h22; h5 и h1 — `test_paket_k21_real_shirota_h5.py`
(каждый файл — не дольше 60 с)."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.gibrid import paket_k21 as K
from tests.gl3v_gibrid.test_paket_k21_real import est
from tests.gl3v_gibrid.test_paket_s import REG

pytestmark = pytest.mark.skipif(not est, reason="нет рядов круга 21 или круга 19 в копии")
OZHIDAEMOE = {5: ((0, 0), "", 12, 152), 22: ((1, 9), "2019-05-16", 17, 242)}  # h → ((дат широты, строк срабатывания) в 2019, даты срабатывания 2019, дат широты в 2022, строк срабатывания в 2022)


def proverit(h: int) -> None:
    """Таблица `po_godam_og` ленты full горизонта h (слой «без слоя» подменён рядом цепочки: приращение 0) против `SHIROTA.csv` круга 21 и против известных чисел 2019 и 2022 годов."""
    df, cols = K.dannye(h, "full")
    f, r, c, ek = K.cepochka(df, cols, h, "G21")
    t = K.po_godam_og(df, f, {"Ог-ш": f}, ek, h, "full").set_index("god")
    s = pd.read_csv(REG / "krug_21/SHIROTA.csv", keep_default_na=False)
    s = s[(s["sloj"] == "Ог-ш") & (s["h"] == h)].set_index("god")
    assert set(t.index) == set(s.index) == {0, *range(2017, 2026)}
    for y in t.index:
        for k in ("n_dat", "n_dat_shirota", "n_strok", "n_srab", "n_srab_ishodnyj"):
            assert int(t.loc[y, k]) == int(s.loc[y, k]), (h, y, k)
        for k in ("daty_shirota", "daty_srab"):
            assert t.loc[y, k] == s.loc[y, k], (h, y, k)
    (d19, n19), daty19, d22, n22 = OZHIDAEMOE[h]
    assert (t.loc[2019, "n_dat_shirota"], t.loc[2019, "n_srab"], t.loc[2019, "daty_srab"]) == (d19, n19, daty19) and (t.loc[2022, "n_dat_shirota"], t.loc[2022, "n_srab"]) == (d22, n22)


def test_chisla_dat_i_strok_h22_ravny_shirota_csv_kruga_21():
    proverit(22)
