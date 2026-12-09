"""Круг 16, часть А (Z29, К19): настоящие ряды — известные ответы и воспроизведение. Дс на строках NVTK и MOEX 2019; Г7д варианта совпадает с рядом круга 13 (до 1e-9); при пустом наборе фактов Г16д, Г16р побитно равны Г7д, С16р = С16д;
С16д по сборке модуля совпадает с `cepochka_s.cepochka15` (состав круга 15: h1 {Лп}, h5 {Лп}, h22 {Рс + Лп}). Проверки утечки — `test_krug16_a_utechka_{2019,2022,2025}.py`, `test_krug16_a_mutaciya_v.py` (разнесены: тест не дольше минуты)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug16_a as G, krug16_a_utechka as U

T = pd.Timestamp


@pytest.fixture(scope="module")
def ktx():
    return G.kontekst16()


def test_ds_nvtk_i_moex_2019_izvestny_po_date_publikacii_resheniya(ktx):
    """NVTK: решение опубликовано 23.04.2019 (без времени) → известно с 24.04 (прежнее правило — с 26.04): строка (NVTK, 25.04.2019, цель 03.05) получает флаг гэпа. MOEX: решение 25.04.2019 в 18:29 → с 26.04 (прежнее — с 04.05): строка (MOEX, 03.05, цель 13.05)."""
    df, cols = U.srez(5, "2019-04-01", "2019-05-31")
    r = G.schitat_h(5, df, cols, ktx)
    d, b = r["d"], r["ekstra"]
    for t, dt, tp in (("NVTK", "2019-04-25", "2019-05-03"), ("MOEX", "2019-05-03", "2019-05-13")):
        i = np.flatnonzero((d["ticker"] == t) & (d["date"] == dt) & (d["tp"] == tp))
        assert len(i) == 1
        assert (d["div_s_gap_tp"].to_numpy()[i[0]], b["div_o_gap_tp"][i[0]]) == (1.0, 0.0)  # Дс: известно; прежнее правило: ещё нет
    i = np.flatnonzero((d["ticker"] == "MOEX") & (d["date"] == "2019-04-25") & (d["tp"] == "2019-05-13"))
    assert len(i) == 0 or d["div_s_gap_tp"].to_numpy()[i[0]] == 0.0  # 25.04 в день публикации после 18:00 — ещё нет


def test_g7d_variant_sovpadaet_s_ryadom_kruga_13_i_pustoj_nabor_dayot_g7d(ktx):
    df, cols = G.dannye(5, "T2019")
    P = G.panel(G.schitat_h(5, df, cols, ktx))
    old = pd.read_parquet(G.G14.K13_D / "G7d_T2019_h5.parquet")
    P19 = P[P["date"].dt.year == 2019].reset_index(drop=True)
    assert (old["ticker"].to_numpy() == P19["ticker"].to_numpy()).all() and (old["date"].to_numpy() == P19["date"].to_numpy()).all()
    assert np.abs(P19["f_G7d"].to_numpy() / old["f"].to_numpy() - 1).max() < 1e-9
    assert np.abs(P["f_G16d"] / P["f_G7d"] - 1).max() > 1e-6  # Дс на h5 не пуст
    assert G.pustoj_nabor(5, "T2019") == 0.0  # без фактов: Г16д = Г7д, Г16р = Г7д, С16р = С16д — побитно


def test_cepochka_s_podderzhivaet_sostav_kruga_15_i_sovpadaet_s_cepochka15():
    assert G.SOSTAV_S == {1: ("Lp",), 5: ("Lp",), 22: ("Rs", "Lp")}
    assert G.sverka_s(22, "T2019") == 0.0
