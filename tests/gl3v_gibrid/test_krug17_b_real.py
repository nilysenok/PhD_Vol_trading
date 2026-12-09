"""Круг 17, часть Б (Z33, К20): настоящие ряды. Путь пересборки на Г17п (режим «p») проверяется на реальном срезе, хотя слой Мс не принят: Г17п = слой Мс в Э и Э⁰ перед ДК и В4 совпадает с Г17м режима «ab» (до 1e-12);
слой Мс действует в окне пересмотра MSCI 28.05.2019, контроль на 5 сессий даёт другой ряд, без пересмотров слой нейтрален. Утечка — в `test_krug17_b_utechka_*.py` (каждый тест — отдельный файл, хук снимает тест > 60 с)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import krug16_a_utechka as U, krug17_a as A, pravila_ms as PM


def test_peresborka_p_ravna_sloyu_m_na_nastoyashchem_sreze_h5():
    ktx, sob = A.kontekst17(), PM.zagruzit()
    df, cols = U.srez(5, "2019-03-01", "2019-08-30")
    ab = A.schitat_h(5, df, cols, ktx, None, sob, "ab")
    p = A.schitat_h(5, df, cols, ktx, None, sob, "p")
    assert np.abs(ab["F"]["G17m"] - p["F"]["G17p"]).max() <= 1e-12 * np.abs(ab["F"]["G17m"]).max()
    assert np.abs(ab["F"]["G17m"] / ab["F"]["G17d"] - 1).max() > 1e-4  # слой действует в окне 28.05.2019
    assert np.abs(ab["F"]["G17m_k"] / ab["F"]["G17d"] - 1).max() > 1e-4 and np.abs(ab["F"]["G17m_k"] - ab["F"]["G17m"]).max() > 0  # контроль — другой день, другой ряд
    assert set(p["F"]) == {"G17p", "G17p_r", "G17p_r_k", "S17p_d", "S17p_r"}
    assert (p["F"]["G17p_r"] >= p["F"]["G17p"]).all() and (p["F"]["S17p_r"] >= p["F"]["S17p_d"] - 1e-15).all()  # Др не отрицательно; цепочка С — монотонна по слагаемому Др


def test_sloj_nejtralen_bez_sobytij_i_ne_menyaet_osnovu():
    ktx, sob = A.kontekst17(), PM.zagruzit()
    df, cols = U.srez(5, "2019-03-01", "2019-08-30")
    a = A.schitat_h(5, df, cols, ktx, None, sob.iloc[0:0], "ab")["F"]
    assert (a["G17m"] == a["G17d"]).all() and (a["G17m_k"] == a["G17d"]).all()  # без пересмотров слой нейтрален
    b = A.schitat_h(5, df, cols, ktx, None, sob, "ab")["F"]
    assert (b["G17m"] != b["G17d"]).any() and (b["G17d"] == a["G17d"]).all()  # основа Г17д от слоя не зависит
