"""HARJ-GLAVA3 (блок 8, круг 2): таблица 3.2 с двумя периодами и долями замен для всех лет, таблицы 3.6 и 3.8 с периодом до 03.02.2026, виды таблиц не шире 60 знаков. Известный ответ на синтетике
(17 бумаг, по одной строке в году, потеря q(r) = r − ln r − 1): 2017 — r = 2, 2018–2025 — r = 1, янв–фев 2026 — r = 3.
Мутанты: 2026 в «среднем по годам»; замены только у строки 2026 (у лет пусто); число дат периода без 2026; строка периода не считается; таблица шире 60 знаков."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_konst as K, g3_tablicy as T, g3_vidy as W
from models_v2.gl3v.harj_itog2.i2_md import too_wide
from tests.test_gl3v_harj_gl3_metriki import q, syn
from tests.test_gl3v_harj_gl3_obshie import mk_keys

NINE = {(2017, 0): 2.0} | {(y, 0): 1.0 for y in range(2018, 2026)}


def frames() -> tuple:
    full = syn(NINE).assign(repl=False)
    z26 = syn({(2026, 0): 3.0}).assign(repl=[True] + [False] * 16)
    prev = {h: {str(y): 0.1 for y in K.YEARS} | {"avg": 0.1} for h in K.HORIZONS}
    return {h: full for h in K.HORIZONS}, {h: z26 for h in K.HORIZONS}, prev


def test_t32_two_periods_dates_and_replacements_for_all_years_known_answer():
    Zf, Z26, prev = frames()
    t = T.t32(Zf, Z26, prev)
    rows = lambda lab: t[(t["h"] == 1) & (t["строка"] == lab)].iloc[0]  # noqa: E731
    per, nine, full, y26 = rows(T.LBL_B), rows(T.LBL_NINE), rows(T.LBL_M17), rows(T.LBL_2026)
    assert per["qlike_m17"] == pytest.approx((q(2.0) + q(3.0)) / 10, rel=1e-12) and per["qlike_pul"] == pytest.approx((q(2.0) + q(3.0)) / 10, rel=1e-12)
    assert nine["qlike_m17"] == pytest.approx(q(2.0) / 9, rel=1e-12) and nine["qlike_m17"] != pytest.approx(per["qlike_m17"], rel=1e-6)  # 2026 в среднее по годам не входит
    assert full["qlike_m17"] == pytest.approx(q(2.0) / 9, rel=1e-12)
    assert (per["дат_прогноза"], per["строк_ряда"], per["замен_фильтром"]) == (10, 170, 1) and per["доля_замен_%"] == pytest.approx(100 / 170, rel=1e-12)
    assert (y26["дат_прогноза"], y26["строк_ряда"], y26["замен_фильтром"]) == (1, 17, 1) and y26["доля_замен_%"] == pytest.approx(100 / 17, rel=1e-12)
    years = t[(t["h"] == 1) & t["строка"].isin([str(y) for y in K.YEARS])]
    assert years[["замен_фильтром", "дат_прогноза", "строк_ряда", "доля_замен_%"]].notna().all().all()  # столбцы заполнены для всех лет, не только для 2026
    assert (years["замен_фильтром"] == 0).all() and (years["дат_прогноза"] == 1).all() and (years["строк_ряда"] == 17).all()
    assert np.isnan(per["цель_проекта"]) and np.isnan(per["оригинал"])


def test_t36_and_t38_period_rows_known_answer():
    Zf, Z26, _ = frames()
    t6 = T.t36(Zf, Z26).set_index("показатель")
    assert t6.loc["период до 03.02.2026: QLIKE М17 (по бумагам)", "h1"] == pytest.approx((q(2.0) + q(3.0)) / 10, rel=1e-12)
    assert t6.loc["среднее по годам (девять лет): QLIKE М17", "h1"] == pytest.approx(q(2.0) / 9, rel=1e-12)
    assert t6.loc["период до 03.02.2026: строк (rv > 0)", "h1"] == 170
    assert "период до 03.02.2026: строк (rv > 0)" not in T.t36(Zf).set_index("показатель").index  # без рядов 2026 периода нет
    ck = {h: mk_keys(Zf[h], 5) for h in K.HORIZONS}
    t8 = T.t38(Zf, ck, Z26).set_index("показатель")
    assert t8.loc["период до 03.02.2026, собственные ключи HAR-J: QLIKE (М17)", "h1"] == pytest.approx((q(2.0) + q(3.0)) / 10, rel=1e-12)
    assert t8.loc["период до 03.02.2026, собственные ключи HAR-J: строк (rv > 0)", "h1"] == 170


def test_views_are_not_wider_than_60_characters_and_keep_numbers():
    """Все таблицы видов — не шире 60 знаков (знаки, не байты); ни одно число 3.2 не пропадает: каждое значение М17 периода есть в тексте."""
    Zf, Z26, prev = frames()
    t32, t6 = T.t32(Zf, Z26, prev), T.t36(Zf, Z26)
    ck = {h: mk_keys(Zf[h], 5) for h in K.HORIZONS}
    t8 = T.t38(Zf, ck, Z26)
    for name, text in (("3.2", W.block32(t32)), ("3.6", W.row36(t6)), ("3.8", W.row38(t8))):
        assert not too_wide(text), (name, too_wide(text)[:3])
        assert text.count("|") > 20
    per = t32[(t32["h"] == 1) & (t32["строка"] == T.LBL_B)].iloc[0]
    assert f"{per['qlike_m17']:.6f}" in W.block32(t32) and "до 03.02.2026" in W.block32(t32)
    wide = "| " + " | ".join(["х" * 12] * 6) + " |"
    assert too_wide(wide) and len(wide) > 60  # проверка ширины действительно ловит широкую таблицу (мутант)
