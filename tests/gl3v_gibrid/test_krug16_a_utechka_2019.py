"""Круг 16, часть А (Z29, К19): утечка на настоящих рядах, дата 24.04.2019 (до гэпа MOEX 13.05.2019; решение собрания MOEX опубликовано 25.04.2019 в 18:29). «Прогноз на d не меняется при подмене всех rv со строк tp > d, признаков, рядов пула, закрытий, событий и фактов, не известных на d»
для всех вариантов на h5 и h22; Дс, Др и подмена действуют на проверяемых строках."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug16_a as G, krug16_a_utechka as U


def test_utechka_2019_prognoz_na_d_ne_menyaetsya():
    dfs, cols = U.okno("2019-04-24")
    r = U.utechka(dfs, cols, G.kontekst16(), "2019-04-24")
    assert r["utechka"] == 0.0
    assert {k: v for k, v in r.items() if k.startswith("aktiven")} == {k: 1.0 for k in r if k.startswith("aktiven")}  # Дс, Др и подмена не вхолостую
