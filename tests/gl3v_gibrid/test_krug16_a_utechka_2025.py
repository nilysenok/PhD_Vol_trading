"""Круг 16, часть А (Z29, К19): утечка на настоящих рядах, дата 29.12.2025 (накануне публикации решения собрания ЛУКОЙЛа 30.12.2025 в 12:31 и до гэпа 12.01.2026). «Прогноз на d не меняется при подмене всех rv со строк tp > d, признаков, рядов пула, закрытий, событий и фактов, не известных на d»
для всех вариантов на h5 и h22; Дс, Др и подмена действуют на проверяемых строках."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug16_a as G, krug16_a_utechka as U


def test_utechka_2025_prognoz_na_d_ne_menyaetsya():
    dfs, cols = U.okno("2025-12-29")
    r = U.utechka(dfs, cols, G.kontekst16(), "2025-12-29")
    assert r["utechka"] == 0.0
    assert {k: v for k, v in r.items() if k.startswith("aktiven")} == {k: 1.0 for k in r if k.startswith("aktiven")}
