"""Р5-TAB2, таблицы 2.2–2.4 и внешние признаки 2.6: время известности, вердикт сдвига М0, правило PIT, задержка публикации — из М0; нет даты — «нет источника»."""
from __future__ import annotations

import csv

from models_v2.gl3v.t2tab import src, t_m0

MD = """текст
| Ряд | Лаг в коде (файл:строка) | Требуемый лаг | Вердикт |
|---|---|---|---|
| 8 отраслевых индексов + IMOEX | 0 | 0 | нет утечки |
| 10 рядов Yahoo (вкл. brent, gold) | 0: закрытие США дня t | 1 торговый день | **утечка** в 7 из 8 |
| cpi_ru, cpi_us | 0 от метки | от публикации | **утечка ~40 дней** |

дальше
| Ряд | другая таблица |
"""


def _csv(name: str) -> list:
    with open(src.OUT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_known_answer_parse_and_pick_on_synthetic_md(tmp_path):
    p = tmp_path / "m0.md"
    p.write_text(MD, encoding="utf-8")
    rows = t_m0.verdict_rows(p)
    assert [r["verdict"] for r in rows] == ["нет утечки", "утечка в 7 из 8", "утечка ~40 дней"]  # разбор останавливается на пустой строке
    assert t_m0.pick_verdict("sp500", "Yahoo", rows)["verdict"] == "утечка в 7 из 8"       # по группе
    assert t_m0.pick_verdict("cpi_us", "макро", rows)["verdict"] == "утечка ~40 дней"       # по имени в подписи
    assert t_m0.pick_verdict("MOEXOG", "индекс MOEX", rows)["verdict"] == "нет утечки"      # отраслевые
    assert t_m0.pick_verdict("zzz", "макро", rows)["verdict"].startswith("нет источника")


def test_real_tables_known_cells():
    g = {r["asset"]: r for r in _csv("2_3_global.csv")}
    assert g["sp500"]["lag_in_code"].startswith("0") and g["sp500"]["m0_verdict"].startswith("утечка") and g["sp500"]["pit_changed"] == "8 из 8"
    m = {r["asset"]: r for r in _csv("2_4_makro.csv")}
    assert m["key_rate_cbr"]["m0_verdict"] == "нет утечки" and m["key_rate_cbr"]["pit_changed"] == "0 из 4"
    assert "нет источника" in m["cpi_ru"]["publication_delay"] and "нет источника" not in m["fed_rate"]["publication_delay"]
    i = {r["asset"]: r for r in _csv("2_2_indeksy.csv")}
    assert i["IMOEX"]["m0_verdict"].startswith("нет утечки") and i["CNYRUB_TOM"]["m0_verdict"].startswith("утечка")
    assert all(r["availability_check"] and "не выполнялась" not in r["availability_check"] for r in g.values())


def test_every_asset_verdict_equals_independent_rebuild():
    inv, rows, table = t_m0.inventar(), t_m0.verdict_rows(), t_m0.pit()
    cols = src.config()["feature_cols"]
    for name in ("2_2_indeksy.csv", "2_3_global.csv", "2_4_makro.csv"):
        for r in _csv(name):
            assert r["m0_verdict"] == t_m0.pick_verdict(r["asset"], inv[r["asset"]]["группа"], rows)["verdict"], (name, r["asset"])
            assert r["pit_changed"] == t_m0.pit_summary(r["asset"], cols, table)["pit_changed"], (name, r["asset"])


def test_mutation_swapped_verdict_is_caught_by_rebuild_comparison():
    rows = t_m0.verdict_rows()
    mut = [dict(r, verdict="нет утечки") if "Yahoo" in r["label"] else r for r in rows]
    inv = t_m0.inventar()
    real = next(r for r in _csv("2_3_global.csv") if r["asset"] == "sp500")
    assert real["m0_verdict"] != t_m0.pick_verdict("sp500", inv["sp500"]["группа"], mut)["verdict"]


def test_mutation_pit_share_zero_is_not_counted_as_changed():
    table = {"a": {"доля_строк_изменено": "0.0", "стало": "x"}, "a_lag1": {"доля_строк_изменено": "0.5", "стало": "правило"}}
    s = t_m0.pit_summary("a", ["a", "a_lag1"], table)
    assert (s["pit_changed"], s["pit_share_rows"], s["pit_rule"]) == ("1 из 2", "0.5–0.5", "правило")
