"""tabl круга 7 на реальных ячейках трёх выбранных версий (нет ячеек или файлов выбора — пропуск): независимый пересчёт по json — версии из двух файлов VYBOR, проверка «внутри диапазонов
таблицы 2.6» по каждой из 27 пар (h, якорь), статистики таблицы, гиперпараметры по якорям в описании, мета усадки h22 против ячеек источника, число моделей группы h5.
Диапазоны таблицы 2.6 выписаны здесь. Прогнозы и метрики тест не читает; файлы пишутся только во временный каталог.
"""
from __future__ import annotations

import csv
import json
from collections import Counter

import pytest
import test_gl3v_xgbtik_tabl_helpers as H

from models_v2.gl3v.xgbtik import consts, tabl_cfg, tabl_k7

NEED = (consts.CELLS, tabl_cfg.VYBOR, tabl_cfg.VYBOR_K7, tabl_cfg.STUPENI_K7)
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEED), reason="нет ячеек или файлов выбора")
TABLE_26 = {"max_depth": (3, 8), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9), "colsample_bytree": (0.5, 0.8), "min_child_weight": (5, 50),
            "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0), "n_estimators": (500, 2000)}
YEARS = range(2017, 2026)


def own_versions() -> dict:
    """Независимое чтение двух файлов выбора (h1 — строка картины A, h5 и h22 — строки со статусом vybrana)."""
    with open(tabl_cfg.VYBOR, newline="", encoding="utf-8") as f:
        a = {int(r["h"]): (r["stupen"], r["forma"]) for r in csv.DictReader(f, delimiter=";") if r["kartina"] == "A"}
    with open(tabl_cfg.VYBOR_K7, newline="", encoding="utf-8") as f:
        k = {int(r["h"]): (r["stupen"], r["forma"]) for r in csv.DictReader(f, delimiter=";") if r["status"] == "vybrana"}
    return {1: a[1], 5: k[5], 22: k[22]}


def meta(stage, t, h, y):
    return json.loads((consts.CELLS / stage / f"{t}_h{h}_{y}.json").read_text())


def facts_stage(stage):
    """Ступень, чьи ячейки хранят гиперпараметры: у усадки — источник из поля `source` (то же значение во всех ячейках)."""
    m = meta(stage, H.TICKERS[0], 22, 2017) if stage.startswith("T19u") else None
    return m["source"] if m else stage


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    out = tmp_path_factory.mktemp("k7")
    v = tabl_k7.versions_from_files()
    files = {p.name: t for p, t in tabl_k7.build(v, out=out, opis=out / "OPIS.md").items()}
    return v, files


def test_versions_equal_independent_reading_of_both_files(real):
    assert real[0] == own_versions() and real[0][1][0] == "T12_18gp12"


def pair_values(stage, h, y):
    src = facts_stage(stage)
    out = []
    for t in H.TICKERS:
        m = meta(src, t, h, y)
        out.append(tuple(m["n_estimators"] if n == "n_estimators" else m["params"][n] for n in TABLE_26))
    return out


def test_27_pairs_recounted_independently(real):
    v, files = real
    bad = []
    for h, (stage, _) in v.items():
        for y in YEARS:
            vals = pair_values(stage, h, y)
            assert len(set(vals)) == 1, (h, y)  # точка и число деревьев общие для 17 бумаг
            if any(not (lo <= x <= hi) for x, (lo, hi) in zip(vals[0], TABLE_26.values())):
                bad.append((h, y))
    md = files["TABL_GIPERPARAMETRY_TIK.md"]
    assert (f"внутри диапазонов таблицы 2.6: да** ({27 - len(bad)} из 27" in md) if not bad else (f"нет** ({27 - len(bad)} из 27" in md)
    assert f"| h{22} | " + " | ".join("нет" if (22, y) in bad else "да" for y in YEARS) + " |" in md


def test_table_statistics_recounted_independently(real):
    v, files = real
    for name, (lo, hi) in TABLE_26.items():
        idx = list(TABLE_26).index(name)
        for h, (stage, _) in v.items():
            xs = [pair_values(stage, h, y)[0][idx] for y in YEARS]
            top = max(Counter(xs).values())
            r = H.pick(files["TABL_GIPERPARAMETRY_TIK.csv"], name, f"h{h}")
            assert float(r["значения: мин"]) == min(xs) and float(r["значения: макс"]) == max(xs), (name, h)
            assert float(r["самое частое значение"]) == min(x for x, c in Counter(xs).items() if c == top) and int(r["с ним единиц"]) == top
            assert int(r["внутри диапазона (единиц)"]) == sum(lo <= x <= hi for x in xs) and int(r["всего единиц"]) == len(xs)


def rule_stage_h22() -> str:
    """Ступень строки сравнения h22 (status po_pravilu в krug_7/VYBOR.csv): после решения X-025 версия h22 — `T12_20v100`, а усадка `T19u25` — эта строка."""
    with open(tabl_cfg.VYBOR_K7, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if int(r["h"]) == 22 and r["status"] == "po_pravilu"]
    assert len(rows) == 1
    return rows[0]["stupen"]


def test_shrink_cells_equal_source_cells_independently(real):
    v, _ = real
    stage = rule_stage_h22()  # прежнее свойство — у усадки (строка сравнения); версия h22 теперь общие деревья — ниже её проверка
    assert stage.startswith("T19u") and v[22][0] == "T12_20v100"
    for y in YEARS:
        for t in H.TICKERS:
            m = meta(v[22][0], t, 22, y)
            assert m["omega"] == 1.0 and m["n_pool_tickers"] == len(H.TICKERS) and "source_key" not in m, (t, y)  # версия h22: общие деревья (как h5), не усадка
    for y in YEARS:
        for t in H.TICKERS:
            u, s = meta(stage, t, 22, y), meta(facts_stage(stage), t, 22, y)
            assert (u["params"], u["n_estimators"], u["point"], u["source_key"]) == (s["params"], s["n_estimators"], s["point"], s["key"]), (t, y)


def test_group_h5_one_model_per_anchor_in_text(real):
    v, files = real
    st = v[5][0]
    assert all(meta(st, t, 5, y)["omega"] == 1.0 and meta(st, t, 5, y)["n_pool_tickers"] == len(H.TICKERS) for t in H.TICKERS for y in YEARS)
    assert row_n(files, 5) == str(len(YEARS)) and row_n(files, 1) == str(len(YEARS) * len(H.TICKERS))
    assert f"Итоговых моделей деревьев — {len(YEARS)} (по одной на якорь), а не {len(YEARS) * len(H.TICKERS)}" in files["OPIS.md"]


def row_n(files, h):
    return H.pick(files["TABL_GIPERPARAMETRY_TIK.csv"], "число деревьев на модель (среднее)", f"h{h}")["всего единиц"]


def test_hyperparameters_by_anchor_in_description_recounted(real):
    v, files = real
    text = files["OPIS.md"]
    for h, (stage, _) in v.items():
        by = {}
        for y in YEARS:
            m = meta(facts_stage(stage), H.TICKERS[0], h, y)
            pt = m.get("setka_point", m["point"])
            vals = tuple(m["n_estimators"] if n == "n_estimators" else m["params"][n] for n in TABLE_26)
            by.setdefault((pt, vals), []).append(y)
        for (pt, vals), ys in by.items():
            line = ", ".join(f"{n} {format(x, '.12g')}" for n, x in zip(TABLE_26, vals))
            years = f"{ys[0]}–{ys[-1]}" if ys == list(range(ys[0], ys[-1] + 1)) and len(ys) > 1 else ", ".join(map(str, ys))
            assert f"{years}: точка сетки {pt}; {line}" in text, (h, ys)
