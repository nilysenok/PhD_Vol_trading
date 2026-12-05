"""tabl на реальных ячейках T12_18gp12 (нет ячеек или total_gain — пропуск): отобранные признаки пересчитаны независимо по файлам total_gain моделей T6_5a (свой цикл, без `select_features`),
сверены с метой ячеек, csv и таблицей «сколько якорей из девяти»; все 27 пар (h, якорь) внутри диапазонов таблицы 2.6; прогнозы и метрики не читаются.
"""
from __future__ import annotations

import json

import pytest
import test_gl3v_xgbtik_tabl_helpers as H

from models_v2.gl3v.xgbtik import consts, tabl_run
from models_v2.gl3v.xgbtik.consts import OWN_NAMES

STAGE, FORMA = "T12_18gp12", "T2c30"
GAINS = consts.CELLS.parent / "gains"
pytestmark = pytest.mark.skipif(not ((consts.CELLS / STAGE).exists() and GAINS.exists()), reason="нет ячеек T12_18gp12 или total_gain")
K = 12
FIRST = consts.ANCHORS[0]


@pytest.fixture(scope="module")
def real():
    files = {p.name: t for p, t in tabl_run.build(STAGE, FORMA, True).items()}
    cells = {(h, y, t): json.loads((consts.CELLS / STAGE / f"{t}_h{h}_{y}.json").read_text()) for h in consts.HORIZONS for y in consts.ANCHORS for t in H.TICKERS}
    return files, cells


def top_by_gain(h: int, y: int) -> list:
    """Независимо: среднее по бумагам total_gain моделей якоря y−1 → K лучших (ничья — раньше в OWN_NAMES), в порядке OWN_NAMES."""
    tot = dict.fromkeys(OWN_NAMES, 0.0)
    for t in H.TICKERS:
        g = json.loads((GAINS / f"{t}_h{h}_{y - 1}.json").read_text())["gain"]
        for n in OWN_NAMES:
            tot[n] += g.get(n, 0.0) / len(H.TICKERS)
    best = []
    for _ in range(K):
        left = [n for n in OWN_NAMES if n not in best]
        best.append(max(left, key=lambda n: (tot[n], -OWN_NAMES.index(n))))
    return [n for n in OWN_NAMES if n in best]


def test_selected_features_match_independent_recount_from_gains(real):
    files, cells = real
    flags = {(int(r["h"]), int(r["якорь"]), r["признак"]): int(r["отобран (1 — да)"]) for r in H.rows_of(files[f"OTBOR_PRIZNAKOV_TIK__{STAGE}_{FORMA}.csv"])}
    assert len(flags) == len(consts.HORIZONS) * len(consts.ANCHORS) * len(OWN_NAMES)
    for h in consts.HORIZONS:
        for y in consts.ANCHORS:
            want = list(OWN_NAMES) if y == FIRST else top_by_gain(h, y)
            for t in H.TICKERS:
                assert cells[(h, y, t)]["cols"] == want + ["w0", "m0"], (h, y, t)
            assert {n for n in OWN_NAMES if flags[(h, y, n)]} == set(want)


def test_counts_in_md_match_recount(real):
    files, _ = real
    md = files[f"TABL_GIPERPARAMETRY_TIK__{STAGE}_{FORMA}.md"]
    sec = md.split("## Какие признаки деревьев отобраны по якорям")[1].split("\n## ")[0]
    got = {ln.split("|")[1].strip(" `"): [int(x) for x in ln.strip("|").split("|")[1:]] for ln in sec.splitlines() if ln.startswith("| `")}
    for n in OWN_NAMES:
        per_h = [sum(n in (OWN_NAMES if y == FIRST else top_by_gain(h, y)) for y in consts.ANCHORS) for h in consts.HORIZONS]
        assert got[n] == per_h + [sum(per_h)], n
    assert "14: 12 собственных признаков из 23" in md


def test_pairs_inside_ranges_and_form_formula(real):
    files, cells = real
    md = files[f"TABL_GIPERPARAMETRY_TIK__{STAGE}_{FORMA}.md"]
    assert "**Все значения внутри диапазонов таблицы 2.6: да** (27 из 27 пар (h, якорь)" in md
    assert "форма `T2c30`: exp(ŷ + 0.3·s²)" in md and "начальное приближение бустинга | линейная HAR своей бумаги" in md
    assert all(m["common"] and m["var"] == "gp" and m["floor_final"] is not None and len(m["har_final"]) == 6 for m in cells.values())
