"""Р7-SVOD10: одна клетка «модель × горизонт» — одно число во всех материалах (SVOD, COVERAGE, таблицы главы 3, слайды); мутант «клетка из другой версии» ловится."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svod10_helpers as H  # noqa: E402

from models_v2.gl3v.cov import build as cov_build  # noqa: E402
from models_v2.gl3v.cov import cells as cov_cells_mod  # noqa: E402
from models_v2.gl3v.cov import cur, src  # noqa: E402
from models_v2.gl3v.svod import build as svod_build  # noqa: E402
from models_v2.gl3v.tab3 import cell as tab_cell  # noqa: E402
from models_v2.gl3v.tab3.readers import Inputs  # noqa: E402


@pytest.fixture(scope="module")
def mats():
    snapshot = H.snapshot_memory()
    text, probs, _ = svod_build.collect()
    assert probs == [] and text is not None, probs
    return {"SVOD": H.svod_cells(text), "COVERAGE": H.cov_cells(cov_build.render()["TSELI_12.csv"]), "TAB": H.tab_cells(tab_cell.rows(Inputs(), snapshot)),
            "PRES": H.pres_cells(H.pres_slide7(snapshot))}


def test_cur_equals_independent_manifest_oracle():
    """Рекомендованная = текущая, точная = лучшая; версия, КЛ и число — из манифеста (независимый разбор JSON)."""
    ones = cur.read(src.ROOT)
    for (m, h), o in ones.items():
        want = H.oracle()[(m, h)]
        assert (H.f4(o.cur.m17), o.cur.label, H.f4(o.best.m17), o.best.label) == want, (m, h)
    assert {o.release for o in ones.values()} == {H.release()}


SIMPLE = "HAR-J (простая)"


def oracle142() -> dict:
    """Раскладка (142) для SVOD, таблиц главы 3 и слайдов: основная строка HAR-J — точная (сильнейшая) версия в обеих ячейках;
    рекомендованная (простая) идёт отдельной строкой «HAR-J (простая)» там, где она отличается от точной (h1, h5)."""
    want = dict(H.oracle())
    for h in H.HS:
        cur, vcur, best, vbest = want[("HAR-J", h)]
        if (cur, vcur) != (best, vbest):
            want[(SIMPLE, h)] = (cur, vcur, best, vbest)
            want[("HAR-J", h)] = (best, vbest, best, vbest)
    return want


def compare142(mats: dict) -> list:
    """COVERAGE (12 клеток, статус цели — по рекомендованной) сверяется с прежним оракулом, остальные — с раскладкой (142); набор ключей — точно."""
    bad = []
    for name, got in mats.items():
        want = H.oracle() if name == "COVERAGE" else oracle142()
        bad += H.compare({name: got}, want)
        bad += [f"{name} {k}: лишняя или недостающая клетка" for k in set(got) ^ set(want)]
    return bad


def test_oracle142_has_simple_rows_only_where_recommended_differs_from_exact():
    want = oracle142()
    assert sorted(k for k in want if k[0] == SIMPLE) == [(SIMPLE, 1), (SIMPLE, 5)] and len(want) == 14
    assert want[("HAR-J", 1)][:2] == want[("HAR-J", 1)][2:] and want[("HAR-J", 22)][:2] == want[("HAR-J", 22)][2:]
    assert want[(SIMPLE, 1)][1] != want[(SIMPLE, 1)][3]


def test_every_material_gives_the_same_number_and_version_for_each_cell(mats):
    assert set(mats) == {"SVOD", "COVERAGE", "TAB", "PRES"}
    assert len(mats["COVERAGE"]) == 12 and all(len(g) == 14 for n, g in mats.items() if n != "COVERAGE")
    assert compare142(mats) == []


def test_current_and_best_differ_where_roles_differ_and_are_labelled(mats):
    """У HAR-J h1 текущая (простая, рекомендованная) и лучшая (точная) — разные версии и числа: обе подписаны, а не слиты в одну."""
    c, v, b, vb = mats["COVERAGE"][("HAR-J", 1)]
    assert c != b and v != vb and "КЛ" in v and "КЛ" in vb


def test_release_is_from_manifest_not_literal():
    cs = cov_cells_mod.build(src.ROOT)
    assert {c.release for c in cs} == {H.release()}
    t = cov_build.render()["TSELI_12.md"]
    assert f"R{H.release()}" in t
    assert "выпуска FIX R8" not in t and "действующему FIX R8" not in t


def _swap_recommended_number(monkeypatch, h_bad: int, model: str):
    """Мутант: у рекомендованной версии клетки число взято из соседней версии (клетка из другой версии)."""
    real = src.manifests

    def mutated(root):
        out = copy.deepcopy(real(root))
        vs = out[h_bad]
        rec = next(v for v in vs if v["model"] == model and v.get("recommended"))
        other = next(v for v in vs if v["model"] == model and v["series_id"] != rec["series_id"] and "контроль" not in v["role"] and v["m17_full_cal"] != rec["m17_full_cal"])
        rec["m17_full_cal"] = other["m17_full_cal"]
        return out

    monkeypatch.setattr(src, "manifests", mutated)


@pytest.mark.parametrize("model,h", [("XGBoost", 5), ("LightGBM", 5), ("HAR-J", 5)])
def test_mutant_cell_from_other_version_is_caught_by_oracle(monkeypatch, model, h):
    ones_good = {k: (H.f4(o.cur.m17)) for k, o in cur.read(src.ROOT).items()}
    _swap_recommended_number(monkeypatch, h, model)
    mutated = {k: (H.f4(o.cur.m17)) for k, o in cur.read(src.ROOT).items()}
    assert mutated != ones_good
    want = H.oracle()
    bad = [k for k, v in mutated.items() if v != want[k][0]]
    assert bad == [(model, h)]


def test_cross_material_comparison_catches_one_material_with_other_version(mats):
    """Мутант в одном материале: слайды берут «лучшую» вместо «текущей» — сравнение с оракулом называет материал и клетку."""
    broken = {k: (v if k != ("XGBoost", 5) else (v[2], v[3], v[2], v[3])) for k, v in mats["PRES"].items()}
    bad = compare142({**mats, "PRES": broken})
    assert len(bad) == 1 and bad[0].startswith("PRES ('XGBoost', 5)")


def test_cross_material_comparison_catches_old_layout_in_one_material(mats):
    """Мутант (142): слайды оставили прежнюю раскладку — основная строка HAR-J h1 = простая версия, отдельной строки нет."""
    old = {k: v for k, v in mats["PRES"].items() if k[0] != SIMPLE}
    old[("HAR-J", 1)] = mats["PRES"][(SIMPLE, 1)]
    bad = compare142({**mats, "PRES": old})
    assert bad and all(b.startswith("PRES ") for b in bad)
    assert any(b.startswith("PRES ('HAR-J', 1): ") and "вместо" in b for b in bad) and any(b.startswith(f"PRES ('{SIMPLE}', 1): лишняя") for b in bad)
    assert not any("XGBoost" in b or "LightGBM" in b or "Гибрид" in b for b in bad)


def test_best_is_exact_not_minimum_over_all_rows():
    """Прежняя «лучшая» = минимум по всем строкам (sic): у HAR-J h5 минимум — прежняя рекомендованная T1c10.E1, а точная — T1-FULL-FINAL; ячейка берёт точную."""
    cs = {(c.model, c.h): c for c in cov_cells_mod.build(src.ROOT)}
    m = H.manifest(5)
    mins = min(v["m17_full_cal"] for v in m["versions"] if v["model"] == "HAR-J" and v["series_id"] != H.HARC and "контроль HAR-RV" not in v["role"])
    exact = next(v for v in m["versions"] if v["model"] == "HAR-J" and v["role"] == "exact")
    assert cs[("HAR-J", 5)].best == pytest.approx(exact["m17_full_cal"])
    assert mins < exact["m17_full_cal"] + 1e-12  # минимум по строкам не больше точной; ячейка от него не зависит
