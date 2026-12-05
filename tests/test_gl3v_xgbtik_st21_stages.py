"""xgbtik st21: таблица ступеней, регистрация без следа в общих реестрах, ключ ячейки (список пар, источник, код входят в ключ).

Известный ответ: смена содержимого списка, имени списка, ключа ячейки источника, кода или любого параметра ступени даёт другой ключ; ключ ступени с исключением ≠ ключу базы st14;
вторая причина той же пары (две строки списка) ключ не меняет (множество пар).
"""
from __future__ import annotations

import json

import test_gl3v_xgbtik_st13_helpers as X
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура)
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, otchet_vybor, st2_stages, st13_excl as E, st14_stages as S14, st21_stages as S, store

ALL = list(consts.OWN_NAMES) + ["rv_IMOEX"]
CTX = {"matrix": "m", "grid": "g", "code": "c", "cols": ALL}


@pytest.fixture
def registered(eight):  # noqa: F811
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    S.register()
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def _source(root, stage, h, year, key="k"):
    for t in data.TICKERS:
        pq, js = store.paths(stage, t, h, year, root)
        pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_bytes(b"")
        js.write_text(json.dumps({"key": f"{key}{t}"}))


def test_stage_table_chain_source_and_base():
    assert S.ORDER == ("T18gp12_5d", "T12_18gp12_d") and S.CHAINS == {"d": S.ORDER}
    assert {s: (sp["kind"], sp["excl"], sp["source"], sp["base"], sp["var"], sp["sel"]) for s, sp in S.ST21.items()} == {
        "T18gp12_5d": ("tune", "PARY", None, "T18gp12_5", "gp", True), "T12_18gp12_d": ("multi", "PARY", "T18gp12_5d", "T12_18gp12", "gp", True)}
    assert set(S.ST21).isdisjoint(S14.ST14) and all(S14.ST14[sp["base"]]["var"] == sp["var"] and S14.ST14[sp["base"]]["sel"] == sp["sel"] for sp in S.ST21.values())


def test_reestr_register_adds_names_14_inputs_and_leaves_no_trace(registered):
    assert all(s in consts.STAGES and consts.STAGES[s] == ("P14", False, None) for s in S.ORDER) and [otchet_vybor.n_inputs(s) for s in S.ORDER] == [14, 14]


def test_reestr_dicts_restored_after_fixture(eight):  # noqa: F811
    assert "T12_18gp12_d" not in consts.STAGES and "T18gp12_5d" not in consts.STAGES  # прежний тест не оставил имён st21


def test_key_depends_on_list_contents_name_and_stage(monkeypatch, tmp_path):
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "a.csv", X.SPEC))
    k1 = S.key(CTX, "T18gp12_5d", "BBB", 5, 2017, tmp_path)
    assert k1 == S.key(CTX, "T18gp12_5d", "BBB", 5, 2017, tmp_path) and k1 != S14.key(CTX, "T18gp12_5", "BBB", 5, 2017, tmp_path)
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "b.csv", {**X.SPEC, ("BBB", 5): X.days("2015-02-02", 9)}))
    assert S.key(CTX, "T18gp12_5d", "BBB", 5, 2017, tmp_path) != k1  # список иной — ключ иной
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "c.csv", X.SPEC, dup=True))
    assert S.key(CTX, "T18gp12_5d", "BBB", 5, 2017, tmp_path) == k1  # вторая причина — та же пара
    assert S.key({**CTX, "code": "c2"}, "T18gp12_5d", "BBB", 5, 2017, tmp_path) != k1 and S.key(CTX, "T18gp12_5d", "AAA", 5, 2017, tmp_path) != k1


def test_multi_key_depends_on_source_cells_and_is_none_when_source_missing(monkeypatch, tmp_path):
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "a.csv", X.SPEC))
    assert S.key(CTX, "T12_18gp12_d", "BBB", 5, 2017, tmp_path) is None  # источник не готов
    _source(tmp_path, "T18gp12_5d", 5, 2017)
    k1 = S.key(CTX, "T12_18gp12_d", "BBB", 5, 2017, tmp_path)
    assert k1 is not None
    _source(tmp_path, "T18gp12_5d", 5, 2017, key="z")  # ключ любой ячейки источника иной
    assert S.key(CTX, "T12_18gp12_d", "BBB", 5, 2017, tmp_path) != k1


def test_later_anchor_needs_total_gain(monkeypatch, tmp_path):
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "a.csv", X.SPEC))
    assert S.key(CTX, "T18gp12_5d", "BBB", 5, 2018, tmp_path) is None  # у якоря 2018 нет total_gain 2017 — отбор невозможен


def test_spec_records_exclusion_floor_bounds_and_selection(monkeypatch, tmp_path):
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "a.csv", X.SPEC))
    sp = S.spec("T18gp12_5d", ALL, 5, 2017, tmp_path)
    assert sp["excl"] == "PARY" and sp["excl_pairs"] == E.digest(E.pairs_of("PARY")) and sp["var"] == "gp" and sp["k_sel"] == S14.K_SEL
    assert "без исключённых пар" in sp["floor"]["of"] and "без исключённых пар" in sp["v0_bounds"]


def test_code_sha_covers_st21_st13_excl_and_st14_code():
    assert {"st21_cell.py", "st21_stages.py", "st13_excl.py", "st14_cell.py", "st14_har.py", "st14_stages.py", "st12_cell.py"} <= set(S.CODE_FILES)
