"""xgbtik st13: таблица ступеней, ключ ячейки (список и источник входят в ключ), решение «копировать из базы или считать» и побайтное копирование.

Известный ответ: ячейка бумаги, которой нет в списке, копируется из T17o_5 / T12_17o только если общая точка (точка, n_estimators) у ступени с исключением та же; бумага из списка — всегда счёт;
база без текущего ключа st12 — счёт. Копия — те же байты parquet, json с новыми stage и key и пометкой copied_from; остатки получают ключ, согласованный с json ячейки.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st13_helpers as X
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, otchet_vybor, st2_stages, st6_ostatki as O, st12_stages as S12, st13_excl as E, st13_run as R, st13_stages as S, store

ALL = list(consts.OWN_NAMES) + ["rv_IMOEX"]
CTX = {"matrix": "m", "grid": "g", "code": "c", "cols": ALL}
CTX12 = {"matrix": "m", "grid": "g", "code": "c12", "cols": ALL}


@pytest.fixture
def registered(eight):  # `eight` возвращает формы и обёртки ocenka как были; словари ступеней — ниже
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    S.register()
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def test_stage_table_chains_sources_and_bases():
    assert S.ORDER == ("T17o_5d", "T12_17o_d", "T17o_5d5", "T12_17o_d5") and S.CHAINS == {"d": S.ORDER[:2], "d5": S.ORDER[2:]}
    assert {s: (sp["kind"], sp["excl"], sp["source"], sp["base"]) for s, sp in S.ST13.items()} == {
        "T17o_5d": ("tune", "PARY", None, "T17o_5"), "T12_17o_d": ("multi", "PARY", "T17o_5d", "T12_17o"),
        "T17o_5d5": ("tune", "PARY5", None, "T17o_5"), "T12_17o_d5": ("multi", "PARY5", "T17o_5d5", "T12_17o")}
    assert all(sp["var"] == "o" for sp in S.ST13.values()) and set(S.ST13).isdisjoint(S12.ST12)


def test_register_adds_names_25_inputs_not_pooled(registered):
    assert all(s in consts.STAGES and consts.STAGES[s][1] is False for s in S.ORDER) and [otchet_vybor.n_inputs(s) for s in S.ORDER] == [25] * 4


def test_key_depends_on_list_contents_and_stage(monkeypatch, tmp_path):
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "a.csv", X.SPEC))
    k1 = S.key(CTX, "T17o_5d", "BBB", 5, 2018, tmp_path)
    assert k1 == S.key(CTX, "T17o_5d", "BBB", 5, 2018, tmp_path) and k1 != S12.key(CTX, "T17o_5", "BBB", 5, 2018, tmp_path)
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "b.csv", {**X.SPEC, ("BBB", 5): X.days("2015-02-02", 9)}))
    assert S.key(CTX, "T17o_5d", "BBB", 5, 2018, tmp_path) != k1  # список иной — ключ иной
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "c.csv", X.SPEC, dup=True))
    monkeypatch.setitem(E.LISTS, "PARY5", tmp_path / "c.csv")
    assert S.key(CTX, "T17o_5d", "BBB", 5, 2018, tmp_path) == k1 and S.key(CTX, "T17o_5d5", "BBB", 5, 2018, tmp_path) != k1  # вторая причина — та же пара; имя списка — часть ключа
    assert S.key({**CTX, "code": "c2"}, "T17o_5d", "BBB", 5, 2018, tmp_path) != k1 and S.key(CTX, "T12_17o_d", "BBB", 5, 2018, tmp_path) is None  # источник не готов


def test_code_sha_covers_st13_files_and_st12_code():
    assert {"st13_cell.py", "st13_excl.py", "st13_stages.py", "st12_cell.py", "st12_har.py"} <= set(S.CODE_FILES)


def _cell(root, stage, t, h, y, key, **extra):
    pq, js = store.paths(stage, t, h, y, root)
    pq.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ticker": t, "date": [pd.Timestamp("2018-01-02")], "yhat": [0.5]}).to_parquet(pq, index=False)
    meta = {"stage": stage, "ticker": t, "h": h, "year": y, "key": key, "n_val": 10, "params": H.GRID[0], "point": 0, "n_estimators": 2, **extra}
    js.write_text(json.dumps(meta))
    O.save(pd.DataFrame({"date": [pd.Timestamp("2017-01-03")], "y": [0.1], "yhat": [0.2]}), stage, t, h, y, root)


def _base(root, point_n=(0, 2)):
    """База T17o_5 (17 бумаг, якорь 2017) с ключами st12 и база T12_17o одного ключа; источник st13 — кривые с минимумом в (0, 2)."""
    curve = [[0, 2, 0.2], [0, 4, 0.3], [1, 2, 0.4], [1, 4, 0.5]]
    for t in data.TICKERS:
        _cell(root, "T17o_5", t, 5, 2017, S12.key(CTX12, "T17o_5", t, 5, 2017, root), qlike_val=curve)  # ключ базы — текущий ключ st12 (у tune источника нет)
        _cell(root, "T17o_5d", t, 5, 2017, "kd", qlike_val=curve)
    for t in data.TICKERS:  # ключ T12_17o зависит от ключей ячеек T17o_5 (источник) — они уже записаны
        _cell(root, "T12_17o", t, 5, 2017, S12.key(CTX12, "T12_17o", t, 5, 2017, root), point=point_n[0], n_estimators=point_n[1])


def test_decide_copy_calc_rules(monkeypatch, tmp_path):
    root = tmp_path / "cells"
    t0, t1 = data.TICKERS[0], data.TICKERS[1]
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "l.csv", {(t0, 5): X.days("2015-02-02", 3)}))
    _base(root)
    d = lambda st, t: R.decide(st, t, 5, 2017, CTX12, H.GRID, root)  # noqa: E731
    assert d("T17o_5d", t1) == "copy" and d("T17o_5d", t0) == "calc"  # бумага из списка — счёт, прочие — копия
    assert d("T12_17o_d", t1) == "copy" and d("T12_17o_d", t0) == "calc"  # общая точка (0, 2) у ступени с исключением та же, что у базы
    _base(root, point_n=(1, 4))
    assert d("T12_17o_d", t1) == "calc"  # точка базы (1, 4) ≠ точка с исключением (0, 2): считаем и «чужие» бумаги
    pq, js = store.paths("T17o_5", t1, 5, 2017, root)
    js.write_text(js.read_text().replace('"key": "', '"key": "x'))  # база без текущего ключа st12
    assert d("T17o_5d", t1) == "calc"


def test_copy_cell_bytes_json_and_ostatki(tmp_path):
    root = tmp_path / "cells"
    _cell(root, "T17o_5", "AAA", 5, 2017, "k5", qlike_val=[[0, 2, 0.2]])
    R.copy_cell("T17o_5d", "AAA", 5, 2017, "NEWKEY", root)
    (b_pq, b_js), (n_pq, n_js) = store.paths("T17o_5", "AAA", 5, 2017, root), store.paths("T17o_5d", "AAA", 5, 2017, root)
    assert b_pq.read_bytes() == n_pq.read_bytes()
    old, new = json.loads(b_js.read_text()), json.loads(n_js.read_text())
    assert new["key"] == "NEWKEY" and new["stage"] == "T17o_5d" and new["copied_from"] == "T17o_5" and new["excl"] == "PARY" and old["stage"] == "T17o_5" and old["key"] == "k5"
    assert {k: v for k, v in new.items() if k not in ("stage", "key", "copied_from", "excl")} == {k: v for k, v in old.items() if k not in ("stage", "key")}
    assert store.is_done("T17o_5d", "AAA", 5, 2017, "NEWKEY", root) and O.is_done("T17o_5d", "AAA", 5, 2017, root)
    assert O.paths("T17o_5", "AAA", 5, 2017, root)[0].read_bytes() == O.paths("T17o_5d", "AAA", 5, 2017, root)[0].read_bytes()
