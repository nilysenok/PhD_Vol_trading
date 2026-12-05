"""xgbtik st21: решение «копировать из базы или считать», побайтное копирование, порядок задач, счётчик готовности.

Известный ответ: ячейка бумаги, которой нет в списке, копируется из T18gp12_5 / T12_18gp12 только если у базы текущий ключ st14 и общая точка (точка, n_estimators) у ступени с исключением
та же; бумага из списка — всегда счёт; база без текущего ключа — счёт. Копия — те же байты parquet, json с новыми stage и key и пометками copied_from, excl; остатки получают ключ,
согласованный с json ячейки.
"""
from __future__ import annotations

import json

import pandas as pd
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st13_helpers as X

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, st6_ostatki as O, st13_excl as E, st14_stages as S14, st21_run as R, st21_stages as S, store

ALL = list(consts.OWN_NAMES) + ["rv_IMOEX"]
CTX14 = {"matrix": "m", "grid": "g", "code": "c14", "cols": ALL}
T0, T1 = data.TICKERS[0], data.TICKERS[1]


def _cell(root, stage, t, h, y, key, **extra):
    pq, js = store.paths(stage, t, h, y, root)
    pq.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ticker": t, "date": [pd.Timestamp("2018-01-02")], "yhat": [0.5]}).to_parquet(pq, index=False)
    js.write_text(json.dumps({"stage": stage, "ticker": t, "h": h, "year": y, "key": key, "n_val": 10, "params": H.GRID[0], "point": 0, "n_estimators": 2, **extra}))
    O.save(pd.DataFrame({"date": [pd.Timestamp("2017-01-03")], "y": [0.1], "yhat": [0.2]}), stage, t, h, y, root)


def _base(root, point_n=(0, 2)):
    """База T18gp12_5 (17 бумаг, якорь 2017) с текущими ключами st14 и база T12_18gp12 того же вида; источник st21 — кривые с минимумом в (0, 2)."""
    curve = [[0, 2, 0.2], [0, 4, 0.3], [1, 2, 0.4], [1, 4, 0.5]]
    for t in data.TICKERS:
        _cell(root, "T18gp12_5", t, 5, 2017, S14.key(CTX14, "T18gp12_5", t, 5, 2017, root), qlike_val=curve)
        _cell(root, "T18gp12_5d", t, 5, 2017, "kd", qlike_val=curve)
    for t in data.TICKERS:  # ключ T12_18gp12 зависит от ключей ячеек T18gp12_5 (источник) — они уже записаны
        _cell(root, "T12_18gp12", t, 5, 2017, S14.key(CTX14, "T12_18gp12", t, 5, 2017, root), point=point_n[0], n_estimators=point_n[1])


def test_decide_copy_calc_rules(monkeypatch, tmp_path):
    root = tmp_path / "cells"
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "l.csv", {(T0, 5): X.days("2015-02-02", 3)}))
    _base(root)
    d = lambda st, t: R.decide(st, t, 5, 2017, CTX14, H.GRID, root)  # noqa: E731
    assert d("T18gp12_5d", T1) == "copy" and d("T18gp12_5d", T0) == "calc"  # бумага из списка — счёт, прочие — копия
    assert d("T12_18gp12_d", T1) == "copy" and d("T12_18gp12_d", T0) == "calc"  # общая точка (0, 2) у ступени с исключением та же, что у базы
    _base(root, point_n=(1, 4))
    assert d("T12_18gp12_d", T1) == "calc"  # точка базы (1, 4) ≠ точка с исключением (0, 2): считаем и «чужие» бумаги
    _base(root, point_n=(0, 4))
    assert d("T12_18gp12_d", T1) == "calc"  # та же точка сетки, но иное число деревьев — тоже другая общая точка
    _base(root, point_n=(1, 2))
    assert d("T12_18gp12_d", T1) == "calc"  # иная точка сетки при том же n
    pq, js = store.paths("T18gp12_5", T1, 5, 2017, root)
    js.write_text(js.read_text().replace('"key": "', '"key": "x'))  # база без текущего ключа st14
    assert d("T18gp12_5d", T1) == "calc"


def test_decide_calc_when_base_missing_or_residuals_missing(monkeypatch, tmp_path):
    root = tmp_path / "cells"
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "l.csv", {(T0, 5): X.days("2015-02-02", 3)}))
    _base(root)
    O.paths("T18gp12_5", T1, 5, 2017, root)[1].unlink()
    assert R.decide("T18gp12_5d", T1, 5, 2017, CTX14, H.GRID, root) == "calc"  # остатков базы нет — копировать нечего


def test_listed_ticker_is_calc_for_every_horizon_and_year(monkeypatch, tmp_path):
    root = tmp_path / "cells"
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "l.csv", {(T0, 5): X.days("2015-02-02", 3)}))
    assert all(R.decide(st, T0, h, y, CTX14, H.GRID, root) == "calc" for st in S.ORDER for h in (1, 5, 22) for y in (2017, 2025))  # базы нет вовсе — тоже счёт


def test_copy_cell_bytes_json_and_ostatki(tmp_path):
    root = tmp_path / "cells"
    _cell(root, "T18gp12_5", "AAA", 5, 2017, "k5", qlike_val=[[0, 2, 0.2]])
    R.copy_cell("T18gp12_5d", "AAA", 5, 2017, "NEWKEY", root)
    (b_pq, b_js), (n_pq, n_js) = store.paths("T18gp12_5", "AAA", 5, 2017, root), store.paths("T18gp12_5d", "AAA", 5, 2017, root)
    assert b_pq.read_bytes() == n_pq.read_bytes()
    old, new = json.loads(b_js.read_text()), json.loads(n_js.read_text())
    assert new["key"] == "NEWKEY" and new["stage"] == "T18gp12_5d" and new["copied_from"] == "T18gp12_5" and new["excl"] == "PARY" and old["stage"] == "T18gp12_5" and old["key"] == "k5"
    assert {k: v for k, v in new.items() if k not in ("stage", "key", "copied_from", "excl")} == {k: v for k, v in old.items() if k not in ("stage", "key")}
    assert store.is_done("T18gp12_5d", "AAA", 5, 2017, "NEWKEY", root) and O.is_done("T18gp12_5d", "AAA", 5, 2017, root)
    assert O.paths("T18gp12_5", "AAA", 5, 2017, root)[0].read_bytes() == O.paths("T18gp12_5d", "AAA", 5, 2017, root)[0].read_bytes()


def test_order_puts_listed_ticker_first_and_covers_all_horizons(monkeypatch, tmp_path):
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "l.csv", {(T1, 5): X.days("2015-02-02", 3)}))
    tasks = R.order("T18gp12_5d", [2017, 2018])
    assert len(tasks) == 2 * 3 * 17 and tasks[0] == ("T18gp12_5d", T1, 1, 2017) and {t[2] for t in tasks} == {1, 5, 22} and len({t[1] for t in tasks}) == 17
