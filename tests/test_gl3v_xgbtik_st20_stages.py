"""xgbtik st20 (лист Л6): реестр ступеней Т20в, сетка из одной точки 32, ключ кэша (смена любого параметра ступени — промах), задания запуска и dev-оценка."""
from __future__ import annotations

import json

import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, otchet_vybor, st20_ocenka, st20_run as R, st20_stages as S, store
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5

CTX = {"matrix": "m", "code": "c", "cols": T12.COLS, "grid": "g"}


def ready(root, stage, h, years, key="k"):
    for y in years:
        for t in data.TICKERS:
            pq, js = store.paths(stage, t, h, y, root)
            pq.parent.mkdir(parents=True, exist_ok=True)
            pq.write_bytes(b"")
            js.write_text(json.dumps({"key": key}))


def test_registry_chains_and_registration_is_undone_by_fixture(registered):
    before = set(consts.STAGES)
    S.register()
    assert set(S.ST20) == {"T20v100_5", "T12_20v100", "T20v10_5", "T12_20v10"}
    assert S.CHAINS == {"w100": ("T20v100_5", "T12_20v100"), "w10": ("T20v10_5", "T12_20v10")} and S.ORDER == ("T20v100_5", "T12_20v100", "T20v10_5", "T12_20v10")
    assert [S.ST20[s]["omega"] for s in S.ORDER] == [1.0, 1.0, 0.1, 0.1] and all(S.ST20[s]["hs"] == (5, 22) for s in S.ST20)  # h1 нигде нет
    assert all(s in consts.STAGES and not consts.STAGES[s][1] and otchet_vybor.n_inputs(s) == otchet_vybor.n_inputs(S.BASE_STAGE) for s in S.ST20)  # входов столько же, сколько у основы T18gp12 (12 + w0 + m0; в миниатюре K_SEL = 3) and set(S.ST20) - before == set(S.ST20)
    assert [S.is_group(s) for s in S.ORDER] == [True, True, False, False]


def test_registry_is_clean_after_previous_test():
    assert not set(S.ST20) & set(consts.STAGES)  # фикстура `registered` вернула общий реестр: ступеней листа в нём нет


def test_grid_is_one_real_point_32():
    from models_v2.gl3v.xgbtik import grid
    t5 = grid.read_setka(SETKA_T5)
    assert S.grid_of(t5) == [t5[32]] and S.POINT == 32 and S.NS == (500, 750, 1000, 1500, 2000) and S.BASE_STAGE == "T18gp12_5"


def test_keys_miss_on_any_stage_parameter_and_none_when_input_not_ready(registered, tmp_path, monkeypatch):
    cells = tmp_path / "cells"
    assert S.key(CTX, "T20v10_5", "BBB", 5, 2018, cells) is None  # total_gain якоря 2017 не готовы
    T.write_gains(cells, 5, [2017])
    k = {s: S.key(CTX, s, "BBB", 5, 2018, cells) for s in ("T20v10_5", "T20v100_5")}
    assert k["T20v10_5"] and k["T20v100_5"] and k["T20v10_5"] != k["T20v100_5"] and S.key(CTX, "T12_20v10", "BBB", 5, 2018, cells) is None  # нет кривых
    for name, new in (("POINT", 9), ("NS", (500, 750))):
        with monkeypatch.context() as mp:
            mp.setattr(S, name, new)
            assert S.key(CTX, "T20v10_5", "BBB", 5, 2018, cells) != k["T20v10_5"], name
    for name, new in (("omega", 0.2),):  # смена ω ступени — промах
        with monkeypatch.context() as mp:
            mp.setitem(S.ST20["T20v10_5"], name, new)
            assert S.key(CTX, "T20v10_5", "BBB", 5, 2018, cells) != k["T20v10_5"]
    with monkeypatch.context() as mp:
        mp.setattr(data, "TICKERS", data.TICKERS[:-1])  # другой состав пула — промах
        assert S.key(CTX, "T20v10_5", "BBB", 5, 2018, cells) != k["T20v10_5"]
    assert S.key({**CTX, "matrix": "m2"}, "T20v10_5", "BBB", 5, 2018, cells) != k["T20v10_5"] and S.key({**CTX, "code": "c2"}, "T20v10_5", "BBB", 5, 2018, cells) != k["T20v10_5"]
    assert S.key({**CTX, "grid": "g2"}, "T20v10_5", "BBB", 5, 2018, cells) != k["T20v10_5"]


def test_multi_key_follows_source_curves_of_all_past_anchors(registered, tmp_path):
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    ready(cells, "T20v100_5", 5, [2017, 2018])
    k = S.key(CTX, "T12_20v100", "BBB", 5, 2018, cells)
    assert k and S.key(CTX, "T12_20v100", "BBB", 5, 2018, cells) == k
    ready(cells, "T20v100_5", 5, [2017], key="новая кривая")  # изменилась кривая одного из прошлых якорей — промах общего выбора
    assert S.key(CTX, "T12_20v100", "BBB", 5, 2018, cells) != k and S.code_sha() == S.code_sha()


def test_tasks_group_for_omega_1_per_ticker_for_omega_01_only_h5_h22():
    for st, n_per in (("T20v100_5", 1), ("T12_20v100", 1), ("T20v10_5", 17), ("T12_20v10", 17)):
        tasks = R.order(st, consts.ANCHORS)
        assert len(tasks) == n_per * len(consts.ANCHORS) * 2 and {t[2] for t in tasks} == {5, 22} and len(set(tasks)) == len(tasks)
        assert (n_per == 1) == all(t[1] is None for t in tasks) and sum(len(R.outs_of(t)) for t in tasks) == 17 * 9 * 2  # 306 ячеек в каждой ступени
    first = R.order("T20v10_5", R.DEV)
    assert [t[3] for t in first] == sorted(t[3] for t in first) and R.DEV == [2017, 2018, 2019, 2020, 2021] and R.REST == [2022, 2023, 2024, 2025]


def test_only_m17_rows_and_merge_keeps_other_stages():
    res = [("T12_20v100", 5, "exp", "M17", 0.5), ("T12_20v100", 5, "exp", "D1", 0.1), ("T12_20v100", 22, "T2c30", "M17_2019", 0.9), ("T12_20v100", 22, "T2c30", "M17", 0.6),
           ("T12_20v100", 22, "T2c30", "god_2020", 1.3)]
    new = st20_ocenka.rows_m17(res)
    assert new == [("T12_20v100", 5, "exp", 0.5), ("T12_20v100", 22, "T2c30", 0.6)]  # ни 2019, ни годы в файл не попадают
    old = [("T20v10_5", 5, "exp", 0.7), ("T12_20v100", 5, "exp", 0.9)]
    assert st20_ocenka.merged(old, new) == [("T12_20v100", 5, "exp", 0.5), ("T12_20v100", 22, "T2c30", 0.6), ("T20v10_5", 5, "exp", 0.7)]
    assert st20_ocenka.OUT.name == "OCENKA_dev_L6.csv" and st20_ocenka.OUT.parent.name == "krug_7"
