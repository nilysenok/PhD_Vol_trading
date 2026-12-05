"""xgbtik st17 (лист Л3): реестр ступеней, цепочки, сетка сочетаний Т20г, вектор монотонности, ключ кэша (смена любого параметра ступени — промах)."""
from __future__ import annotations

import json

import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, otchet_vybor, st17_stages as S, store
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5

CTX = {"matrix": "m", "code": "c", "cols": T12.COLS, "grid": "g"}


def ready(root, stage, h, years, key="k"):
    for y in years:
        for t in data.TICKERS:
            pq, js = store.paths(stage, t, h, y, root)
            pq.parent.mkdir(parents=True, exist_ok=True)
            pq.write_bytes(b"")
            js.write_text(json.dumps({"key": key}))


def test_registry_chains_hs_and_names(registered):
    S.register()
    assert set(S.ST17) == {"T20g_5", "T12_20g", "T20m_5", "T12_20m", "T12_20ms"}
    assert S.CHAINS == {"g": ("T20g_5", "T12_20g"), "m": ("T20m_5", "T12_20m", "T12_20ms")} and S.ORDER == ("T20g_5", "T12_20g", "T20m_5", "T12_20m", "T12_20ms")
    assert [S.ST17[s]["hs"] for s in S.ORDER] == [(5, 22), (5, 22), (22,), (22,), (22,)]  # Т20м и Т20мс — только h22; h1 нигде нет
    assert all(s in consts.STAGES and not consts.STAGES[s][1] and otchet_vybor.n_inputs(s) == 14 for s in S.ST17) and "T18gp12_5" in consts.STAGES


def test_combos_known_answer_on_real_t5_points():
    from models_v2.gl3v.xgbtik import grid
    t5 = grid.read_setka(SETKA_T5)
    cmb = S.combos(t5)
    assert len(cmb) == 16 and (S.POINTS, S.GAMMAS) == ((32, 9, 24, 3), (0.0, 2.0, 5.0, 10.0))
    assert [(c[1], c[0]["gamma"]) for c in cmb[:5]] == [(32, 0.0), (32, 2.0), (32, 5.0), (32, 10.0), (9, 0.0)]  # номер = 4·точка + gamma
    assert all({k: v for k, v in c[0].items() if k != "gamma"} == t5[c[1]] and c[0]["max_depth"] == 3 for c in cmb)  # глубина 3 у всех четырёх точек
    assert S.grid_of("T12_20g", t5) == S.grid_of("T20g_5", t5) == [c[0] for c in cmb] and S.grid_of("T20m_5", t5) == t5 == S.grid_of("T12_20m", t5)


def test_mono_vector_marks_level_features_only():
    assert S.mono_vec(["rv_w", "jump", "rv", "w0", "m0", "volume", "rv_d", "rkurt", "bv", "rv_q", "rv_2w", "rv_m"]) == (1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1)
    assert S.mono_vec(["jump", "close"]) == (0, 0) and S.LEVEL == ("rv", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "bv", "w0", "m0")


def test_keys_miss_on_any_stage_parameter_and_none_when_input_not_ready(registered, tmp_path, monkeypatch):
    cells = tmp_path / "cells"
    assert S.key(CTX, "T20g_5", "BBB", 5, 2018, cells) is None  # total_gain якоря 2017 не готовы
    T.write_gains(cells, 5, [2017])
    assert S.key(CTX, "T12_20g", "BBB", 5, 2017, cells) is None and S.key(CTX, "T20g_5", "BBB", 5, 2017, cells) is None  # нет ячеек T18gp12_5 (gamma = 0)
    ready(cells, "T18gp12_5", 5, [2017, 2018])
    k = {s: S.key(CTX, s, "BBB", 5, 2018, cells) for s in ("T20g_5", "T20m_5")}
    assert k["T20g_5"] and k["T20m_5"] and k["T20g_5"] != k["T20m_5"] and S.key(CTX, "T12_20g", "BBB", 5, 2018, cells) is None
    for name, new in (("GAMMAS", (0.0, 2.0, 5.0, 11.0)), ("POINTS", (32, 9, 24, 4)), ("NS", (500, 750)), ("LEVEL", ("rv",))):
        with monkeypatch.context() as mp:
            mp.setattr(S, name, new)
            moved = S.key(CTX, "T20g_5", "BBB", 5, 2018, cells), S.key(CTX, "T20m_5", "BBB", 5, 2018, cells)
        assert moved[0] != k["T20g_5"] or name == "LEVEL", name  # LEVEL на Т20г не влияет (монотонности нет), на Т20м — влияет
        assert (moved[1] != k["T20m_5"]) == (name in ("NS", "LEVEL")), name
    ready(cells, "T18gp12_5", 5, [2018], key="другой")  # другая ячейка gamma = 0 (переиспользуемая кривая) — промах
    assert S.key(CTX, "T20g_5", "BBB", 5, 2018, cells) != k["T20g_5"] and S.key(CTX, "T20m_5", "BBB", 5, 2018, cells) == k["T20m_5"]
    assert S.key({**CTX, "matrix": "m2"}, "T20m_5", "BBB", 5, 2018, cells) != k["T20m_5"] and S.key({**CTX, "code": "c2"}, "T20m_5", "BBB", 5, 2018, cells) != k["T20m_5"]


def test_multi_and_ms_keys_follow_sources(registered, tmp_path):
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    T.write_gains(cells, 22, [2017])
    ready(cells, "T20g_5", 5, [2017, 2018])
    k = S.key(CTX, "T12_20g", "BBB", 5, 2018, cells)
    assert k and S.key(CTX, "T12_20g", "BBB", 5, 2018, cells) == k
    ready(cells, "T20g_5", 5, [2017], key="новая кривая")  # изменилась кривая одного из прошлых якорей — промах общего выбора
    assert S.key(CTX, "T12_20g", "BBB", 5, 2018, cells) != k
    assert S.key(CTX, "T12_20ms", "BBB", 22, 2018, cells) is None  # нет ни одной из двух частей ансамбля
    ready(cells, "T12_18gp12", 22, [2018])
    assert S.key(CTX, "T12_20ms", "BBB", 22, 2018, cells) is None  # нет второй
    ready(cells, "T12_20m", 22, [2018])
    km = S.key(CTX, "T12_20ms", "BBB", 22, 2018, cells)
    ready(cells, "T12_20m", 22, [2018], key="иная")
    assert km and S.key(CTX, "T12_20ms", "BBB", 22, 2018, cells) != km
    assert S.code_sha() == S.code_sha() and len(H.GRID) == 2
