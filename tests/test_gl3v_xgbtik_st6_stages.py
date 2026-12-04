"""xgbtik st6: загрузка кривых якорей 2017…Y, источник кривых Т11, входы Т11 по total_gain якоря Y−1, k, дыры во входах; мутанты.

Мутанты (копии пакета; фрагмент не найден — тест падает): читается кривая якоря Y+1 (будущее); кривые Т11 берутся из T5a (не свои); отбор по моделям
якоря Y вместо Y−1; k подменён (8 ↔ 12).
"""
from __future__ import annotations

import json

import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, st6_pick, st6_stages as S, store

TK = list(data.TICKERS)
ALL = list(consts.OWN_NAMES) + ["ext_a"]
OWN = list(consts.OWN_NAMES)


def curve(a, b):
    return [[0, 2, a], [1, 2, b]]


def write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body))


def setup_t5a(root, by_year):
    """T5a h5: по якорям — кривая (A, B) всех 17 бумаг; n_val = 50 + якорь % 7."""
    for y, (a, b) in by_year.items():
        for t in TK:
            write(store.paths("T5a", t, 5, y, root)[1], {"stage": "T5a", "ticker": t, "h": 5, "year": y, "point": 0, "params": H.GRID[0],
                                                          "qlike_val": curve(a, b), "n_val": 50 + y % 7, "key": f"k{y}{t}"})


def setup_krivye(root, stage, by_year):
    for y, (a, b) in by_year.items():
        for t in TK:
            write(S.curve_path(stage, t, 5, y, root), {"stage": stage + "_kriv", "ticker": t, "h": 5, "year": y, "qlike_val": curve(a, b),
                                                        "n_val": 40, "key": f"c{y}{t}"})


def setup_gains(root, by_year):
    for y, gain in by_year.items():
        for t in TK:
            write(S.gain_path(t, 5, y, root), {"gain": gain, "key": f"g{y}{t}"})


T5A = {2017: (1.0, 2.0), 2018: (1.0, 2.0), 2019: (10.0, 1.0)}  # до 2018 лучше точка 0; с 2019 — точка 1


def pick(stage, year, root):
    return st6_pick.pick_multi(S.load_per_year(stage, 5, year, H.GRID, root))[:2]


def test_t12_uses_anchors_up_to_y_only(tmp_path):
    root = tmp_path / "cells"
    setup_t5a(root, T5A)
    per = S.load_per_year("T12_a", 5, 2018, H.GRID, root)
    assert sorted(per) == [2017, 2018] and per[2017]["n_val"] == 17 * (50 + 2017 % 7)
    assert pick("T12_a", 2018, root) == (0, 2)
    assert pick("T12_a", 2019, root) == (1, 2)  # три года: A = 4.0, B = 1.667


def test_t11_own_curves_and_anchor_2017_from_t5a(tmp_path):
    root = tmp_path / "cells"
    setup_t5a(root, {2017: (1.0, 2.0), 2018: (50.0, 1.0)})  # T5a 2018 для Т11 не должна читаться
    setup_krivye(root, "T11_8", {2018: (1.0, 3.0)})
    per = S.load_per_year("T11_8", 5, 2018, H.GRID, root)
    assert per[2017]["curves"]["AFLT"] == curve(1.0, 2.0) and per[2018]["curves"]["AFLT"] == curve(1.0, 3.0)
    assert pick("T11_8", 2018, root) == (0, 2)  # из T5a 2018 выиграла бы точка 1
    with pytest.raises(FileNotFoundError):
        S.load_per_year("T11_8", 5, 2019, H.GRID, root)  # кривой Т11 якоря 2019 нет


def test_digest_none_on_hole_and_changes_with_key(tmp_path):
    root = tmp_path / "cells"
    setup_t5a(root, T5A)
    d = S.curves_digest("T12_a", 5, 2018, root)
    assert d and d == S.curves_digest("T12_a", 5, 2018, root) and S.curves_digest("T12_a", 5, 2019, root) != d
    assert S.curves_digest("T12_a", 5, 2020, root) is None  # якоря 2020 нет
    js = store.paths("T5a", "SBER", 5, 2017, root)[1]
    write(js, {**json.loads(js.read_text()), "key": "other"})
    assert S.curves_digest("T12_a", 5, 2018, root) != d  # подмена ключа входа — иная сводка


def gains_by_year():
    top = lambda names: {c: (100.0 - i if c in names else 1.0) for i, c in enumerate(OWN)}  # noqa: E731
    return {2017: top(OWN[:8]), 2018: top(OWN[-8:])}


def test_t11_columns_from_anchor_y_minus_1(tmp_path):
    root = tmp_path / "cells"
    setup_gains(root, gains_by_year())
    assert S.cols_for("T11_8", 5, 2017, ALL, root) == OWN  # якорь 2017 — все 23 (total_gain не читается)
    assert S.cols_for("T11_8", 5, 2018, ALL, root) == OWN[:8]  # модели якоря 2017
    assert S.cols_for("T11_8", 5, 2019, ALL, root) == OWN[-8:]  # модели якоря 2018
    c12 = S.cols_for("T11_12", 5, 2018, ALL, root)
    assert len(c12) == 12 and c12[:8] == OWN[:8] and "ext_a" not in c12
    assert S.cols_for("T12_a", 5, 2019, ALL, root) == OWN  # Т12 — всегда 23 собственных


def test_spec_none_until_inputs_ready(tmp_path):
    root = tmp_path / "cells"
    setup_t5a(root, T5A)
    assert S.spec("T12_a", ALL, 5, 2018, root)["k"] is None
    assert S.spec("T12_a", ALL, 5, 2020, root) is None
    setup_krivye(root, "T11_8", {2018: (1.0, 3.0)})
    assert S.spec("T11_8", ALL, 5, 2018, root) is None  # нет total_gain якоря 2017
    setup_gains(root, gains_by_year())
    sp = S.spec("T11_8", ALL, 5, 2018, root)
    assert sp["cols"] == OWN[:8] and sp["gains_digest"] and sp["curves_digest"]


MUT = {
    "future_anchor": ("st6_stages.py", "for a in range(FIRST, year + 1):\n        curves, n_val = {}, 0",
                      "for a in range(FIRST, year + 2):\n        curves, n_val = {}, 0"),
    "t11_curves_from_t5a": ("st6_stages.py", "if ST6[stage] is None or a == FIRST:", "if True:"),
    "gain_of_model_y": ("st6_stages.py", 'gain_path(t, h, year - 1, root))["gain"]', 'gain_path(t, h, year, root))["gain"]'),
    "k_swapped": ("st6_stages.py", '"T11_8": 8, "T11_12": 12}', '"T11_8": 12, "T11_12": 8}'),
}


def run_mut(tmp_path, name):
    root = tmp_path / "cells"
    setup_t5a(root, {2017: (1.0, 2.0), 2018: (50.0, 1.0)} if name == "t11_curves_from_t5a" else T5A)
    setup_krivye(root, "T11_8", {2018: (1.0, 3.0)})
    setup_gains(root, gains_by_year())
    pkg = H.mutant(tmp_path, *MUT[name])
    return H.mod(pkg, "st6_stages"), H.mod(pkg, "st6_pick"), root


@pytest.mark.parametrize("name", list(MUT))
def test_mutants_caught(tmp_path, name):
    S2, PK, root = run_mut(tmp_path, name)
    try:
        got = {"future_anchor": lambda: PK.pick_multi(S2.load_per_year("T12_a", 5, 2018, H.GRID, root))[:2],
               "t11_curves_from_t5a": lambda: PK.pick_multi(S2.load_per_year("T11_8", 5, 2018, H.GRID, root))[:2],
               "gain_of_model_y": lambda: S2.cols_for("T11_8", 5, 2018, ALL, root),
               "k_swapped": lambda: len(S2.cols_for("T11_8", 5, 2018, ALL, root))}[name]()
    except (AssertionError, FileNotFoundError, ValueError, KeyError):
        return  # мутант упал сам — тоже поймано
    ok = {"future_anchor": (0, 2), "t11_curves_from_t5a": (0, 2), "gain_of_model_y": OWN[:8], "k_swapped": 8}[name]
    assert got != ok, name
