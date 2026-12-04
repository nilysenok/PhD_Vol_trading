"""xgbtik st2: сетка Т5 (обе явные точки, диапазоны, sha), входы ступеней (Т7 — ровно 4), ключ кэша новых ступеней, регистрация имён."""
from __future__ import annotations

import csv

import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, grid, store
from models_v2.gl3v.xgbtik import st2_stages as S0

EXPLICIT = [dict(max_depth=3, learning_rate=0.01, subsample=0.7, colsample_bytree=0.5, min_child_weight=50.0, reg_alpha=1.0, reg_lambda=5.0),
            dict(max_depth=6, learning_rate=0.055, subsample=0.8, colsample_bytree=0.65, min_child_weight=27.5, reg_alpha=0.5, reg_lambda=2.5)]
# диапазоны таблицы 2.6, выписаны независимо от кода
LO = dict(max_depth=3, learning_rate=0.01, subsample=0.7, colsample_bytree=0.5, min_child_weight=5, reg_alpha=0.0, reg_lambda=0.0)
HI = dict(max_depth=8, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8, min_child_weight=50, reg_alpha=1.0, reg_lambda=5.0)


def check_t5(pts):
    assert len(pts) == 34
    for e in EXPLICIT:
        assert e in pts[32:]
    assert pts[32:] == EXPLICIT
    for p in pts:
        assert all(LO[k] <= p[k] <= HI[k] for k in LO), p
    assert pts[:32] == grid.lhs_points(32, 2812)
    for k in ("learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda"):  # по точке в каждой из 32 страт
        strata = {min(int((p[k] - LO[k]) / (HI[k] - LO[k]) * 32), 31) for p in pts[:32]}
        assert strata == set(range(32)), k


def test_setka_t5_module_and_file():
    check_t5(S0.lhs_t5())
    check_t5(grid.read_setka(S0.SETKA_T5))
    with open(S0.SETKA_T5, newline="") as f:
        assert len(list(csv.DictReader(f))) == 34


def test_setka_t5_sha_in_vhody():
    with open(consts.VHODY, newline="", encoding="utf-8") as f:
        row = {r["name"]: r for r in csv.DictReader(f)}["SETKA_T5"]
    assert row["sha256"] == store.sha_file(S0.SETKA_T5)


@pytest.mark.parametrize("old,new", [("T5_SEED, T5_LHS = 2812, 32", "T5_SEED, T5_LHS = 2811, 32"),
                                     ("pts = grid.lhs_points(T5_LHS, T5_SEED) + [dict(p) for p in EXPLICIT]", "pts = grid.lhs_points(T5_LHS, T5_SEED)"),
                                     ('"min_child_weight": 50.0,\n             "reg_alpha": 1.0, "reg_lambda": 5.0}', '"min_child_weight": 50.0,\n             "reg_alpha": 1.0, "reg_lambda": 6.0}')])
def test_setka_t5_mutants_caught(tmp_path, old, new):
    mod = H.mod(H.mutant(tmp_path, "st2_stages.py", old, new), "st2_stages")
    with pytest.raises((AssertionError, ValueError)):
        check_t5(mod.lhs_t5())


def test_inputs_of_stages():
    cols = data.feature_cols()
    n = {s: len(S0.cols_of(s, cols)) for s in S0.ST2}
    assert n == {"T7": 4, "T7_6": 4, "T5a": 23, "T6a": 23, "T6_5a": 23, "T6b": 122, "T6v": 234}
    assert S0.cols_of("T7", cols) == ["rv_d", "rv_w", "rv_m", "jump"] == S0.cols_of("T7_6", cols)
    assert S0.cols_of("T6v", cols) == cols and set(S0.cols_of("T5a", cols)) == set(consts.OWN_NAMES)


def test_t7_mutant_five_inputs_caught(tmp_path):
    mod = H.mod(H.mutant(tmp_path, "st2_stages.py", 'HAR = ("rv_d", "rv_w", "rv_m", "jump")', 'HAR = ("rv_d", "rv_w", "rv_m", "jump", "rv")'), "st2_stages")
    assert len(mod.cols_of("T7", data.feature_cols())) == 5  # мутант действительно меняет число входов …
    with pytest.raises(AssertionError):  # … а тест на «ровно 4 названных» его ловит
        assert mod.cols_of("T7", data.feature_cols()) == ["rv_d", "rv_w", "rv_m", "jump"]


def test_tune_stage_uses_only_its_inputs():
    """Ячейка Т7 обучается на 4 входах даже если в панели есть другие собственные признаки."""
    from models_v2.gl3v.xgbtik import st2_cell
    df = H.panel(tickers=("BBB",), seed=3).rename(columns={"f0": "rv_d", "f1": "rv_w", "f2": "rv_m"})
    df["jump"], df["rv"], df["volume"] = df["rv_w"] * 0.1, 1.0, 5.0
    _, meta = st2_cell.tune_cell(df, "T7", "BBB", 5, 2018, list(df.columns), H.GRID, 1, H.TEST_NS)
    assert meta["n_features"] == 4 and meta["stage"] == "T7"


def ctx(**kw):
    return {"matrix": "m", "code": "c", "cols": data.feature_cols(), "grids": {"K8": "g8", "K34": "g34"}, **kw}


def test_key_depends_on_grid_code_and_source(tmp_path):
    k = S0.key(ctx(), "T5a", "SBER", 5, 2018, tmp_path)
    assert k != S0.key(ctx(grids={"K8": "g8", "K34": "gX"}), "T5a", "SBER", 5, 2018, tmp_path)  # sha сетки Т5
    assert k != S0.key(ctx(code="c2"), "T5a", "SBER", 5, 2018, tmp_path)  # sha новых модулей
    assert S0.key(ctx(), "T7", "SBER", 5, 2018, tmp_path) != S0.key(ctx(), "T5a", "SBER", 5, 2018, tmp_path)
    assert S0.key(ctx(), "T6a", "SBER", 5, 2018, tmp_path) != S0.key(ctx(), "T7_6", "SBER", 5, 2018, tmp_path)
    keys = []
    for sber_key in ("a", "b"):  # Т6: ключ зависит от ключей ячеек источника
        for t in data.TICKERS:
            pq, js = store.paths("T3a", t, 5, 2018, tmp_path)
            pq.parent.mkdir(parents=True, exist_ok=True)
            pq.write_bytes(b"")
            js.write_text('{"key": "%s"}' % (sber_key if t == "SBER" else "z"))
        keys.append(S0.key(ctx(), "T6a", "SBER", 5, 2018, tmp_path))
    assert keys[0] != keys[1]
    assert S0.source_digest("T6a", 5, 2019, tmp_path) is None  # источник другого года не готов


def test_register_names():
    S0.register()
    for s, (kind, _, _) in S0.ST2.items():
        assert consts.STAGES[s] == (kind, False, None)
    from models_v2.gl3v.xgbtik import otchet_vybor
    assert otchet_vybor.n_inputs("T7") == 4 and otchet_vybor.n_inputs("T6b") == 122
