"""S-B10-IMPL-2 (Ж-260), тестировщик: проход `b10_walk` — API, вложения Н1–Н4, Н6, собственное состояние, PIT, правило выбора, известные ответы, протокол SC, включение, сборка, возобновление, ключ `_part`.
Мутации — `test_s18_b10_walk_mut`. Боевые ряды читаются; на диск пишет только `tmp_path`."""
import pickle

import numpy as np
import pytest

from models_v2.s18 import b10_walk as BW
from models_v2.s18 import b10_walk_m as BWM
from models_v2.s18 import cm_model as CM
import test_s18_b10_walk_h as K
import test_s18_b10_walk_h2 as K2

ASM = ("d", "t_plus", "rv", "cfg8", "C", "pi_base", "pi", "X1", "F", "beta_gap", "refit_date", "refit_B", "active", "lam", "w_1e-1", "w_1e-2", "w_1e-3", "G_1e-1_b1", "G_1e-3_b3", "c", "m", "n_train", "om_0", "om_1", "spread",
       "b_0", "b_1", *CM.NAMES["CK"])


def test_api_vars_ids():
    assert BW.VARS == {"b10": ("joint", "R", "cfg8"), "b10p": ("pi", "R", "cfg8"), "b10f": ("joint", "SC", "cfg8"), "b10c": ("c", "R", "cfg8"), "b10s": ("pi", "R", "rck")}
    assert BW.IDS == {"b10": "S-B10", "b10p": "S-B10P", "b10f": "S-B10F", "b10c": "S-B10C", "b10s": "S-B10S"}


def test_nest_n1_to_n4_and_n6():
    assert K2.nest_problems() == []


@pytest.mark.parametrize("var", ["b10", "b10p", "b10f", "b10s"])
def test_samples_blocks_pool_modes_omega_c_m(var):
    (a, b), parts = K.active_ms(var)[2], K.walk_k(var, 3)
    C, Bd = K.prefix(var, parts, a)
    assert K.structure_problems(var, a, b, C, Bd) == []


def test_rule_known_answer_and_theta_b_zero_when_lambda_zero():
    assert K2.decide_problems("b10") == [] and K2.decide_problems("b10p") == []


@pytest.mark.parametrize("var", ["b10", "b10p", "b10s"])
def test_validation_is_ordinary_qlike_level_f_and_issue_known_answer(var):
    assert K2.gain_problems(var) == []


def test_sc_protocol_short_pool_argmin_tie_larger_lambda():
    assert K2.sc_problems() == []


def test_inclusion_75_months_from_2020_08_03_and_100_for_b10f_from_2018_07_02():
    assert K2.activity_problems() == []


@pytest.mark.parametrize("var", K.VARS5)
def test_assemble_consistency(var):
    assert K.assemble_problems(var, K.walk_k(var, 3)) == []


def test_assemble_columns_and_restarts():
    parts = K.walk_k("b10", 3)
    df = BW.assemble("b10", parts)
    assert len(df) == 2198 and all(c in df.columns for c in ASM) and df["F"].notna().all()
    assert "val_1e-4" in BW.assemble("b10f", K.walk_k("b10f", 2)).columns
    rs = BW.restarts_of("b10", parts)
    n_fit = sum(1 for _, _, r in parts if r["active"] and r["lam"] > 0)
    assert len(rs) == 5 * n_fit and set(rs["r"]) == {0, 1, 2, 3, 4} and {"var", "refit_B", "L", "b_0", "b_1"} <= set(rs.columns)
    for a, _, r in parts:
        if r["active"] and r["lam"] > 0:
            rr = [x for x in r["runs"]]
            assert len(rr) == 5 and r["spread"] == pytest.approx(max(x[1] for x in rr) - min(x[1] for x in rr), abs=1e-15)
            best = min(rr, key=lambda t: (t[1], t[0]))
            assert np.array_equal(np.concatenate([best[2], best[3]])[-2:], r["b"])
    assert BW.walk("b10c", positions={K.active_ms("b10c")[0][0]})[-1][2]["runs"] == []


def test_resume_work_dir_and_force_zero_months(tmp_path):
    a = K.active_ms("b10p")[0][0]
    first = BW.walk("b10p", positions={a}, work=tmp_path)
    assert (tmp_path / ("m%03d.pkl" % a)).exists() and pickle.loads((tmp_path / ("m%03d.pkl" % a)).read_bytes())["lam"] == first[0][2]["lam"]
    boom = lambda *x, **k: (_ for _ in ()).throw(AssertionError("пересчёт месяца из work"))
    with K.patched(BW, fit_at=boom):
        again = BW.walk("b10p", positions={a}, work=tmp_path)
    assert K.eq(again[0][2]["b"], first[0][2]["b"]) and K.eq(again[0][2]["C"], first[0][2]["C"])
    z = BW.walk("b10", positions={a}, force_zero=True)[0][2]
    assert z["active"] and z["lam"] == 0.0 and not z["theta"].any() and not z["b"].any() and K.eq(z["C"], BW.c0_of("b10", K.cx())[a: z["C"].shape[0] + a]) and z["runs"] == []


def test_archive_state_only_for_b10c():
    with pytest.raises(ValueError):
        BW.walk("b10", state="archive")


def test_code_key_covers_all_inputs():
    assert K2.key_problems(BW.code_key) == []


def test_status_reads_part_dir(tmp_path):
    key = BW.code_key()
    d = tmp_path / ("b10_%s" % key)
    d.mkdir()
    for i, act in enumerate((False, True, True)):
        (d / ("m%03d.pkl" % i)).write_bytes(pickle.dumps(dict(active=act)))
    lines = BW.status(tmp_path).splitlines()
    assert lines[0] == "S-B10: месяцев 3 из 106, активных 2" and len(lines) == 5 and "S-B10F: месяцев 0 из 106, активных 0" in lines


def test_zero_res_shape():
    r = BWM.zero_res(np.arange(5), np.ones(3), False)
    assert not r["active"] and r["n_train"] == 5 and not r["b"].any() and r["runs"] == [] and np.isnan(r["lam"])
