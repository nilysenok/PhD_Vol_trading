"""W12-AG `wag-pos-fix-1`, тестировщик, условия владельца (3), (4), (5): база F_e, выпуск F_AG и оракул F* — на одних датах, одном Y, одном коде слоёв; ḡ на конечном F; формула доли и ключ настройки.
Известные ответы: ряды = независимый `cm_layers.layers`; на реальной RV кадр мира ≡ S-RCK (F, π, lnF0, pi0) побитно; доля 0,5 при q̄_e 0,25, q̄_AG 0,23, ḡ ключа 0,04 (по повтору было бы 0,2667, по проверочному набору 0,2857).
Быстрые — без прохода AG (`fake_rep`: ΔH — известный вектор); с реальным проходом — под `WAG_FIX_SLOW=1` (≈ 1–2 мин). Seeds 98000/98001; проверочный и настроечный наборы не вызываются."""
import json

import numpy as np
import pytest

import test_s18_wag_fix_chk as C1
import test_s18_wag_fix_chk2 as C2
import test_s18_wag_fix_common as H

slow = pytest.mark.skipif(not H.SLOW, reason="WAG_FIX_SLOW=1")


@pytest.fixture(scope="module")
def w():
    return H.real()


def test_wrapper_level_equals_layers_of_y_cr_bitwise_on_synthetic_y(w):
    C1.chk_level_eq(w)


def test_wrapper_is_identity_on_real_rv_equals_s_rck_bitwise(w):
    C1.chk_nest(w)


def test_series_equal_independent_layers_one_y_one_code_same_active_dates(w):
    C1.chk_series(w, H.fake_rep())


def test_series_use_one_layers_code(w):
    from models_v2.s18 import cm_layers as CL
    from models_v2.s18 import wag_walk as W
    assert w.CL.layers is CL.layers and W.CL.layers is CL.layers


def test_qlike_and_g_bar_on_final_f_not_on_f_fr(w):
    rep = H.fake_rep()
    C1.chk_q(w, rep)
    q = w.q_rep(rep)
    assert abs(q["q"]["F_fr"] - q["q"]["F_AG"]) > 1e-9 and abs(q["q"]["F_e"] - q["q"]["F_fr"]) > 1e-9
    assert q["act_eq"] is True and q["fin"] is True and q["n_act"] == 1549


def test_active_dates_start_2020_08_03_1549(w):
    a = np.asarray(H.frame0()["d"] >= w.ACT0)
    assert str(w.ACT0.date()) == "2020-08-03" and int(a.sum()) == 1549


def test_known_answer_share_denominator_from_tune_key_not_per_repeat(w):
    C2.chk_share(w)


def test_lower90_known_answer_and_sign_of_go_rule(w):
    C2.chk_lower90(w)


def test_seed_sets_declared_and_gaps_refused(w):
    C2.chk_seed_sets(w)


def test_admit_pos_block_passes_tune_g_bar_to_share_not_per_repeat(w, monkeypatch):
    """`_pos` допуска: доля — по ḡ, переданному из ключа (0,04), а не по повтору/проверочному набору; q-повторы подменены известными числами, прогонов нет."""
    K = H.real_chk()
    qs = iter([C2.fake_q(0.20, 0.19, 0.15), C2.fake_q(0.30, 0.27, 0.21)])
    monkeypatch.setattr(K.F, "run_rep", lambda world, seed, vars_=("ag1",): None)
    monkeypatch.setattr(K.F, "q_rep", lambda rep: next(qs))
    bad, r = K._pos(dict(pos=(98150, 98151), mech=0), 0.04)
    assert abs(r["share"] - 0.5) <= 1e-12 and r["g_bar_tune"] == 0.04 and abs(r["g_bar_valid"] - 0.07) <= 1e-12 and bad == []


def test_e_of_known_answer_zero_for_oracle_and_positive_otherwise(w):
    f = np.array([1.0, 2.0, 3.0, 4.0])
    act = np.array([False, True, True, True])
    assert w.e_of(f, f, act) == 0.0
    assert w.e_of(f, f * 1.1, act) > 0
    assert abs(w.e_of(f, f * 2.0, act) - (0.5 - np.log(0.5) - 1.0)) <= 1e-12


def test_spec_file_equals_declared_spec_and_fixed_parameters(w):
    from models_v2.s18 import wag_syn as SY
    sp = json.loads((H.ROOT / "docs/otchety/harj_struct/W12/AG/FIX/SPEC.json").read_text(encoding="utf-8"))
    assert sp == json.loads(json.dumps(w.SPEC, ensure_ascii=False))
    assert (w.NZ_MIN, SY.S0, SY.C_POS) == (0.40, 0.5, 0.8) and sp["thresholds"]["NZ_MIN"] == 0.40
    assert "TUNE.json" in sp["share"] and "не по повтору" in sp["share"]
    assert sp["g_bar"].startswith("mean_r") and "конечном F" in sp["g_bar"]


def test_tune_key_consistent_with_spec_and_unused_ranges(w):
    p = H.ROOT / "docs/otchety/harj_struct/W12/AG/FIX/TUNE.json"
    if not p.exists():
        pytest.skip("TUNE.json ещё нет")
    t = json.loads(p.read_text(encoding="utf-8"))
    assert t["spec_sha256"] == H.sha(p.parent / "SPEC.json")
    assert t["g_bar"] > 0 and t["g_lower90"] > 0 and t["go"] is True
    assert 10 <= t["R_pos"] <= 100
    assert all(98300 <= r["seed"] <= 98399 for r in t["per_seed"])
    assert t["valid"]["pos"][0] == 98500 and t["valid"]["pos"][1] == 98500 + t["R_pos"] - 1


@slow
def test_real_walk_series_and_g_bar_equal_independent():
    rep = H.honest_rep()
    C1.chk_series(H.real(), rep)
    C1.chk_q(H.real(), rep)


@slow
def test_g_only_equals_q_rep_and_independent_on_final_f(w):
    C1.chk_gonly(w)
    go, rep = w.g_only("pos", H.SEED), H.honest_rep()
    assert w.g_rep(go) == w.g_rep(w.q_rep(rep))
