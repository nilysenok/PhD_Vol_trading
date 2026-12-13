"""W6-Q, мутации проверяющего (MQ1…MQ17 из `docs/otchety/harj_struct/W6/Q/RISKS.md`): каждая падает на проверке `a_*` из `test_s18_wq_ver.py`; честный код проходит там же.
Подмены — monkeypatch (восстанавливаются, классы № 43/52/110) или копии структур в памяти; дерево, ADMIT.json и ADMIT.lock не правятся; допуск — только на tmp_path и seeds 60000+.
Ловятся только AssertionError / SystemExit (случайная ошибка мутанта — не засчёт). Не покрыто: MQ18–MQ22 (кода оценки/отчёта нет); эквивалентные на данных — см. конец файла."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import test_s18_wq_ver as V
from test_s18_wq_ver import CH, QD, QM, QW

CAUGHT = (AssertionError, SystemExit)


def mp(fn, *a, **k):
    with pytest.raises(CAUGHT) as ei:
        fn(*a, **k)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


def _lam(f):
    orig = QM.lam_vec
    return lambda lL, lQ, p: f(orig(lL, lQ, p), lL, lQ, p)


MUT_LAM = {
    "MQ6a_svobodnyj_chlen_shtrafuetsya": lambda v, lL, lQ, p: np.r_[lL, v[1:]],
    "MQ6b_odin_lambda_na_vse": lambda v, lL, lQ, p: np.r_[0.0, np.full(p - 1, lL)],
    "MQ6c_lambda_sdvinuta_na_odin": lambda v, lL, lQ, p: np.r_[0.0, 0.0, v[1:-1]],
    "MQ6d_lambdy_pereputany": lambda v, lL, lQ, p: np.r_[0.0, np.full(3, lQ), np.full(p - 4, lL)] if p == 7 else v,
}


@pytest.mark.parametrize("k", list(MUT_LAM), ids=list(MUT_LAM))
def test_mq6_lam_vec(monkeypatch, k):
    monkeypatch.setattr(QM, "lam_vec", _lam(MUT_LAM[k]))
    mp(V.a_penalty)


def test_mq6e_gradient_penalty_without_factor_2(monkeypatch):
    orig = QM.fit_point
    monkeypatch.setattr(QM, "fit_point", lambda X, U, lam: orig(X, U, 0.5 * lam))
    mp(V.a_penalty)


def test_mq6f_q2_penalty_without_factor_2(monkeypatch):
    orig = QM.fit_ln
    monkeypatch.setattr(QM, "fit_ln", lambda X, e, lam: orig(X, e, 0.5 * lam))
    mp(V.a_penalty)


def test_mq9a_q2_with_sigma_multiplier_in_wq2(monkeypatch):
    orig = QM.fit_ln
    monkeypatch.setattr(QM, "fit_ln", lambda X, e, lam: orig(X, e, lam * np.var(e)))
    mp(V.a_penalty)
    mp(V.a_ref, "null")


def test_mq9b_q2_calls_point_fit(monkeypatch):
    monkeypatch.setattr(QM, "fit_ln", lambda X, e, lam: QM.fit_point(X, np.exp(e), lam))
    mp(V.a_ref, "null")


def test_mq9c_p2_path_wrong_penalty(monkeypatch):
    orig = QM.fit_ln_sigma
    monkeypatch.setattr(QM, "fit_ln_sigma", lambda X, e, lam0: orig(X, e, 2 * lam0))
    mp(V.a_sigma_path)


def _design_rsd(XT, XR, quad):
    QT, QR = XT[:, 1:] ** 2, XR[:, 1:] ** 2
    sd = QR.std(axis=0, ddof=1)
    return np.hstack([XT, QT / sd]), np.hstack([XR, QR / sd])


def _design_unscaled(XT, XR, quad):
    return np.hstack([XT, XT[:, 1:] ** 2]), np.hstack([XR, XR[:, 1:] ** 2])


def _design_sd_all(XT, XR, quad):
    A = np.vstack([XT[:, 1:] ** 2, XR[:, 1:] ** 2])
    sd = A.std(axis=0, ddof=1)
    return np.hstack([XT, XT[:, 1:] ** 2 / sd]), np.hstack([XR, XR[:, 1:] ** 2 / sd])


@pytest.mark.parametrize("des", [_design_rsd, _design_unscaled, _design_sd_all], ids=["MQ7a_sd_po_R", "MQ7b_bez_masshtaba", "MQ7c_sd_po_T_i_R"])
def test_mq7_design(monkeypatch, des):
    monkeypatch.setattr(QW.W, "design", des)
    mp(V.a_design)


def _k_no_h(hT, UT, hR):
    return np.log(np.mean(UT)) + np.clip(hR, hT.min(), hT.max()), 0.0, 0


def _k_pool_clip(hT, UT, hR):
    k = float(np.log(np.mean(UT * np.exp(-hT))))
    return k + 0.5 * hR, k, 0


@pytest.mark.parametrize("cal", [_k_no_h, _k_pool_clip], ids=["MQ10a_kT_bez_formy", "MQ10b_forma_poloviny"])
def test_mq10_calibrate(monkeypatch, cal):
    monkeypatch.setattr(QW.M, "calibrate", cal)
    mp(V.a_ref, "quad")


def test_mq8a_infinity_as_1e3(monkeypatch):
    monkeypatch.setattr(QM, "lam_vec", _lam(lambda v, lL, lQ, p: np.minimum(v, 1e3)))
    mp(V.a_nest)


def test_mq8b_p1s_embedding_penalty_x2(monkeypatch):
    monkeypatch.setitem(QW.CHK, "p1s", dict(QW.CHK["p1s"], lam=(2e-3, 2e-3)))
    mp(V.a_nest)


def test_mq8c_q1l_not_k1a_path(monkeypatch):
    monkeypatch.setitem(QW.VARS, "wq1l", dict(QW.VARS["wq1l"], z="shift"))
    mp(V.a_nest)


def test_mq2a_standardisation_whole_sample(monkeypatch):
    hold, orig_walk = {}, QW.walk

    def walk2(Dd, var, pool=None):                      # мутант видит состояние всей выборки того мира, что считается
        Z = Dd["Z"]["main"][~Dd["masks"]["main"]]
        hold["mu"], hold["sd"] = Z.mean(0), Z.std(0, ddof=1)
        return orig_walk(Dd, var, pool)

    def std_all(ZT, ZR):
        f = lambda A: np.hstack([np.ones((len(A), 1)), np.clip((A - hold["mu"]) / hold["sd"], -4, 4)])  # noqa: E731
        return f(ZT), f(ZR)
    monkeypatch.setattr(QW, "walk", walk2)
    monkeypatch.setattr(QW.M, "std", std_all)
    mp(V.a_pit)


def test_mq2b_pool_with_closed_plus_one(monkeypatch):
    orig = QW.RL.pool_of
    monkeypatch.setattr(QW.RL, "pool_of", lambda k, c, x, a: np.append(orig(k, c, x, a), a))
    mp(V.a_pit)


def test_mq2c_pool_with_future_rows(monkeypatch):
    orig = QW.RL.pool_of
    monkeypatch.setattr(QW.RL, "pool_of", lambda k, c, x, a: np.arange(0, min(a + 30, len(x["d"]))))
    mp(V.a_pit)


def _shift_mut(kind):
    d = V.D()
    pos = d["pos"]
    src = {"251": pos - 251, "253": pos - 253, "nol": pos.copy(), "roll": np.roll(pos, 252) - 0}[kind]
    return dict(d, src=src)


@pytest.mark.parametrize("kind", ["251", "253", "nol", "roll"], ids=["MQ16a_sdvig_251", "MQ16b_sdvig_253", "MQ16c_sdvig_0", "MQ16d_np_roll"])
def test_mq16_shift(kind):
    mp(V.a_shift, _shift_mut(kind))


def test_mq16e_q1e_other_lambda(monkeypatch):
    monkeypatch.setitem(QW.VARS, "wq1e", dict(QW.VARS["wq1e"], lam=(1e-3, 0.5)))
    mp(V.a_shift)


def test_mq16f_q1e_state_main(monkeypatch):
    monkeypatch.setitem(QW.VARS, "wq1e", dict(QW.VARS["wq1e"], z="main"))
    mp(V.a_shift)


def test_mq5a_nullification_lambda_q_huge(monkeypatch):
    monkeypatch.setitem(QW.VARS, "wq1", dict(QW.VARS["wq1"], lam=(0.25, 1e10)))
    monkeypatch.setitem(QW.VARS, "wq2", dict(QW.VARS["wq2"], lam=(0.25, 1e10)))
    mp(V.a_nz)


def test_mq5b_nullification_h_zero(monkeypatch):
    monkeypatch.setattr(QM, "fit_point", lambda X, U, lam: np.r_[np.log(np.mean(U)), np.zeros(X.shape[1] - 1)])
    mp(V.a_nz)


@pytest.mark.parametrize("name,val", [("B8_MAX", 0.60), ("NZ_MIN", 0.20), ("N_B8", 3), ("TOL_PREV", 1e-3), ("TOL_BIG", 1e-6)])
def test_mq11_mq13_constants(monkeypatch, name, val):
    monkeypatch.setattr(CH, name, val)
    mp(V.a_consts)


@pytest.mark.parametrize("name,val", [("LAM_L", 0.1), ("LAM_Q", 1.0)])
def test_mq3_rule_constants(monkeypatch, name, val):
    monkeypatch.setattr(QM, name, val)
    mp(V.a_consts)


@pytest.mark.parametrize("key,rng", [("null", range(7000, 7050)), ("null", range(1000, 1050)), ("quad", range(52100, 52118))], ids=["MQ4a_seeds_fiksatsii_1", "MQ4b_seeds_diagnostiki", "MQ4c_19_realizatsij"])
def test_mq4_seeds(monkeypatch, key, rng):
    monkeypatch.setitem(CH.CFG, "admit", dict(CH.CFG["admit"], **{key: tuple(rng)}))
    mp(V.a_consts)


def _admit_lock_after(cfg, out, lock):
    if out.exists() or lock.exists():
        raise SystemExit("отказ")
    CH._pre()
    lock.write_text("x", encoding="utf-8")


def _admit_only_out(cfg, out, lock):
    if out.exists():
        raise SystemExit("отказ")
    lock.write_text("x", encoding="utf-8")
    CH._pre()


def _admit_unlock_wrapper(cfg, out, lock):
    try:
        CH.admit(cfg, out, lock)
    finally:
        if lock.exists():
            lock.unlink()


def _admit_overwrites(cfg, out, lock):
    if lock.exists():
        raise SystemExit("отказ")
    lock.write_text("x", encoding="utf-8")
    CH._pre()


@pytest.mark.parametrize("fn", [_admit_lock_after, _admit_only_out, _admit_unlock_wrapper, _admit_overwrites], ids=["MQ12a_zamok_posle_raschyota", "MQ12b_zamok_ne_proveryaetsya", "MQ12c_zamok_snimaetsya", "MQ12d_rezultat_pereschityvaetsya"])
def test_mq12_admit(fn, tmp_path):
    mp(V.a_admit, fn, tmp_path)


def test_mq12e_real_admit_json_never_target(tmp_path):
    rec = json.loads((QD / "ADMIT.json").read_text(encoding="utf-8"))
    bad = copy.deepcopy(rec)
    bad["sha256"]["files"]["models_v2/s18/wq_walk.py"] = "0" * 64
    mp(V.a_frozen, bad)
    bad2 = copy.deepcopy(rec)
    bad2["admitted"] = False
    mp(V.a_frozen, bad2)
    bad3 = copy.deepcopy(rec)
    k = next(iter(bad3["sha256"]["closure"]))
    bad3["sha256"]["closure"][k] = "1" * 64
    mp(V.a_frozen, bad3)


def _reg_variants():
    reg = json.loads((QD / "REG.json").read_text(encoding="utf-8"))
    out = {}
    for i, r in enumerate(reg["rows"]):
        for key in ("params", "formula", "name"):
            m = copy.deepcopy(reg)
            m["rows"][i][key] += " "
            out["%s_%s_izmenen" % (r["id"], key)] = m
    m = copy.deepcopy(reg)
    m["rows"][0]["extra"] = 1
    out["lishnee_pole"] = m
    for i, r in enumerate(reg["rows"]):
        m = copy.deepcopy(reg)
        m["rows"][i]["role"] = "main" if r["role"] != "main" else "ctrl"
        out["%s_drugaya_rol" % r["id"]] = m
    m = copy.deepcopy(reg)
    m["rows"][1]["vs"] = m["rows"][1]["vs"][:-1]
    out["vs_ukorochen"] = m
    m = copy.deepcopy(reg)
    m["card_sha256"] = "0" * 64
    out["card_sha"] = m
    return out


@pytest.mark.parametrize("k", list(_reg_variants()), ids=list(_reg_variants()))
def test_reg_marking_mutants(k):
    mp(V.a_reg_marking, _reg_variants()[k])


def test_mq27_registry_mutants():
    card = (QD / "CARD.md").read_bytes()
    reg = json.loads((QD / "REG.json").read_text(encoding="utf-8"))
    mp(V.a_reg, card + b" ", reg)
    five = copy.deepcopy(reg)
    five["rows"].append(dict(five["rows"][0], id="W6-Q9"))
    mp(V.a_reg, card, five)
    nonote = dict(reg, note="Регистрация.")
    mp(V.a_reg, card, nonote)
    swapped = copy.deepcopy(reg)
    swapped["rows"][0]["id"] = "W5-P1"
    mp(V.a_reg, card, swapped)


def test_mq22_isolation_mutant_source():
    src = (V.ROOT / "models_v2/s18/wq_model.py").read_text(encoding="utf-8")
    mp(V.a_isolation, src + "\nimport pandas as pd\n")
    mp(V.a_isolation, src + "\nfrom models_v2.s18 import wf_data\n")


# Эквивалентные на данных (мутант не меняет результат — тест не может его поймать, раскрыто): снятие обрезки h диапазоном T (в нуле и квадратичном мирах обрезка не срабатывает или ≲ 1e-8).
