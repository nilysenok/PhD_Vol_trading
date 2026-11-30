"""Р7-C12, K12-2: мутанты карточки М11–М14 — критерий (42), составы F5s и HS22s, правило 7 (92) и база шага 8. Синтетика (кадры `tests/gl3v_t4c12_helpers.py`) и реальные манифесты R9 (по PIN, до 2021-12-31).
Мутант = подмена в памяти, проверка обязана упасть на мутанте и пройти на честном пути; ничего не пишется."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c12 import calc12 as CA, kadr12 as K, r9in, ser12 as SE, stat12 as S
from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c9 import stat9 as S9
from tests.gl3v_t4c12_helpers import frame5, frame22

QUIET = lambda *_: None  # noqa: E731


# ---------- М11: критерий (42) ----------
def test_m11_constants_declared():
    assert (S.LOSS_MAX, S.UPPER_MAX, S.B_BOOT, S.LEVEL) == (0.5, 1.0, 2000, 0.9)
    assert (S9.LOSS_MAX, S9.UPPER_MAX) == (0.5, 1.0)


def test_m11_loss_is_against_exact_not_previous_member():
    fr = frame5()
    ser = SE.h5_series(fr)
    m = {k: FN.scores(fr["key"], v, True)["m17"] for k, v in ser.items()}
    s = S.simp(fr["key"], 5, ser["B0"], ser["F5s"])
    assert abs(s["loss_pct"] - 100 * (m["F5s"] / m["B0"] - 1)) < 1e-9                              # потеря — к ТОЧНОЙ (B0), в процентах
    wrong = S.simp(fr["key"], 5, ser["F5s"], ser["B0"])                                             # мутант: база и простая поменялись местами
    assert abs(wrong["loss_pct"] - s["loss_pct"]) > 1e-6 or abs(s["loss_pct"]) < 1e-9


def test_m11_upper_bounds_shape():
    fr = frame5()
    ser = SE.h5_series(fr)
    z = S.simp(fr["key"], 5, ser["B0"], ser["B0"])
    assert z["loss_pct"] == 0.0 and abs(z["upper90_ref"]) < 1e-9 and z["pass"]
    sh = S.simp(fr["key"], 5, ser["B0"], ser["B0"] + 0.3)
    assert sh["upper90_pct"] >= sh["loss_pct"] > 0.5 and sh["upper90_ref"] > 0.5 and not sh["pass"]
    assert S.upper90_m17(fr["key"], 5, ser["B0"] + 0.3, ser["B0"], level=0.5) < sh["upper90_ref"]    # 90 % выше медианы бутстрапа (мутант «50 %» ниже)


# ---------- М12: F5s ----------
def test_m12_f5s_uses_s4_not_r2_and_kl_from_manifest():
    fr = frame5()
    assert np.abs(SE.h5_series(fr)["F5s"] - SE.h5_series(dict(fr, l4=fr["lr2"]))["F5s"]).max() > 1e-3   # замена L: R2 → S4.S1 меняет ряд
    s = r9in.L5S4
    assert (s.sid, s.kl, s.model) == ("T3S4.h5.S1", "KL1", "LightGBM") and r9in.MANIFEST[(5, s.sid)][0] == s.kl
    assert len(s.files["dev"]) == 1 and len(s.files["dev"][0]) == 1                                    # одно зерно (s42): не среднее зёрен
    assert s.kind == "rawcal"                                                                          # КЛ1 применяется по закрытым парам, а не КЛ0 исходного файла


def test_m12_real_s4_s1_matches_card():
    fr = K.frame(5, "dev")
    from models_v2.gl3v.t4c10 import kadr10 as K10
    assert round(K10.m17_of(fr, fr["l4"]), 5) == 0.36849 and round(K10.m17_of(fr, fr["b0"]), 5) == 0.36094
    assert np.abs(SE.h5_series(dict(fr, l4=fr["lr2"]))["F5s"] - fr["b0"]).max() <= 1e-12            # вложение на реальных данных: L[R2] даёт F5c


# ---------- М13: HS22s ----------
def test_m13_hs22s_formula_weights_x_kc_and_kl0():
    fr = frame22()
    ser = SE.h22_series(fr)
    exp = (2.0 * (0.5 * fr["xkc"] + 0.5 * fr["lf3"]) + fr["p5"]) / 3.0
    assert np.abs(ser["HS22s"] - exp).max() < 1e-12                                                    # веса ⅔ / ⅓, X = Kc
    assert np.abs(ser["HS22s"] - ser["HS22r"]).max() > 1e-3                                            # Kc ≠ K3 (замены нет — мутант совпал бы)
    s = r9in.X22KC
    assert (s.sid, s.kl, s.kind) == ("T2S4.Kc", "KL0", "raw") and r9in.MANIFEST[(22, s.sid)][0] == "KL0"
    assert np.abs(ser["HS22ss"] - ser["HS22s"]).max() > 0 and np.abs((ser["HS22ss"] - ser["HS22s"]) - (fr["p5s"] - fr["p5"]) / 3.0).max() < 1e-12


def test_m13_real_kc_matches_card_and_p5_by_date_d():
    fr = K.frame(22, "dev")
    from models_v2.gl3v.t4c10 import kadr10 as K10
    assert round(K10.m17_of(fr, fr["xkc"]), 5) == 0.53489 and round(K10.m17_of(fr, fr["b0"]), 5) == 0.49577
    assert np.abs(SE.h22_series(dict(fr, xkc=fr["xk3"]))["HS22s"] - fr["b0"]).max() <= 1e-12


# ---------- М14: правило 7 (92) ----------
def _worse_but_passing(fr):
    """Сдвиг ln F HS22s на ±0,02: берём тот знак, где М17 хуже B0, но (42) проходит (малая потеря)."""
    for c in (0.02, -0.02, 0.01, -0.01):
        f2 = dict(fr, xkc=fr["xk3"] + c)
        ser = SE.h22_series(f2)
        m0, m1 = (FN.scores(fr["key"], ser[k], True)["m17"] for k in ("B0", "HS22s"))
        if m1 > m0 and S.simp(fr["key"], 22, ser["B0"], ser["HS22s"])["pass"]:
            return f2
    raise AssertionError("не найден пример: хуже, но (42) проходит")


def test_m14_rule7_exact_is_hs22s_only_if_its_m17_is_smaller():
    fr = frame22()
    worse = CA.compute_h22(_worse_but_passing(fr), False, True, False, QUIET)
    assert worse["simp"]["HS22s"]["pass"] and worse["scores"]["HS22s"]["m17"] > worse["scores"]["B0"]["m17"]
    assert worse["exact"] == "B0" and worse["simple"] == "HS22s"                                       # простая — HS22s по (42), точная остаётся HS22 (мутант «при большей» её заменил бы)
    better = CA.compute_h22(dict(fr, xkc=0.5 * fr["xk3"] + 0.5 * np.log(fr["y"])), False, True, False, QUIET)
    assert better["scores"]["HS22s"]["m17"] < better["scores"]["B0"]["m17"] and better["simp"]["HS22s"]["pass"]
    assert better["exact"] == "HS22s" and better["f_name"] == "HS22s"                                  # мутант «не делает при меньшей» остался бы на B0


def test_m14_rule6_h5_same_logic_and_step8_base_is_exact_after_step7():
    fr = frame22()
    f2 = dict(fr, xkc=0.5 * fr["xk3"] + 0.5 * np.log(fr["y"]), p5s=fr["p5"])
    u = CA.compute_h22(f2, True, True, False, QUIET)
    ser = SE.h22_series(f2)
    assert u["exact"] == "HS22s"
    base = S.simp(fr["key"], 22, ser["HS22s"], ser["HS22ss"])                                          # база шага 8 — точная после шага 7 (HS22s)
    assert u["simp"]["HS22ss"]["loss_pct"] == base["loss_pct"]
    assert abs(base["loss_pct"]) < 1e-9 and u["simple"] == "HS22ss"                                    # p5s = p5: HS22ss ≡ HS22s
    b0_base = S.simp(fr["key"], 22, ser["B0"], ser["HS22ss"])
    assert b0_base["loss_pct"] != base["loss_pct"]                                                     # мутант (база B0) дал бы иное число


def test_m14_step8_not_applied_without_f5s():
    fr = frame22()
    u = CA.compute_h22(dict(fr, xkc=fr["xk3"], p5s=fr["p5"]), False, True, False, QUIET)
    assert u["simple"] != "HS22ss" and u["flags"]["step8_applied"] is False
    with pytest.raises(CA.SpecMismatch):
        CA.compute_h22(fr, None, True, False, QUIET)
