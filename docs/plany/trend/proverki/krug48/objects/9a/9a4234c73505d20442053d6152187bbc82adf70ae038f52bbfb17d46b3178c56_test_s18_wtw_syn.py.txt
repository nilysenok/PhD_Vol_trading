"""W15-TW, тестировщик: `wtw_syn` — условия допуска (A-B8, A-B8w, A-NZ, A-SH, A-WIN), справочные ряды и миры, доля оракула, сборка `syn`. Ряды подменены детерминированной заглушкой `run_all`
(F = W9·exp(s·g_oracle), s — масштаб по ряду; для нуля — константы), потери — настоящие (`wk_syn.qlike`) или управляемые (`_q`). Мутанты — копии модуля в tmp_path.
Seeds 85905…85909 (нуль, эффект), 85910, 85911 (доля оракула). Допуск 95900…95999 не вызывается."""
from __future__ import annotations

import numpy as np
import pytest

import s18_wtw_helpers as H
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wtw_syn as S0
from models_v2.s18 import wtw_walk as BW

guard = H.guard
CAUGHT = H.CAUGHT
CFG = {"eff": (85910, 85911), "stat": (85910, 85911), "flip": (85910, 85911)}


def _null_run(S, mp, pcts, other=(0.0, 0.0)):
    n = 8
    D, it = {"F0": np.ones(n)}, iter(range(len(pcts)))

    def run_all(Ds, pool=None, th_of=None, k_s=None):
        i = next(it)
        o = {s: np.full(n, 1 + c / 100.0) for s, c in (("TW1", pcts[i]), ("TWs", other[0]), ("long", other[1]))}
        o["act"] = np.ones(n, bool)
        return o
    mp.setattr(S, "run_all", run_all)
    mp.setattr(S, "_q", lambda D, F, a: float(F[0]))
    res = {}
    return S._null({"null": tuple(range(85905, 85915))}, D, res), res


def a_consts(S, mp, tmp):
    assert (S.B8_MAX, S.NZ_MIN, S.SH_MIN, S.SD_MIN, S.N_B8) == (0.50, 0.40, 0.50, 0.25, 5), "пороги условий допуска"
    assert S.SER == ("TW1", "TWs", "long"), "ряды"
    Ds = KS.with_rv(H.world(BW), BW.eff(H.world(BW), 85910, "shift"))
    o = S.run_all(Ds, th_of=lambda X, e, a: np.array([0.37, 0.0]))
    assert all(o[s].tobytes() == Ds["F0"].tobytes() for s in S.SER), "run_all: th_of не передан в проход"
    o = S.run_all(Ds, k_s=10 ** 9)
    assert o["TW1"].tobytes() == o["long"].tobytes() == o["TWs"].tobytes(), "run_all: k_s не передан"
    o = S.run_all(Ds)
    assert o["TW1"].tobytes() == BW.outputs(Ds, *BW.both(Ds))["TW1"].tobytes(), "run_all ≠ outputs(both)"
    H.expect_refuse(lambda: S.run_all(Ds, pool=lambda a: np.append(np.flatnonzero(Ds["tp"] <= Ds["d"][a]), a)), "run_all: пул с парой t⁺ > D не отказан")


def a_null_b8(S, mp, tmp):
    bad, res = _null_run(S, mp, [0.9] * 5 + [0.0] * 5)
    assert any("A-B8 " in b for b in bad) and not any("A-B8w" in b for b in bad), "A-B8: первые 5 > 0,50 не отказаны"
    assert abs(res["null_TW1"]["b8"] - 0.9) < 1e-9 and res["null_TW1"]["b8_seeds"] == list(range(85905, 85910)) and res["null_TW1"]["groups_over"] == 1 and res["null_TW1"]["groups"] == 2, "B8 по первым 5"


def a_null_b8w(S, mp, tmp):
    bad, res = _null_run(S, mp, [0.0] * 5 + [1.2] * 5)
    assert any("A-B8w" in b for b in bad) and not any("A-B8 " in b for b in bad), "A-B8w: среднее по 10 > 0,50 не отказано"
    assert abs(res["null_TW1"]["mean_all"] - 0.6) < 1e-9 and res["null_TW1"]["n_all"] == 10, "mean_all"


def a_null_ref_only(S, mp, tmp):
    assert _null_run(S, mp, [0.1] * 10, (5.0, 5.0))[0] == [], "справочные ряды (TWs, длинное) влияют на допуск"
    bad, res = _null_run(S, mp, [0.1] * 10)
    assert bad == [] and set(res) == {"null_TW1", "null_TWs", "null_long"}, "честный нуль отказан / состав результата"


def a_null_nonfinite(S, mp, tmp):
    n = 8

    def run_all(Ds, pool=None, th_of=None, k_s=None):
        F = np.ones(n)
        F[2] = np.nan
        return dict(TW1=np.ones(n), TWs=F, long=np.ones(n), act=np.ones(n, bool))
    mp.setattr(S, "run_all", run_all)
    mp.setattr(S, "_q", lambda D, F, a: 1.0)
    bad = S._null({"null": (85905, 85906)}, {"F0": np.ones(n)}, {})
    assert any("не конечен" in b for b in bad), "NaN в справочном ряду не замечен"


def _world_run(S, mp, sc, kind="shift", wn="eff"):
    D = H.world(BW)
    go = np.log(BW.oracle(D, kind) / D["F0"])
    mp.setattr(S, "run_all", lambda Ds, pool=None, th_of=None, k_s=None: dict({s: Ds["F0"] * np.exp(sc[s] * go) for s in S.SER}, act=~D["mask"]))
    res = {}
    return S._world(CFG, D, wn, kind, res), res, D, go


def a_world_share(S, mp, tmp):
    bad, res, D, go = _world_run(S, mp, {"TW1": 0.1, "TWs": 1.0, "long": 1.0})
    a = ~D["mask"]
    Q = lambda F: float(np.mean([KS.qlike(Ds["rv"][a], F[a]) for Ds in (KS.with_rv(D, BW.eff(D, sd, "shift")) for sd in CFG["eff"])]))  # noqa: E731
    q0, qo, qv = Q(D["F0"]), Q(D["F0"] * np.exp(go)), Q(D["F0"] * np.exp(0.1 * go))
    assert abs(res["eff_TW1"]["share_oracle"] - (q0 - qv) / (q0 - qo)) < 1e-9, "доля оракула ≠ (q_W9 − q)/(q_W9 − q_orc)"
    assert 0.1 < res["eff_TW1"]["share_oracle"] < 0.4, "стенд: доля между 0,1 и 0,4"
    assert abs(res["eff_TW1"]["vs_W9_pct"] - 100 * (qv / q0 - 1)) < 1e-9 and abs(res["eff_TW1"]["denom_pct"] - 100 * (q0 - qo) / q0) < 1e-9, "к W9 / знаменатель, %"
    assert any("A-NZ" in b for b in bad) and any("A-SH" in b for b in bad) and any("A-WIN" in b for b in bad), "A-NZ / A-SH / A-WIN не отказаны при слабом TW1: %s" % bad
    assert set(res) == {"eff_TW1", "eff_TWs", "eff_long", "eff_win"}, "состав результата мира"


def a_world_sh_only(S, mp, tmp):
    bad, res, _, _ = _world_run(S, mp, {"TW1": 0.28, "TWs": 1.0, "long": 0.1})
    assert len(bad) == 1 and "A-SH" in bad[0], "R²_shape = 0,48 < 0,50 при доле ≥ 0,40: отказ только по A-SH: %s" % bad


def a_world_clean(S, mp, tmp):
    bad, res, _, _ = _world_run(S, mp, {"TW1": 1.0, "TWs": 0.3, "long": 0.5})
    assert bad == [] and res["eff_win"]["n_better"] == 2 and res["eff_win"]["n"] == 2 and res["eff_win"]["mean_dq"] < 0, "полный оракул отказан / A-WIN: TW1 лучше длинного"


def a_win(S, mp, tmp):
    bad, res, _, _ = _world_run(S, mp, {"TW1": 0.5, "TWs": 0.5, "long": 1.0})
    assert len(bad) == 1 and "A-WIN" in bad[0] and res["eff_win"]["mean_dq"] > 0, "TW1 хуже длинного окна: отказ только по A-WIN: %s" % bad
    bad, res, _, _ = _world_run(S, mp, {"TW1": 1.0, "TWs": 1.0, "long": 1.0})
    assert any("A-WIN" in b for b in bad) and abs(res["eff_win"]["mean_dq"]) < 1e-15, "равные ряды: A-WIN требует строго лучше"


def a_ref_worlds(S, mp, tmp):
    for wn, kind in (("stat", "stat"), ("flip", "flip")):
        bad, res, _, _ = _world_run(S, mp, {"TW1": 0.1, "TWs": 0.1, "long": 1.0}, kind, wn)
        assert bad == [] and "%s_win" % wn in res, "справочный мир %s влияет на допуск" % wn


def a_wrong_sign(S, mp, tmp):
    bad, res, _, _ = _world_run(S, mp, {"TW1": -1.0, "TWs": 1.0, "long": 1.0})
    assert any("A-NZ" in b for b in bad) and res["eff_TW1"]["share_oracle"] < 0, "обратный знак поправки не отказан"


def a_syn_wiring(S, mp, tmp):
    calls = []
    mp.setattr(S, "_null", lambda cfg, D, res: calls.append("null") or ["n"])
    mp.setattr(S, "_world", lambda cfg, D, wn, kind, res: calls.append((wn, kind)) or [wn + ":" + kind])
    bad, res = S.syn({}, {})
    assert bad == ["n", "eff:shift", "stat:stat", "flip:flip"] and calls == ["null", ("eff", "shift"), ("stat", "stat"), ("flip", "flip")] and res == {}, "syn: состав миров / порядок: %s" % calls


HONEST = [a_consts, a_null_b8, a_null_b8w, a_null_ref_only, a_null_nonfinite, a_world_share, a_world_sh_only, a_world_clean, a_win, a_ref_worlds, a_wrong_sign, a_syn_wiring]
TH = "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50, 0.40, 0.50, 0.25, 5"
COND = 'cond = wn == "eff" and s == "TW1"'
WIN = 'bad += [] if w["q_TW1"] < w["q_long"] else'
MUT = {
    "S-m01_B8_MAX_150": ([(TH, TH.replace("0.50, 0.40", "1.50, 0.40"))], a_null_b8),
    "S-m02_B8_po_vsem": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], a_null_b8),
    "S-m03_N_B8_10": ([(TH, TH.replace("5", "10"))], a_null_b8),
    "S-m04_B8w_snyat": ([('bad += [] if r["mean_all"] <= B8_MAX else', 'bad += [] if True else')], a_null_b8w),
    "S-m05_uslovie_B8_na_spravochnom_ryade": ([("cond = s == \"TW1\"", "cond = s == \"long\"")], a_null_ref_only),
    "S-m06_finite_ne_proveryaetsya": ([("def _fin(o: dict) -> bool:\n", "def _fin(o: dict) -> bool:\n    return True\n")], a_null_nonfinite),
    "S-m07_NZ_005": ([(TH, TH.replace("0.40", "0.05"))], a_world_share),
    "S-m08_SH_minus": ([(TH, TH.replace("0.50, 0.25", "-1.0, 0.25"))], a_world_sh_only),
    "S-m09_dolya_bez_znamenatelya_orakula": ([("share_oracle=(m0 - mv) / (m0 - mo)", "share_oracle=(m0 - mv) / m0")], a_world_share),
    "S-m10_uslovie_na_dlinnom": ([(COND, 'cond = wn == "eff" and s == "long"')], a_world_share),
    "S-m11_uslovie_v_lyubom_mire": ([(COND, 'cond = s == "TW1"')], a_ref_worlds),
    "S-m12_AWIN_snyat": ([(WIN, "bad += [] if True else")], a_win),
    "S-m13_AWIN_obratnyj_znak": ([(WIN, 'bad += [] if w["q_TW1"] > w["q_long"] else')], a_win),
    "S-m14_AWIN_nestrogo": ([(WIN, 'bad += [] if w["q_TW1"] <= w["q_long"] else')], a_win),
    "S-m15_AWIN_vo_vseh_mirah": ([('    cond = wn == "eff"\n    print("%s [мир %s] TW1 − длинное', '    cond = True\n    print("%s [мир %s] TW1 − длинное')], a_ref_worlds),
    "S-m16_NZ_obratnyj_znak_dolya": ([("r[\"share_oracle\"] >= NZ_MIN and mv < m0", "abs(r[\"share_oracle\"]) >= NZ_MIN")], a_wrong_sign),
    "S-m17_syn_bez_mira_stat": ([(' + _world(cfg, D, "stat", "stat", res)', "")], a_syn_wiring),
    "S-m18_run_all_bez_th_of": ([("BW.both(D, pool, th_of, k_s)", "BW.both(D, pool, None, k_s)")], a_consts),
    "S-m19_run_all_bez_k_s": ([("BW.both(D, pool, th_of, k_s)", "BW.both(D, pool, th_of, None)")], a_consts),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_syn(tmp_path, monkeypatch, c):
    c(S0, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    S = H.mutant(tmp_path, "wtw_syn", [], "ctl")
    for c in HONEST:
        with monkeypatch.context() as mp:
            c(S, mp, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_syn_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    S = H.mutant(tmp_path, "wtw_syn", pairs)
    with pytest.raises(CAUGHT):
        check(S, monkeypatch, tmp_path)
