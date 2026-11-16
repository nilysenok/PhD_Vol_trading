"""W8-S, условия допуска `ws_chk._null` / `_world` / `syn` (A-B8, A-B8w, A-NZ, A-SH с min sd-отношением, A-F, проводка в `syn`): малый прогон на подставных рядах + мутанты (копии `ws_chk` в tmp_path).
Seeds этого файла (объявлены до запуска, ≥ 66500, не 53000…56999): нуль 66560…66569, перераспределение 66540…66543. Боевые ADMIT.json / ADMIT.lock не трогаются (`admit` не вызывается).
Ряды подставные (`_run` заменён): точная поправка оракула, нулевая поправка (h ≡ 0), нулевая на одной реализации, заданные цены шума; `_world` и `_null` считают на настоящих синтетических RV (`ws_syn.redist`, `wk_syn.null`), реальная RV не используется."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_ws_ver as V
from models_v2.s18 import wk_syn as KS
from test_s18_ws_ver import CH, SS

CAUGHT = (AssertionError, SystemExit, pytest.fail.Exception)
RED = dict(red=tuple(range(66540, 66544)))
NUL = dict(null=tuple(range(66560, 66570)))
PROC = ("ws1n", "ws1c", "ws2n")


def seed(CHm) -> None:
    CHm._C["D"] = KS.with_rv(V.D(), np.full(len(V.D()["F0"]), np.nan))


def fake_run(CHm, mp, mode) -> None:
    """mode(seed_index, lo) -> ln A подставного ряда; реализация = номер вызова // 5 (в `_world` пять рядов на реализацию)."""
    D, k = CHm._D(), [0]
    lo = np.log(SS.oracle(D, 0.0) / D["F0"])

    def run(Ds, var, pool=None):
        i, k[0] = k[0] // 5, k[0] + 1
        la = mode(i, lo)
        return pd.DataFrame(dict(F=D["F0"] * np.exp(la), lnA=la, active=np.ones(len(la), bool), masked=D["mask"]))
    mp.setattr(CHm, "_run", run)


def world_bad(CHm, mp, mode) -> list:
    seed(CHm)
    fake_run(CHm, mp, mode)
    return CHm._world(RED, "red", SS.redist, 0.0, {})


def fake_cost(CHm, mp, f, fin=True) -> None:
    seed(CHm)
    k = [0]
    mp.setattr(CHm, "_run", lambda *a, **kw: None)

    def cost(Ds, df):
        i, k[0] = k[0] // 5, k[0] + 1
        return f(i), fin, None
    mp.setattr(CHm, "_cost", cost)


def null_bad(CHm, mp, f, fin=True) -> list:
    fake_cost(CHm, mp, f, fin)
    return CHm._null(NUL, {})


def has(bad, tag, v=None) -> bool:
    return any(b.startswith(tag + " ") and (v is None or (" %s:" % v) in b) for b in bad)


def a_nz_sh(CHm, mp) -> None:
    """Поправка оракула проходит; h ≡ 0 проваливает A-NZ и A-SH у каждой из S1n, S1c, S2n; нулевая на одной реализации — только min sd-отношение (A-SH), не A-NZ."""
    assert world_bad(CHm, mp, lambda i, lo: lo) == [], "точная поправка не должна давать отказов"
    zero = world_bad(CHm, mp, lambda i, lo: 0.0 * lo)
    for v in PROC:
        assert has(zero, "A-NZ", v) and has(zero, "A-SH", v), "h ≡ 0 прошла A-NZ / A-SH у %s: %s" % (v, zero)
    one = world_bad(CHm, mp, lambda i, lo: 0.0 * lo if i == 0 else lo)
    assert all(has(one, "A-SH", v) for v in PROC) and not has(one, "A-NZ"), "min sd-отношение 0,25 не сработало: %s" % one


def a_b8(CHm, mp) -> None:
    """A-B8: 0,55 % отказ, 0,45 % нет; A-B8w: первые 5 по 0,1 %, остальные 0,95 % → только A-B8w; A-F: не конечный F — отказ; каждая из трёх процедур."""
    hi = null_bad(CHm, mp, lambda i: 0.55)
    assert all(has(hi, "A-B8", v) for v in PROC), "цена 0,55 %% > 0,50 %% прошла A-B8: %s" % hi
    assert null_bad(CHm, mp, lambda i: 0.45) == [], "0,45 % — не отказ"
    w = null_bad(CHm, mp, lambda i: 0.1 if i < 5 else 0.95)
    assert all(has(w, "A-B8w", v) for v in PROC) and not any(b.startswith("A-B8 ") for b in w), "A-B8w / B8 по первым 5: %s" % w
    nf = null_bad(CHm, mp, lambda i: 0.1, fin=False)
    assert any("F не конечен" in b for b in nf), "A-F: не конечный F прошёл"


def a_wiring(CHm, mp) -> None:
    """`syn` собирает отказы нуля и мира перераспределения (условия попадают в `admitted`)."""
    mp.setattr(CHm, "_null", lambda cfg, res: ["null-fail"])
    mp.setattr(CHm, "_world", lambda cfg, wn, gen, delta, res: ["%s-fail" % wn])
    assert CHm.syn({})[0] == ["null-fail", "red-fail", "bias-fail"]


def a_consts(CHm, mp) -> None:
    assert (CHm.B8_MAX, CHm.NZ_MIN, CHm.SH_MIN, CHm.SD_MIN, CHm.N_B8) == (0.50, 0.40, 0.50, 0.25, 5)


CHK = dict(nz_sh=a_nz_sh, b8=a_b8, wiring=a_wiring, consts=a_consts)


@pytest.mark.parametrize("k", list(CHK))
def test_honest(monkeypatch, k):
    CHK[k](CH, monkeypatch)


def test_honest_real_pipeline_small_run(monkeypatch):
    """Малый прогон без подмен рядов: нуль 66560…66564 (B8) и перераспределение 66540…66541 на настоящих ws1n / ws1c / ws2n — условия A-B8 и A-NZ / A-SH выполняются."""
    seed(CH)
    res = {}
    assert CH._null(dict(null=tuple(range(66560, 66565))), res) == [] and res["null_ws1n"]["b8"] <= 0.5
    assert CH._world(dict(red=(66540, 66541)), "red", SS.redist, 0.0, res) == [] and res["red_ws1c"]["share_oracle"] >= 0.4


C0 = "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25"
NZ = 'r["share_oracle"] >= NZ_MIN and mv < m0'
SH = 'r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN'
MUT = {
    "Z1_h0_prohodit_A_NZ": ([(NZ, "True")], "nz_sh"),
    "Z2_h0_prohodit_A_SH": ([(SH, "True")], "nz_sh"),
    "Z3_snyat_porog_sd_0.25": ([(SH, 'r["r2_shape"] >= SH_MIN')], "nz_sh"),
    "Z4_SD_MIN_0": ([(C0, "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.0")], "nz_sh"),
    "Z5_B8_0.60": ([(C0, "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.60, 0.40, 0.50, 0.25")], "b8"),
    "Z6_B8_uslovie_snyato": ([('r["b8"] <= B8_MAX', "True")], "b8"),
    "Z7_B8w_uslovie_snyato": ([('r["mean_all"] <= B8_MAX', "True")], "b8"),
    "Z8_A_F_snyato": ([('bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]', "bad += []")], "b8"),
    "Z9_B8_po_vsem_50_a_ne_pervym_5": ([("b8=float(c[:N_B8].mean())", "b8=float(c.mean())")], "b8"),
    "Z10_B8_tolko_u_S1n": ([("        if v in PROC:\n            bad += [] if r[\"b8\"]", "        if v == \"ws1n\":\n            bad += [] if r[\"b8\"]")], "b8"),
    "Z11_NZ_SH_tolko_u_S1n": ([('cond = wn == "red" and v in PROC', 'cond = wn == "red" and v == "ws1n"')], "nz_sh"),
    "Z12_syn_bez_nulya": ([("_null(cfg, res) + ", "")], "wiring"),
    "Z13_syn_bez_mira_pereraspredeleniya": ([(' + _world(cfg, "red", SS.redist, 0.0, res)', "")], "wiring"),
    "Z14_poroga_A_NZ_0": ([(C0, "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.0, 0.50, 0.25")], "consts"),
}


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutants(tmp_path, monkeypatch, k):
    repl, chk = MUT[k]
    M = V.mutate(tmp_path, "ws_chk", repl)
    with pytest.raises(CAUGHT) as ei:
        CHK[chk](M, monkeypatch)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:120]))
