"""AB, Т-А1: `models_v2/s18/dab_core.py` — нейтральная точка (a = b = 0) на реальных состояниях, включение месяцев, помощники, мутанты «нейтральная точка и вложения» (CARD разд. 9).
Реальная RV не читается (колонки F, F_A, src архивных рядов). Мутанты — копии `dab_core.py` в scratchpad `ta1/mut/`; на честном модуле сценарий проходит, на мутанте падает."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
import s18_dab_helpers as H

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")      # macOS Accelerate: ложные флаги в matmul, значения конечны (проверяется)
ACT0, ACTN, S_ROWS = 62, 44, 918


def scen_nest(mod) -> None:
    r, A = H.real(), H.archive()
    Ms = mod.months(r["Dw"], r["Dd"], r["cf"])
    P = mod.path(Ms, A["top"])
    for key, ref in (("W", "W9"), ("DRe", "DRe"), ("F", "RG")):
        assert P[key].tobytes() == A[ref].tobytes(), "a = b = 0: %s ≠ архив побитно" % key
    act = [m["k"] for m in Ms if m["act"]]
    P0 = mod.path(Ms, A["top"], {k: (0.0, 0.0) for k in act})
    assert all(P0[k].tobytes() == P[k].tobytes() for k in ("W", "DRe", "F")), "(â, b̂) = (0, 0) не копия"
    assert Ms[61]["W"] is not None and not Ms[61]["act"], "месяц 61: W есть, AB нет"
    Pi = mod.path(Ms, A["top"], {61: (0.3, -0.2), 20: (0.3, -0.2)})
    assert Pi["F"].tobytes() == P["F"].tobytes(), "неактивный месяц AB обязан игнорировать ab"
    Pn = mod.path(Ms, A["top"], {k: (0.3, -0.2) for k in act})
    S = np.zeros(len(P["F"]), bool)
    for k in act:
        S[Ms[k]["a0"]:Ms[k]["b0"]] = Ms[0]["ctx"]["inf"][Ms[k]["a0"]:Ms[k]["b0"]]
    assert Pn["F"][~S].tobytes() == A["RG"][~S].tobytes(), "вне S F = RG копией"
    assert int(S.sum()) == S_ROWS and int((Pn["F"][S] != A["RG"][S]).sum()) > 800, "в S ряд меняется"
    row = int(np.flatnonzero(r["Dw"]["masks"]["main"])[0])
    assert Pn["W"][row].tobytes() == A["FA"][row].tobytes() and P["W"][row].tobytes() == A["FA"][row].tobytes(), "строка маски W9 — F_A копией"


# ---- помощники ----
def test_helper_no_rv_refused():
    with pytest.raises(AssertionError):
        H.read_cols(H.REG / "DRE/RG/RG-e.parquet", ["F", "rv"])


def test_helper_mutant_anchor_missing_is_error_and_not_in_sys_modules():
    with pytest.raises(RuntimeError):
        H.mutant([("нет такого якоря", "x")], "anchor")
    m = H.mutant([("(1.0 + a) * th[Z1]", "(1.0 + a) * th[Z1]")], "ident")
    assert not [k for k in sys.modules if k.startswith("ta1_")] and m.Z1 == C.Z1


def test_helper_guard_snapshot_is_stable_and_names_battle_files():
    s1, s2 = H.guard_snapshot(), H.guard_snapshot()
    assert s1 == s2 and any("CHECKPOINT.json" in k for k in s1) and any("ALL_TRIALS.csv" in k for k in s1) and any("rck.parquet" in k for k in s1)


def test_helper_ref_equals_archive_neutral_bitwise():
    r, A = H.real(), H.archive()
    F = H.Ref(r["Dw"], r["Dd"], r["cf"], A["top"]).F()
    for key, ref in (("W", "W9"), ("DRe", "DRe"), ("F", "RG")):
        assert H.close(F[key], A[ref], 1e-13), "независимая реализация ≠ архив: %s" % key


# ---- кадр, включение ----
def test_frame_rv_is_nan_and_calendar():
    r = H.real()
    Dw, Dd = r["Dw"], r["Dd"]
    assert len(Dw["d"]) == 2198 and np.isnan(Dw["rv"]).all() and np.isnan(Dd["rv"]).all() and np.isnan(Dw["x"]["rv"].to_numpy(float)).all()
    assert (np.diff(Dw["tp"].astype("int64")) > 0).all()
    assert Dw["masks"]["main"].sum() == 1 and Dd["mask"].sum() == 0
    assert str(pd.Timestamp(Dw["d"][int(np.flatnonzero(Dw["masks"]["main"])[0])]).date()) == "2022-04-29"


def test_activation_44_months_s918_75_w9():
    r = H.real()
    Ms = r["Ms"]
    act = [m for m in Ms if m["act"]]
    assert len(act) == ACTN and act[0]["k"] == ACT0 and sum(1 for m in Ms if m["W"] is not None) == 75
    assert (len(act[0]["P"]), act[0]["n_inf"]) == (1280, 630) and (len(act[-1]["P"]), act[-1]["n_inf"]) == (2192, 1542)
    assert str(pd.Timestamp(r["Dw"]["d"][act[0]["a0"]]).date()) == "2023-04-03" and str(pd.Timestamp(r["Dw"]["d"][act[-1]["a0"]]).date()) == "2026-11-02"
    inf = Ms[0]["ctx"]["inf"]
    assert sum(int(inf[m["a0"]:m["b0"]].sum()) for m in act) == S_ROWS
    assert all(len(m["P"]) >= 630 and m["n_inf"] >= 630 for m in act)
    assert not any(m["act"] for m in Ms[:ACT0]) and all(m["act"] for m in Ms[ACT0:])
    w = [m for m in Ms if m["W"] is not None]
    assert str(pd.Timestamp(r["Dw"]["d"][w[0]["a0"]]).date()) == "2020-08-03" and all((m["D"] is None) == (m["W"] is None) for m in Ms)


def test_nest_bitwise_and_branches_real():
    scen_nest(C)


def test_a_minus_one_and_b_minus_one_real():
    r = H.real()
    cf = dict(r["cf"], w=[None if w is None else np.where(np.isin(np.arange(7), [1, 4]), 0.0, w) for w in r["cf"]["w"]])
    R0 = H.Ref(r["Dw"], r["Dd"], cf, H.archive()["top"])
    for k in (62, 85, 105):
        assert H.close(C.ln_w(r["Ms"][k], -1.0)[0], R0.lnw(k, 0.0)), "a = −1: ln W = N_W(h⁰ − h_z1), месяц %d" % k
        assert not np.any(C.ln_m(r["Ms"][k], -1.0)[0]), "b = −1: M ≡ 1"


# ---- мутанты: нейтральная точка и вложения (разд. 9) ----
A_TH, B_TH = "(1.0 + a) * th[Z1]", '(1.0 + b) * d["th"]'
MUT = {
    "a_scale_offset": ([(A_TH, "(1.0 + a + 1e-9) * th[Z1]")], scen_nest),
    "b_scale_offset": ([(B_TH, '(1.0 + b + 1e-9) * d["th"]')], scen_nest),
    "inactive_month_not_rg": ([('if mo["act"] and mo["k"] in ab else', 'if mo["k"] in ab else')], scen_nest),
    "mask_row_in_T": ([("okR, T = ~mw[R], P[~mw[P]]", "okR, T = ~mw[R], P")], scen_nest),
    "mask_row_not_excluded_in_R": ([("okR, T = ~mw[R], P[~mw[P]]", "okR, T = np.ones(len(R), bool), P[~mw[P]]")], scen_nest),
    "noninformative_row_a_not_copy": ([("            lw[s] = np.where(inf, lw[s], ln_w(mo, 0.0)[0])", "            pass")], H.scen_known),
    "noninformative_row_b_not_copy": ([("            lm[s] = np.where(inf, lm[s], ln_m(mo, 0.0)[0])", "            pass")], H.scen_known),
    "ab_applied_to_masked_rows_only_w": ([("lw[s], lm[s] = ln_w(mo, a_)[0], ln_m(mo, b_)[0]", "lw[s], lm[s] = ln_w(mo, a_)[0], ln_m(mo, b_ + 1e-12)[0]")], scen_nest),
}


@pytest.mark.parametrize("tag", sorted(MUT))
def test_mutant_caught(tag):
    pairs, scen = MUT[tag]
    H.check_caught(scen, pairs, tag)


def test_equivalent_mutant_wa_without_where_is_not_counted(capsys):
    """a = b = 0 «пересчёт вместо ветки»: F_A·e^0 даёт те же биты (exp(0) = 1 точно) — эквивалентный мутант, тестом не засчитывается."""
    m = H.mutant([('Wa = np.where(dW, ctx["FA"] * np.exp(lw), ctx["FA"])', 'Wa = ctx["FA"] * np.exp(lw)')], "equiv_wa")
    scen_nest(m)
    print("эквивалентен: F_A·e^0 без ветки (exp(0) = 1 побитно)")
    with capsys.disabled():
        print("эквивалентен: F_A·e^0 без ветки — не засчитан как пойманный")
    assert "эквивалентен" in capsys.readouterr().out


def test_isolation_no_residue():
    assert not [k for k in sys.modules if k.startswith("ta1_")]
    assert C.MIN_POOL == 630 and C.Z1 == [1, 4] and C.FTOL == 0.0 and C.LAM_L == 0.25
