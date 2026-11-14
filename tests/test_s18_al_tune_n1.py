"""AL-TUNE-T, тестировщик: Н.1 `al_tune.n1_check` на построенных таблицах проходов (S_AL_SPEC разд. 5.5 Н.1; GATES_AL N.G1).
Н.1: во всех месяцах G новой ≡ G старой; вне ничьих λ*, w, θ, C (уровень R) побитно равны; в ничьей λ* новой = `decide_ref(G, "gbar")`.
Слои X1/W5 (`F`, `X1_R`, `pi`, `beta_gap`) после первого изменённого месяца в месяцах без ничьей могут отличаться (`assemble` считает слои по всей ленте C; `test_s18_al_rule_nest.py`) —
это не нарушение Н.1: на реальном проходе r = 0 `n1_check` их сравнивает и даёт ложное замечание (найдено тестами, `test_s18_al_tune_real.py`; доклад дирижёру).
Таблицы построены по схеме `r_walk.assemble`; реальные данные не читаются, ничего не пишется (класс № 145)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_al_tune_h as TH

LK, LAMS, NB = ("1e-1", "1e-2", "1e-3"), (0.1, 0.01, 0.001), 3
# месяц A — ничья (w = 2 у λ 0,1 и 0,01; Ḡ меньше у 0,01 ⇒ новая 0,01, старая 0,1); месяц B — без ничьей (w = 3 у λ 0,1); месяц C — неактивный
GA = {"1e-1": (-1e-3, -1e-3, 1e-3), "1e-2": (-3e-3, -1e-3, 1e-3), "1e-3": (1e-3, 1e-3, 1e-3)}
GB = {"1e-1": (-1e-3, -1e-3, -1e-3), "1e-2": (1e-3, 1e-3, 1e-3), "1e-3": (1e-3, 1e-3, 1e-3)}
MONTHS = [("A", GA, 0.1, 0.01, True), ("B", GB, 0.1, 0.1, False)]


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    TH.reset()


def frames():
    def mk(newside: bool):
        rows = []
        for i, (name, G, lo, ln, tie) in enumerate(MONTHS + [("C", None, np.nan, np.nan, False)]):
            for j in range(2):
                r = dict(active=G is not None, refit_R=i, lam=(ln if newside else lo), tie=tie if newside else False, C=1.0 + 0.1 * i + (0.01 if newside and name == "A" else 0.0),
                         gam_c=0.5 if not (newside and name == "A") else 0.7, F=2.0 + i, X1_R=3.0 + i, pi=0.5, beta_gap=0.1)
                for k in range(3):
                    r["w_" + LK[k]] = float(sum(g < 0 for g in G[LK[k]])) if G else np.nan
                    for b in range(NB):
                        r["G_%s_b%d" % (LK[k], b + 1)] = G[LK[k]][b] if G else np.nan
                rows.append(r)
        return pd.DataFrame(rows)
    old, new = mk(False), mk(True)
    old["tie"] = new["tie"]
    return old, new


def test_honest_frames_pass_with_counts_and_control_of_strength():
    old, new = frames()
    bad, nm, nt, nc = TH.T().n1_check(old, new)
    assert bad == [] and (nm, nt, nc) == (2, 1, 1)                  # 2 активных месяца, 1 ничья, λ* изменён в 1 — Н.1 не вырожден
    assert not old.equals(new) and old.loc[old["tie"], "lam"].iloc[0] != new.loc[new["tie"], "lam"].iloc[0]


def test_lambda_in_tie_equals_decide_ref_gbar():
    from models_v2.s18 import al_spec_chk
    assert al_spec_chk.decide_ref({0.1: GA["1e-1"], 0.01: GA["1e-2"], 0.001: GA["1e-3"]}, "gbar")[0] == 0.01
    old, new = frames()
    new.loc[new["tie"], "lam"] = 0.1                                # λ* старой (без модификации) в ничьей — нарушение
    assert any("decide_ref" in b for b in TH.T().n1_check(old, new)[0])


@pytest.mark.parametrize("col", ["C", "gam_c", "lam", "w_1e-1", "G_1e-1_b3", "G_1e-3_b1"])
def test_change_outside_tie_is_caught(col):
    old, new = frames()
    i = new.index[(new["refit_R"] == 1)][0]
    new.loc[i:i + 1, col] = new.loc[i, col] + 1e-9 if col != "lam" else 0.01
    assert TH.T().n1_check(old, new)[0]


@pytest.mark.parametrize("col", ["G_1e-1_b1", "G_1e-2_b2", "w_1e-2"])
def test_g_or_w_differs_even_inside_tie_is_caught(col):
    old, new = frames()
    new.loc[new["tie"], col] += 1e-6
    assert any("G или w" in b for b in TH.T().n1_check(old, new)[0])


def test_columns_mismatch_is_reported():
    old, new = frames()
    assert TH.T().n1_check(old, new.drop(columns=["gam_c"]))[0] == ["колонки старой и новой различаются"]


def test_layer_columns_may_differ_outside_ties_after_first_changed_month():
    old, new = frames()
    b = new["refit_R"] == 1                                         # месяц B без ничьей идёт после изменённого A: слои X1/W5 пересчитаны по ленте
    for c in ("F", "X1_R", "pi", "beta_gap"):
        new.loc[b, c] = new.loc[b, c] * 1.001
    assert TH.T().n1_check(old, new)[0] == []
