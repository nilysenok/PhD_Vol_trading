"""RG, T3: сверки STAT_PLAN разд. 7, 9 на подставных рядах RG (временный корень; реальных рядов RG нет) против опубликованных `DX_T4.csv`, `DRE_HIST_T1.csv` корня.
Подставные ряды построены своей реализацией метки (`s18_drg_eval_helpers._own_labels`): совпадение с DX_T4 — независимое подтверждение и метки, и таблицы «режим × знак»."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_drg_eval_helpers import master_res, master_root  # noqa: E402


@pytest.fixture(scope="module")
def t4():
    d = pd.read_csv(master_root() / "docs/otchety/harj_struct/DRE/DX/DX_T4.csv", comment="#")
    return d[d["feature"] == "f"].set_index("value")


def test_regime_group_contributions_equal_dx_t4_contrib_dre_12_digits(t4):
    g = master_res()["regime"]
    for name in ("RV_d низ", "RV_d сред", "RV_d верх", "мало истории", "нет RV_d"):
        r = g[(g.regime == name) & (g.sign_class == "все")].iloc[0]
        assert "%.12g" % r["c_dre_pp_w9"] == "%.12g" % t4.loc[name, "contrib_dre"], name
        assert int(r["n"]) == int(t4.loc[name, "n"]) and int(r["n_active_dre"]) == int(t4.loc[name, "n_active"]), name


def test_counts_528_384_60_2_and_rge_eq_dre_on_top(t4):
    g = master_res()["regime"]
    top = g[(g.regime == "RV_d верх") & (g.sign_class == "все")].iloc[0]
    assert (int(top["n"]), int(top["n_active_dre"])) == (528, 384) and top["n_rge_eq_dre"] == 528                  # RG-e = DRe на всех датах «верх»
    assert int(g[(g.regime == "мало истории") & (g.sign_class == "все")].iloc[0]["n"]) == 60 and int(g[(g.regime == "нет RV_d") & (g.sign_class == "все")].iloc[0]["n"]) == 2
    for name in ("RV_d низ", "RV_d сред", "мало истории", "нет RV_d"):
        r = g[(g.regime == name) & (g.sign_class == "все")].iloc[0]
        assert abs(r["c_rge_pp_w9"]) < 1e-12                                                                                # вне «верх» RG-e = W9 копией
        assert r["n_rge_eq_dre"] == r["n"] - r["n_active_dre"]                                                              # RG-e = DRe только там, где DRe неактивна


def test_R2_delta_equals_top_group_contribution_and_R1_is_minus_other_groups(t4):
    res = master_res()
    m = res["main"].set_index("hypothesis")
    assert "%.12g" % m.loc["RG-e:W9", "delta_pct"] == "%.12g" % t4.loc["RV_d верх", "contrib_dre"]
    assert m.loc["RG-e:W9", "delta_pct"] == pytest.approx(-1.257090, abs=1e-6) and m.loc["H-RG:DRe", "delta_pct"] == pytest.approx(-0.375723, abs=1e-6)         # точки CARD разд. 1
    q = res["ties"][res["ties"]["item"] == "qlike"].set_index("series")["value"]
    qw, qd = q["W9-U1n"], q["RG-e"] - q["W15-DRe"]
    other = -t4.loc[["RV_d низ", "RV_d сред", "мало истории", "нет RV_d"], "contrib_dre"].sum() * qw / 100
    assert qd == pytest.approx(other, abs=1e-9)


def test_bound_add_over_k2_k3_equals_card_values():
    b = master_res()["bound"].set_index("series")
    e, d = b.loc["RG-e"], b.loc["W15-DRe"]
    assert e["A_K2"] == pytest.approx(1.2145, abs=6e-5) and e["A_K3"] == pytest.approx(1.2106, abs=6e-5)                   # CARD разд. 1: добавка к преимуществу W9
    assert d["A_K2"] == pytest.approx(0.8547, abs=6e-5) and d["A_K3"] == pytest.approx(0.8520, abs=6e-5)
    assert e["N"] == 1098 and e["Asw_K2"] == pytest.approx(e["A_K2"] - d["A_K2"], abs=1e-9)                              # A^sw = A_RGe − A_DRe при общей базе K2 (прямо из потерь = разность точных A)
    assert e["Asw_K3"] == pytest.approx(e["A_K3"] - d["A_K3"], abs=1e-9) and np.isnan(d["Asw_K2"])
