"""UE, Т-В, мир без эффекта (x ≡ 0: β̂ = ĉ = 0, все три ряда UE = RG побитно) — «попробуй сломать»: пустые срабатывания, нулевые Δ, NaN p, нулевая доля.
Оценка, ответы, отчёт, запись и `--check` обязаны пройти без падений и без подстановок; ответы 1а, 2а; A^ue = 0 точно."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import make_L, make_root, snap, synth, tol  # noqa: E402
from models_v2.s18 import due_doc as DOC  # noqa: E402
from models_v2.s18 import due_eval as EV  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def test_zero_world_end_to_end(tmp_path):
    s = synth(True)
    assert all(np.array_equal(s["fr"][i]["F"].to_numpy(), s["D"]["RG"]) for i in ("UE-x", "UE-c", "UE-k"))        # мир действительно нулевой
    ps, L = make_root(tmp_path / "r"), make_L(s)
    with tol():
        res = EV.compute(ps, L)
        a = res["answers"].set_index("q")
        assert (a.loc[1, "branch"], a.loc[2, "branch"], a.loc[3, "branch"]) == ("1а", "2а", "3")
        assert "месяцев с β̂ > 0: 0 из 20" in a.loc[1, "text"] and "дат выше обоих: 0" in a.loc[2, "text"]
        m, b, act = res["main"], res["bound"], res["act"]
        for rid in ("R1", "R2", "R3", "R9", "R10"):
            o = m[m["rid"] == rid].iloc[0]
            assert o["coincide"] and o["delta_abs"] == 0 and np.isnan(o["p_dm"]) and o["p_holm10"] == 1.0
        assert (b[b["series"] != "RG-e"][["Aue_K2", "Aue_K3"]] == 0).all().all()                                  # добавка сверх RG — ровно ноль
        g = lambda i, sr, k: act[(act["item"] == i) & (act["series"] == sr) & (act["key"] == k)]["value"].iloc[0]
        assert g("trigger", "UE-x", "F≠RG") == 0 and g("good_false", "UE-x", "n_good") == 0 and g("good_false", "UE-x", "G+") == 0 and g("exceed", "UE-x", "n") == 0
        assert np.isnan(g("or22", "UE-x", "share_of_Q_RG_minus_Q_UE"))                                          # Q_RG − Q = 0: доля не определена, не 0 и не inf
        tx = EV.texts(res)
        assert DOC.check(tx["UE_REPORT.md"], res) == [] and tx["UE_REPORT.md"].startswith("**Результат R1 (H-UE:RG, UE-x против RG-e): повышение по вчерашней недооценке пользы не показало")
        before = snap(ps.root)
        EV.write(ps, L)
        assert set(snap(ps.root)) - set(before) and EV.check(ps, L) == []
        coef = res["coef"]
        assert len(coef) == 20 and (coef["beta_z"].fillna(0) == 0).all() and coef["n_trig"].sum() == 0
        assert coef["beta_x"].isna().all() or (coef["beta_x"] == 0).all()
