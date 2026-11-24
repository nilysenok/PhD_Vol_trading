"""AB, Т-А2 (медленный слой, `DAB_SLOW=1`): `dab_rule.build` на реальных состояниях (z1, E/RV, F_A, коэффициенты — без колонки rv) с синтетическим Y (seed 49910): факты рамки CARD разд. 3 (44 месяца с 2023-04-03, S = 918, из них «верх» 143, строка маски 2022-04-29 — RG),
F(0, 0) = RG-e побитно, F ряда AB-j = независимый `Ref` при его месячных (â, b̂). Реальная RV не читается (архивные ряды — только F, F_A, src)."""
from __future__ import annotations

import numpy as np
import pytest
import s18_dab_helpers as H
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_rule as R

guard = X.guard
pytestmark = [pytest.mark.skipif(not H.SLOW, reason="DAB_SLOW=1: реальные состояния (≈ 40 с)"), pytest.mark.filterwarnings("ignore::RuntimeWarning")]


def test_real_frame_zero_estimates_are_rg_e_bitwise():
    r, A, w = H.real(), H.archive(), H.real_world()
    d, tp, Ms = r["Dw"]["d"], r["Dw"]["tp"], r["Ms"]
    ref = dict(W9=A["W9"], DRe=A["DRe"], RG=A["RG"])
    fr = R.build(d, tp, w["Y"], Ms, top=A["top"], x_of=X.zero_x, ref=ref)
    for i in R.IDS:
        assert fr[i]["F"].to_numpy().tobytes() == A["RG"].tobytes() and (fr[i]["src"] == "RG").all(), "%s: F(0, 0) = RG-e побитно" % i
    assert R.real_bad(fr, Ms) == [], "факты рамки: 44 месяца, S = 918, «верх» 143, маска — RG"
    for k in ("RG", "W9", "DRe"):
        X.refuses(lambda: R.build(d, tp, w["Y"], Ms, top=A["top"], kinds=("AB-j",), ref=dict(ref, **{k: ref[k] * np.where(np.arange(len(d)) == 700, 1.0000001, 1.0)})), "ref.%s" % k)


def test_real_frame_fit_matches_independent_reference():
    r, w = H.real(), H.real_world()
    d, tp, Ms = r["Dw"]["d"], r["Dw"]["tp"], r["Ms"]
    f = R.build(d, tp, w["Y"], Ms, kinds=("AB-j",))["AB-j"]
    assert (f["top"].to_numpy() == w["top"]).all()
    est = {m["k"]: (float(f["a_hat"].iloc[m["a0"]]), float(f["b_hat"].iloc[m["a0"]])) for m in Ms if m["act"]}
    assert len(est) == 44 and any(v != (0.0, 0.0) for v in est.values())
    assert H.close(f["F"], w["ref"].F(est)["F"], 1e-10, 1e-12), "F AB-j ≠ независимый Ref при (â, b̂) ряда"
    S = f["active"].to_numpy(bool) & Ms[0]["ctx"]["inf"]
    assert int(S.sum()) == 918 and ((f["src"] == "AB").to_numpy() <= S).all()
