"""UE, Т-А: реальные входы — только чтение. sha входов = CARD разд. 4, длина 2198, рамка 75 месяцев / 1548 строк / 2 строки без пары (метки и пулы без расчёта UE: x, β̂ не вычисляются)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import s18_due_helpers as H

from models_v2.s18 import drg_rule as GR
from models_v2.s18 import due_rule as R
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s16 import x1_ya_walk as YA


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


@pytest.fixture(scope="module")
def real():
    return R.load(R.Paths(H.ROOT))


def test_input_shas_equal_card_table_and_files():
    card = (H.UEDOC / "CARD.md").read_text(encoding="utf-8")
    for k, (rel, sha) in R.INPUTS.items():
        assert sha in card and rel in card, k
        assert H.sha(H.ROOT / rel) == sha, rel
    assert R.RG_DOC[1] in card and H.sha(H.ROOT / R.RG_DOC[0]) == R.RG_DOC[1]


def test_load_reads_2198_rows_equal_rck_and_rg_is_switch_copy(real):
    d, tp, rv = real["d"], real["tp"], real["rv"]
    assert len(d) == R.N_D == 2198 and (np.diff(tp.view(np.int64)) > 0).all()
    for k in ("W9", "DRe", "RG"):
        assert real[k].shape == (2198,) and np.isfinite(real[k]).all() and (real[k] > 0).all()
    assert ((real["RG"] == real["W9"]) | (real["RG"] == real["DRe"])).all()


def test_load_refuses_on_wrong_sha(monkeypatch):
    monkeypatch.setattr(R, "sha", lambda p: "0" * 64)
    H.must_refuse(lambda: R.load(R.Paths(H.ROOT)), "sha ≠ CARD")


def test_frame_facts_75_months_1548_rows_two_without_pair(real):
    d, tp, rv = real["d"], real["tp"], real["rv"]
    L = GR.labels(d, tp, rv)
    nopair = sorted(str(pd.Timestamp(v).date()) for v in d[L["k"] < 0])
    assert nopair == ["2018-01-03", "2022-04-29"]
    xdf = pd.DataFrame({"d": d, "t_plus": tp})
    starts = YA.month_starts(xdf["d"])
    n = len(d)
    act = [(a, b) for a, b in zip(starts, starts[1:] + [n]) if len(RL.pool_of("CK", None, xdf, a)) >= RW.MIN_POOL]
    assert len(act) == 75 and str(pd.Timestamp(d[act[0][0]]).date()) == "2020-08-03"
    rows = [i for a, b in act for i in range(a, b)]
    assert len(rows) == 1549 and int(np.isfinite(L["rv_d"][rows]).sum()) == 1548


def test_require_on_real_root_is_read_only():
    try:
        R.require(R.Paths(H.ROOT))
    except SystemExit:
        pass
