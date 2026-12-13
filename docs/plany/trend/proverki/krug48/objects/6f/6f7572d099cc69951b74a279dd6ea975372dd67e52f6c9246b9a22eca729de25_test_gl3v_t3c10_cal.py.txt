"""T3C10: калибровка на своём ряде. Выбор (24) с K1p первой по простоте; выбор — только dev (КЛ по full запрещена); K1p берёт остатки шага Y−1; R2/(42) не двигаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3c10 import cal, spec as S
from tests.gl3v_t3c10_helpers import caught, mutant


def row(m17: float, ok: bool = True) -> dict:
    return {"M17": m17, "rel_pct": 1.0 if ok else 0.0, "years_better": 4 if ok else 1, "dm_p1": 0.01 if ok else 0.5}


def test_choose_simplest_within_tie_and_order_starts_with_k1p():
    assert S.CALS[0] == "K1p" and "KL5" not in S.CALS and len(S.CALS) == 7
    dev = {"K1p": row(0.2790), "KL1": row(0.2785), "KL6": row(0.2780)}
    assert cal.choose(dev) == "K1p"  # K1p хуже лучшей на 0,36 % ≤ 0,5 %: самая простая
    dev = {"K1p": row(0.2800), "KL1": row(0.2790), "KL6": row(0.2700)}
    assert cal.choose(dev) == "KL6"  # K1p и KL1 хуже лучшей более чем на 0,5 %
    dev = {"K1p": row(0.2800), "KL1": row(0.2700, ok=False), "KL2": row(0.2790)}
    assert cal.choose(dev) == "K1p"
    assert cal.choose({v: row(0.3, ok=False) for v in S.CALS}) == "KL0"


def test_mutation_order_reversed_caught():
    m = mutant("cal", ("    for v in S.CALS:\n        if v in ok and", "    for v in reversed(S.CALS):\n        if v in ok and"), tag="order")
    dev = {"K1p": row(0.2800), "KL1": row(0.2795), "KL6": row(0.2790)}

    def check(mod):
        assert mod.choose(dev) == "K1p"

    assert not caught(check, cal) and caught(check, m)


def _frame(tp_late: bool) -> pd.DataFrame:
    d = pd.to_datetime(["2021-06-01", "2021-06-02"])
    return pd.DataFrame({"date": d, "ticker": "AAA", "rv": 1e-4, "f": 1e-4, "tp": pd.to_datetime(["2021-12-30", "2022-01-03" if tp_late else "2021-12-31"])})


def test_selection_refuses_pairs_after_dev_cut():
    cal.assert_dev([_frame(False)])
    with pytest.raises(AssertionError):
        cal.assert_dev([_frame(True)])


def test_mutation_selection_on_full_caught():
    m = mutant("cal", ("    late = [int((r[\"tp\"] > CUT_DEV).sum()) for r in raw]\n    assert not any(late)", "    late = [0 for r in raw]\n    assert not any(late)"), tag="full")
    assert caught(cal.assert_dev, [_frame(True)]) and not caught(m.assert_dev, [_frame(True)]), "мутант без отказа обязан пропускать кадры после 31.12.2021"


def _world(rng):
    """Два шага (2018, 2019): ES-остатки шага 2018 имеют дисперсию 0,5, шага 2019 — 0,02; прогноз 2019 обязан взять множитель по остаткам 2018."""
    es = []
    for Y, sd in ((2018, 0.7), (2019, 0.15)):
        d = pd.bdate_range(f"{Y - 1}-03-01", f"{Y - 1}-12-20")
        e = rng.normal(0, sd, len(d))
        es.append(pd.DataFrame({"date": d, "ticker": "AAA", "rv": np.exp(e) * 1e-4, "f_es": 1e-4, "step": Y}))
    fc = pd.DataFrame({"date": pd.bdate_range("2019-01-10", "2019-02-10"), "ticker": "AAA", "rv": 1e-4, "f": 2e-4})
    return fc, pd.concat(es, ignore_index=True)


def test_k1p_takes_residuals_of_previous_step():
    fc, es = _world(np.random.default_rng(0))
    r = cal.apply("K1p", [fc], [es], "t")[0]
    prev = es[es["step"] == 2018]
    want = float(np.exp(np.var(np.log(prev["rv"] + 1e-10) - np.log(prev["f_es"]), ddof=1) / 2))
    assert np.allclose(r["f"].to_numpy(), fc["f"].to_numpy() * want, rtol=0, atol=1e-18)
    cur = es[es["step"] == 2019]
    same = float(np.exp(np.var(np.log(cur["rv"] + 1e-10) - np.log(cur["f_es"]), ddof=1) / 2))
    assert abs(same - want) > 0.05, "синтетика различает шаги Y−1 и Y"


def test_mutation_k1p_uses_current_step_caught():
    m = mutant("cal", ('post.apply_k("K1p", r, e)', 'post.apply_k("K1", r, e)'), tag="k1")
    fc, es = _world(np.random.default_rng(0))

    def check(mod):
        got = mod.apply("K1p", [fc], [es], "t")[0]["f"].to_numpy()
        ref = cal.apply("K1p", [fc], [es], "t")[0]["f"].to_numpy()
        assert np.array_equal(got, ref)

    assert not caught(check, cal) and caught(check, m)


def test_kl0_is_raw_and_unknown_variant_fails():
    fc, es = _world(np.random.default_rng(1))
    assert cal.apply("KL0", [fc], [es], "t")[0] is fc
    with pytest.raises(Exception):
        cal.apply("KLX", [fc], [es], "t")
