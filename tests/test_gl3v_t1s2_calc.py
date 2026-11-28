"""T1S2: вложение (кандидат с выключенным упрощением ≡ исходная версия побитно), регрессоры и уровень L, переобучение реже, сложность, N. Реестр не трогается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1s import s_calc as C1, s_spec as S1
from models_v2.gl3v.t1s2 import s2_calc as C, s2_spec as S


def synth(n: int = 2200, seed: int = 1, tickers=("A", "B", "C")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(x - 6 + 0.2 * k)}))
    p = pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True)
    return data._add_targets(p)


@pytest.mark.parametrize("h", [1, 5, 22])
@pytest.mark.parametrize("het", ["pool", "fe"])
def test_nesting_k1_without_l_equals_t1s_bitwise(h, het):
    """Кандидат с выключенным упрощением (шаг 1 год, регрессоры d, w, m) ≡ ряд листа T1S побитно."""
    p = synth()
    mine = C.base_forecast(p, S.Spec(het=het), h, "dev")
    old = C1.base_forecast(p, "har3", het, h, "dev")
    pd.testing.assert_frame_equal(mine, old, check_exact=True)


def test_nesting_real_s1_dev_series_equals_saved_file():
    """G2: кодом листа на реальной панели dev воспроизводится сохранённый ряд T1S.S1 без КЛ (допуск 1e-12)."""
    path = S.series_path("x", "KL0", "dev", 1).parent / "T1s.S1.KL0.dev.h1.parquet"
    mine = C.frame(C.base_forecast(C.panel("dev"), S.base_spec(1), 1, "dev"))
    raw = pd.read_parquet(path)
    raw["date"] = pd.to_datetime(raw["date"])
    m = mine.merge(raw[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_raw"))
    assert len(m) == len(mine) > 20000 and np.allclose(m["f"], m["f_raw"], rtol=0, atol=1e-12)


def test_long_run_is_expanding_mean_of_rv_up_to_t_and_nan_before_lmin():
    p = synth(300, tickers=("A", "B"))
    L = C.long_run(p)
    for t in ("A", "B"):
        i = np.flatnonzero((p["ticker"] == t).to_numpy())
        rv = p["rv"].to_numpy()[i]
        want = np.cumsum(rv) / np.arange(1, len(rv) + 1)
        assert np.isnan(L[i][: S.LMIN - 1]).all() and np.allclose(L[i][S.LMIN - 1:], want[S.LMIN - 1:], rtol=1e-12)


def test_x_of_columns_order_and_ok_mask():
    p = synth(400, tickers=("A",))
    X, ok = C.x_of(p, ("d", "w", "L"))
    rv = p["rv"].to_numpy()
    assert X.shape == (400, 3) and np.isclose(X[200, 0], np.log(rv[200])) and np.isclose(X[200, 1], np.log(rv[196:201].mean()))
    assert np.isclose(X[200, 2], np.log(rv[:201].mean())) and ok[S.LMIN - 1:].all() and not ok[:S.LMIN - 1].any()
    Xm, okm = C.x_of(p, ("d", "w", "m"))
    assert okm[21:].all() and not okm[:21].any() and np.isclose(Xm[200, 2], np.log(rv[179:201].mean()))


def test_anchor_years():
    assert [C.anchor(y, 1) for y in range(2016, 2027)] == list(range(2016, 2027))
    assert [C.anchor(y, 2) for y in range(2016, 2027)] == [2016, 2017, 2017, 2019, 2019, 2021, 2021, 2023, 2023, 2025, 2025]
    assert [C.anchor(y, 4) for y in range(2017, 2027)] == [2017] * 4 + [2021] * 4 + [2025] * 2
    assert S.refits(1) == 9 and S.refits(2) == 5 and S.refits(4) == 3


def test_rare_refit_uses_model_of_anchor_step():
    """k = 2: шаги 2017, 2019, 2021 совпадают с годовым обучением побитно; 2018 и 2020 прогнозируются моделью предыдущего шага (отличаются)."""
    p = synth()
    one = C.base_forecast(p, S.Spec(), 5, "dev")
    two = C.base_forecast(p, S.Spec(k=2), 5, "dev")
    for y, same in ((2017, True), (2018, False), (2019, True), (2020, False), (2021, True)):
        a, b = (x[x["step"] == y]["lnf"].to_numpy() for x in (one, two))
        assert len(a) == len(b) > 0 and np.array_equal(a, b) is same, y
    assert two[two["step"] == 2018]["n_train"].iloc[0] == two[two["step"] == 2017]["n_train"].iloc[0]  # та же модель


def test_n_params_components_and_ids():
    s0, s1 = S.base_spec(5), S.base_spec(1)
    assert S.n_params(s1, "KL1") == 5 and S.n_params(s0, "KL1") == 21 and S.n_params(S.build(5, ("P1",)), "KL1") == 6
    assert S.n_params(S.build(5, ("P1", "F1")), "KL0") == 4 and S.n_params(S.build(1, ("C1",)), "KL0") == 4 and S.n_params(S.build(1, ("F1",)), "KL3") == 4
    assert S.n_components(s0, "KL1") == 5 and S.n_components(S.build(5, ("P1",)), "KL0") == 4
    assert S.ids_of("C1", S.build(1, ("C1",))) == ["T1-S2-C1.KL0"] and len(S.ids_of("R1", S.build(1, ("R1",)))) == 6
    assert S.name_of(("C1", "R2", "F1")) == "Z.C1R2F1" and S.name_of(("F1",)) == "F1"


def test_registration_upper_bound_is_90():
    """Карточка, разд. 7: N не более 90 пар."""
    pairs = {1: 1 + 12 + 6 + 2 * 6 + 5, 5: 6 + 1 + 12 + 6 + 3 * 6 + 6}
    assert sum(pairs.values()) <= 90 and S1.HS == S.HS == (1, 5)


def test_apply_is_one_change_each_and_rejects_unknown():
    b = S.base_spec(5)
    assert S.apply(b, "F1").regs == ("d", "w") and S.apply(b, "R2").k == 4 and S.apply(b, "C1").kls == ("KL0",) and S.apply(b, "P1").het == "pool"
    assert "KL4" not in S.COMMON and b.het == "fe" and b.k == 1 and b.regs == ("d", "w", "m")
    with pytest.raises(ValueError):
        S.apply(b, "X9")
