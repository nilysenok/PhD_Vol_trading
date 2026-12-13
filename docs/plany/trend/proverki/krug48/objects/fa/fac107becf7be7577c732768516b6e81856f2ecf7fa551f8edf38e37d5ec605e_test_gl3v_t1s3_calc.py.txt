"""T1S3 (G2): вложение — полный набор регрессоров с fe ≡ точная версия (FINAL) побитно; набор d, w, m ≡ T1S2/T1S побитно; порядок и маска столбцов. Реестр не трогается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.stat import series as SS
from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1s2 import s2_calc as C2, s2_spec as S2
from models_v2.gl3v.t1s3 import s3_calc as C, s3_spec as S


def synth(n: int = 2200, seed: int = 1, tickers=("A", "B", "C")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        rv = np.exp(x - 6 + 0.2 * k)
        j = np.where(rng.random(n) < 0.4, 0.2 * rv * rng.random(n), 0.0)  # у половины дней скачка нет (J = 0)
        d = pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "jump": j})
        d["jump_annualized"] = d["jump"] * 252
        for lag in (1, 5, 22):
            d[f"jump_lag{lag}"] = d["jump"].shift(lag)
        parts.append(d)
    p = pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True)
    return data._add_targets(p)


def test_full_spec_equals_feat_build_k0_bitwise():
    """Столбцы и маска полного набора = `t1.feat.build` с блоком К0 (то, из чего строится FINAL)."""
    p = synth(400)
    X, ok = C.x_of(p, S.FINAL_REGS)
    X0, ok0 = feat.build(p, {"timing": "d0", "jump": "k0"})
    assert np.array_equal(X, X0) and np.array_equal(ok, ok0)


def test_x_of_subset_order_and_same_sample_mask():
    """Подмножество — те же столбцы в заданном порядке; маска пригодных строк одна и та же у всех кандидатов (общая выборка обучения)."""
    p = synth(400, tickers=("A",))
    Xf, okf = C.x_of(p, S.FINAL_REGS)
    X, ok = C.x_of(p, ("m", "J0", "d"))
    assert np.array_equal(X, Xf[:, [2, 3, 0]]) and np.array_equal(ok, okf)
    _, ok2 = C.x_of(p, ("w",))
    assert np.array_equal(ok2, okf) and not okf[:21].any() and okf[21:].all()
    with pytest.raises(ValueError):
        C.x_of(p, ("d", "Q"))


def test_d_w_m_pool_and_fe_equal_s2_bitwise():
    """Без скачков и с теми же het/k прогноз = `t1s2.base_forecast` (то есть T1S, S1 и K6x0) побитно."""
    p = synth()
    for het in ("pool", "fe"):
        mine = C.base_forecast(p, S.Spec(regs=("d", "w", "m"), het=het), 1, "dev")
        old = C2.base_forecast(p, S2.Spec(het=het), 1, "dev")
        pd.testing.assert_frame_equal(mine, old, check_exact=True)


def test_removed_component_changes_forecast_and_jump_matters():
    """Положительный контроль: убранный столбец скачка меняет прогноз (иначе абляция ничего не убирала)."""
    p = synth()
    a = C.base_forecast(p, S.Spec(), 1, "dev")["lnf"].to_numpy()
    for comp in ("Aj0", "Am", "Bp"):
        b = C.base_forecast(p, S.build((comp,)), 1, "dev")["lnf"].to_numpy()
        assert not np.array_equal(a, b), comp


def test_real_final_dev_series_equals_fix_exact_bitwise():
    """G2: кодом листа на реальной панели dev воспроизводится точная версия FINAL (ряд без КЛ → КЛ1 как в FIX) побитно."""
    p = C.panel("dev")
    mine = C.calibrate(C.series_of(S.Spec(), 1, "dev"), 1, "KL1")
    ex = SS.version_frames(SS.find_version(1, *S.EXACT), "dev")[0]
    m = mine.merge(ex[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_fix"))
    assert len(m) == len(mine) == len(ex) > 20000
    assert np.array_equal(m["f"].to_numpy(), m["f_fix"].to_numpy()), float(np.abs(m["f"] - m["f_fix"]).max())
    assert len(p) > 0
