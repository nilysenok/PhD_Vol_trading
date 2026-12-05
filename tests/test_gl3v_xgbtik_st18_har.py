"""xgbtik st18 (круг 7, лист Л4): степенная опора Т20л и окно 5,5 года — чистые функции `st18_har`.

Известный ответ: на синтетике, где RV^λ точно линейна по регрессорам (d0^λ, w0^λ, m0^λ, J_t^λ, J_{t−1}^λ, J_{t−5}^λ), МНК восстанавливает коэффициенты, а F = ẑ^(1/λ)
совпадает с истинной RV. Фильтр: прогноз вне [min, max] цели или не конечный — среднее цели. Окно: граница — ровно 66 месяцев до первого дня периода.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import consts
from models_v2.gl3v.xgbtik import st18_har as R

LAM = 0.625
TRUE = np.array([0.3, 0.5, 0.2, 0.1, 0.4, 0.05, 0.02])  # константа, d0, w0, m0, J_t, J_{t−1}, J_{t−5}


def synth(n=400, seed=3):
    """df с регрессорами > 0 и rv = z^(1/λ), где z = TRUE · [1, x^λ] точно (без шума)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.2, 3.0, size=(n, 6))
    df = pd.DataFrame(x, columns=list(R.REGS))
    z = np.column_stack([np.ones(n), x ** LAM]) @ TRUE
    return df, z ** (1 / LAM)


def test_koeff_vosstanovleny_na_tochno_linejnoj_sintetike():
    df, rv = synth()
    f = R.fit(df, rv, np.ones(len(df), bool))
    np.testing.assert_allclose(f["coef"], TRUE, atol=1e-9)
    assert f["rank"] == 7 and f["n"] == len(df)
    inner = (rv > rv.min()) & (rv < rv.max())  # строки на самой границе [min, max] цели фильтр вправе заменить из-за ошибки округления в 1 ulp
    np.testing.assert_allclose(R.predict(df, f, 0.0)[inner], np.log(rv)[inner], atol=1e-9)  # F = ẑ^(1/λ) = RV; опора = ln F


def test_koeff_ne_zavisyat_ot_strok_vne_maski():
    df, rv = synth()
    mask = np.arange(len(df)) < 300
    rv2 = rv.copy()
    rv2[300:] = 1e6  # «будущее» вне маски
    a, b = R.fit(df, rv, mask), R.fit(df, rv2, mask)
    np.testing.assert_array_equal(a["coef"], b["coef"])
    assert (a["lo"], a["hi"], a["mean"]) == (b["lo"], b["hi"], b["mean"])


def test_filtr_vne_diapazona_zamenyaet_srednim_celi():
    df, rv = synth()
    f = R.fit(df, rv, np.ones(len(df), bool))
    z = rv ** LAM
    far = df.iloc[[0]].copy()
    far[list(R.REGS)] = 50.0  # прогноз заведомо выше max цели
    low = df.iloc[[0]].copy()
    low[list(R.REGS)] = 0.0  # прогноз = константа 0,3 < min цели (min z > 0,3)
    assert R.raw_forecast(far, f)[0] > f["hi"] and R.raw_forecast(low, f)[0] < f["lo"]
    want = np.log(z.mean() ** (1 / LAM))
    np.testing.assert_allclose(R.predict(pd.concat([far, low]), f, 0.0), [want, want], atol=1e-12)
    assert R.replaced(pd.concat([far, low, df.iloc[[1]]]), f).tolist() == [True, True, False]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_nechislovoj_ili_otricatelnyj_regressor_daet_srednee_celi(bad):
    df, rv = synth()
    f = R.fit(df, rv, np.ones(len(df), bool))
    row = df.iloc[[5]].copy()
    row["jump_lag5"] = bad
    assert not R.usable(row)[0] and R.replaced(row, f)[0]
    assert R.predict(row, f, 0.0)[0] == pytest.approx(np.log(((rv ** LAM).mean()) ** (1 / LAM)))


def test_stroka_s_nechislovym_regressorom_ne_vhodit_v_mnk():
    df, rv = synth()
    df.loc[10, "jump_lag1"] = np.nan
    df.loc[11, "w0"] = -2.0
    f = R.fit(df, rv, np.ones(len(df), bool))
    assert f["n"] == len(df) - 2
    np.testing.assert_allclose(f["coef"], TRUE, atol=1e-9)  # остальные строки точны


def test_malo_strok_net_regressii_opora_fallback():
    df, rv = synth(n=R.MIN_ROWS - 1)
    f = R.fit(df, rv, np.ones(len(df), bool))
    assert f is None
    np.testing.assert_array_equal(R.predict(df, f, -1.25), np.full(len(df), -1.25))
    assert not R.replaced(df, f).any()


def test_okno_granitsa_66_mesyacev():
    d = pd.to_datetime(["2012-06-30", "2012-07-01", "2012-07-02", "2017-12-29"])
    m = R.window_mask(d, pd.Timestamp("2018-01-01"))
    assert m.tolist() == [False, True, True, True]  # 01.01.2018 − 66 месяцев = 01.07.2012: сама граница входит
    assert R.window_start("2018-01-01") == pd.Timestamp("2012-07-01") and R.WINDOW_MONTHS == 66
    assert R.window_mask(d, pd.Timestamp("2018-01-01"), 78).tolist() == [True] * 4  # окно 6,5 года захватило бы и 2012-06-30: отличие видно


def test_okno_ne_pust_dlya_oborvannoj_istorii():
    d = pd.to_datetime(["2014-06-09"])
    assert R.window_mask(d, pd.Timestamp("2016-01-01")).all()  # окно шире истории — все строки


def test_stepen_lambda_i_stolbcy_skachkov():
    assert R.LAM == 0.625 and R.JCOLS == ("jump", "jump_lag1", "jump_lag5") and R.REGS == ("d0", "w0", "m0", "jump", "jump_lag1", "jump_lag5")
    assert consts.EPS > 0 and R.design(pd.DataFrame([[4.0] * 6], columns=list(R.REGS)))[0].tolist() == [1.0] + [4.0 ** 0.625] * 6
