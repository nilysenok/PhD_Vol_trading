import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/analysis'))
from gl3_r3_dev import k1_predictions, inverse_weights, qlike_objective, winner_on, K1
from gl3_r3_stats import dm_moments, gw_moments, hac_cov, holm3, regime_features
from ftp_stats import nw_var


def fixture():
    dates = pd.bdate_range('2016-01-01', '2021-12-31')
    return pd.DataFrame(dict(date=dates, ticker='X', year=dates.year,
                             tend5=pd.Series(dates).shift(-5), raw=1.0,
                             rv_actual=1.0+0.2*np.sin(np.arange(len(dates))/20), har_corr=1.1))


def test_qlike_gradient_hessian_and_optimal_scale():
    r = np.array([0.2, 0.8, 2.0, 4.0]); z = np.array([-0.2, 0.1, 0.2, -0.1])
    class Data:
        def get_label(self): return r
    g, hh = qlike_objective(z, Data())
    eps = 1e-5
    loss = lambda t: r*np.exp(-t)+t
    np.testing.assert_allclose(g, (loss(z+eps)-loss(z-eps))/(2*eps), rtol=1e-8)
    np.testing.assert_allclose(hh, (loss(z+eps)-2*loss(z)+loss(z-eps))/eps**2, rtol=2e-5)
    scale = np.exp(np.log(r)).mean()
    assert abs((1-r/scale).mean()) < 1e-14


def test_future_targets_and_crossing_embargo_do_not_change_k1():
    d = fixture()
    p, _ = k1_predictions(d.copy(), 5)
    mutated = d.copy()
    cutoff = pd.Timestamp('2019-01-01')
    mutated.loc[mutated.tend5 >= cutoff, 'rv_actual'] *= 17
    q, _ = k1_predictions(mutated, 5)
    mask = d.year == 2019
    np.testing.assert_array_equal(p.loc[mask, list(K1)], q.loc[mask, list(K1)])
    np.testing.assert_array_equal(p.K1a_Duan, p.K1c_QLIKE)


def test_inverse_weights_only_use_matured_targets():
    d = fixture(); d['K1b_exp_s2'] = 1.05
    before = inverse_weights(d, 'K1b_exp_s2', 5)
    cut = pd.Timestamp('2019-06-03')
    d.loc[d.tend5 > cut, 'rv_actual'] *= 50
    after = inverse_weights(d, 'K1b_exp_s2', 5)
    np.testing.assert_array_equal(before[d.date <= cut], after[d.date <= cut])


def test_loyo_choice_ignores_held_year():
    q = pd.DataFrame({K1[0]: [1., 2., 3.], K1[1]: [3., 3., 1.], K1[2]: [1., 2., 3.]}, index=[2017, 2018, 2019])
    pick = winner_on(q, [2017, 2018], K1)
    q.loc[2019] = [1000, -1000, 1000]
    assert pick == winner_on(q, [2017, 2018], K1)


def test_k2_fit_ignores_evaluation_year_targets(monkeypatch, tmp_path):
    import gl3_r3_dev as dev
    monkeypatch.setattr(dev, 'YEARS', (2019,))
    monkeypatch.setattr(dev, 'OUT', tmp_path)
    d = fixture()
    a = d[['date', 'ticker']].assign(x=np.cos(np.arange(len(d))/9))
    p, _ = dev.k2_predictions(d.copy(), a, ['x'], 5)
    d.loc[d.year >= 2019, 'rv_actual'] *= 19
    q, _ = dev.k2_predictions(d, a, ['x'], 5)
    np.testing.assert_array_equal(p.K2_QLIKE_LGBM, q.K2_QLIKE_LGBM)


def test_factor_reader_skips_future_numeric_values(monkeypatch, tmp_path):
    import gl3_r3_dev as dev
    monkeypatch.setattr(dev, 'ROOT', tmp_path)
    p = tmp_path/'factors.csv'
    p.write_text('seed,step,Fv,Ft\n42,1,1.1,IGNORE\n42,7,DO_NOT_DECODE,IGNORE\n43,1,IGNORE,IGNORE\n42,6,1.2,IGNORE\n')
    d = dev.read_factors_dev(p)
    assert d.step.tolist() == [1, 6]
    assert d.Fv.tolist() == [1.1, 1.2]


def test_hac_scalar_matches_existing_dm_and_gw():
    x = np.random.default_rng(42).normal(0.1, 0.5, 500)
    assert abs(hac_cov(x, 4)[0, 0]/len(x)-nw_var(x, 4)) < 1e-15
    dm = dm_moments(x, 5); gw = gw_moments(x, 5)
    assert abs(gw['W']-dm['t']**2) < 1e-10
    assert dm_moments([1., 2.], 22)['status'] == 'insufficient_days'
    assert gw_moments(np.zeros((30, 3)), 22)['status'] == 'identical'
    np.testing.assert_allclose(holm3([0.01, 0.04, 1]), [0.03, 0.08, 1])


def test_regime_features_do_not_use_future_and_rank_previous22():
    d = fixture().rename(columns={'raw': 'rv'})
    d['rv'] = np.arange(len(d), dtype=float)+1
    d['close_RVI'] = d.rv*0.1
    a = regime_features(d)
    cut = pd.Timestamp('2020-01-01')
    d.loc[d.date > cut, ['rv', 'close_RVI']] *= -100
    b = regime_features(d)
    pd.testing.assert_frame_equal(a[a.date <= cut], b[b.date <= cut])
    assert a.rv_rank22.dropna().eq(1).all()
