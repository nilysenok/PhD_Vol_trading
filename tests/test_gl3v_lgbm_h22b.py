"""H22B (H22-3): известный ответ на синтетике и обязательные мутанты. Данных проекта не читает, в сеть не ходит, пишет только в tmp_path."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22b import leak, rel, run, sloy, train

EPS = rel.EPS
NT = 14


def make_pairs(n_days=2000, start="2014-06-09", seed=0) -> pd.DataFrame:
    """Панель пар: NT бумаг, y = exp(a_i + m_t + шум), t⁺ = дата +22 торговых строки бумаги."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days + 22)
    a = rng.normal(0, 0.5, NT)
    m = np.cumsum(rng.normal(0, 0.05, len(days)))
    rows = []
    for i in range(NT):
        y = np.exp(-8 + a[i] + m + rng.normal(0, 0.1, len(days)))
        rows.append(pd.DataFrame({"date": days[:n_days], "ticker": f"T{i:02d}", "y": y[22:22 + n_days], "tp": days[22:22 + n_days], "rv": y[:n_days]}))
    pr = pd.concat(rows, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    return pr


@pytest.fixture(scope="module")
def pr():
    return make_pairs()


EDGE = pd.Timestamp(2018, 12, 31)


def test_rel_target_known_answer(pr):
    z = rel.train_target(pr, EDGE)
    sub = pr.loc[z.index]
    ly = np.log(sub["y"] + EPS)
    assert (sub["tp"] <= EDGE).all() and z.notna().all()
    assert np.abs(z.groupby(sub["tp"]).mean()).max() < 1e-12  # цель центрирована по бумагам даты цели
    assert np.allclose(z, ly - ly.groupby(sub["tp"]).transform("mean"))


def test_rel_target_small_group_is_nan(pr):
    small = pr[pr["ticker"] < "T10"]  # 10 бумаг < 12
    assert rel.train_target(small, EDGE).isna().all()


def _t_dle_D(pr, edge):  # мутант: пары по d ≤ D вместо t⁺ ≤ D, среднее по дате d
    sub = pr[pr["date"] <= edge]
    ly = pd.Series(np.log(sub["y"].to_numpy() + EPS), index=sub.index)
    return ly - ly.groupby(sub["date"]).transform("mean")


def test_mutant_target_d_le_D_caught(pr):
    assert leak.target_pit(rel.train_target, pr, EDGE)
    assert not leak.target_pit(_t_dle_D, pr, EDGE)


SP = {"split": "P", "esy": 1, "ntrees": [30], "boost": "gbdt", "hp": {}, "hp_by_year": {}, "metric": "l2"}


def test_split_honest_and_mutants_caught(pr):
    Y = 2019
    assert all(leak.split_ok(lambda p, y: train.split_fit(p, y, SP), pr, Y).values())
    prev_block = lambda p, y: p.index[p["tp"] <= pd.Timestamp(y - 1, 12, 31)].to_numpy()  # блок Y−1 в обучении
    emb_one = lambda p, y: p.index[p["date"] <= pd.Timestamp(y - 2, 12, 31)].to_numpy()  # эмбарго по дате, а не по t⁺ (1 вместо 22)
    r = leak.split_ok(prev_block, pr, Y)
    assert not r["tp_edge"] and not r["no_block_prev"]  # пары года Y−1 по дате в обучении
    assert not leak.split_ok(emb_one, pr, Y)["tp_edge"]  # строки конца Y−2 имеют t⁺ в Y−1


def _panel(n_days=400):
    pr = make_pairs(n_days=n_days, seed=3)
    df = pr[["date", "ticker", "rv"]].copy()
    rng = np.random.default_rng(5)
    for c in rel.OWN:
        if c != "rv":
            df[c] = rng.normal(size=len(df))
    return df


def test_rel_features_pit_and_mutant_next_day_caught():
    df = _panel()
    d0 = df["date"].iloc[len(df) // 2]
    assert leak.feat_pit(rel.rel_features, df, d0)

    def mut(d):  # признак дня d берётся с днём d+1
        r, ok, lm = rel.rel_features(d)
        return r.groupby(d["ticker"]).shift(-1), ok, lm

    assert not leak.feat_pit(mut, df, d0)


def test_rel_features_centered_by_date():
    df = _panel(300)
    r, ok, _ = rel.rel_features(df)
    assert ok.all() and np.abs(r.groupby(df["date"]).mean()).max().max() < 1e-12


def _frame_f3(n=40):
    rng = np.random.default_rng(1)
    d = np.repeat(pd.bdate_range("2019-01-01", periods=n), NT)
    return pd.DataFrame({"date": d, "ticker": np.tile([f"T{i:02d}" for i in range(NT)], n), "lf": rng.normal(-8, 1, n * NT), "z": rng.normal(0.3, 1, n * NT)})


def test_market_identity_and_mutant_uncentered_caught():
    f = _frame_f3()
    lf, z, d = f["lf"], f["z"], f["date"]
    ok = rel.combine(lf, z, d)
    assert leak.identity_max(ok, lf, d) <= 1e-12
    assert leak.identity_max(lf.groupby(d).transform("mean") + z, lf, d) > 1e-3  # мутант: ẑ не центрирован


def test_combine_small_date_and_missing_zhat_fall_back_to_f3():
    f = _frame_f3(3)
    z = f["z"].copy()
    z.iloc[0] = np.nan
    out = rel.combine(f["lf"], z, f["date"])
    first = f["date"] == f["date"].iloc[0]
    assert np.array_equal(out[first].to_numpy(), f["lf"][first].to_numpy())
    thin = f[f["ticker"] < "T08"]  # 8 бумаг < 12
    assert np.array_equal(rel.combine(thin["lf"], thin["z"], thin["date"]).to_numpy(), thin["lf"].to_numpy())


def test_permutation_in_blocks_and_mutant_shift0_caught(pr):
    z = rel.train_target(pr, EDGE).dropna()
    grp = pr.loc[z.index, "tp"].to_numpy()
    rng = lambda: np.random.default_rng(0)
    assert leak.perm_ok(rel.perm_in_blocks, z.to_numpy(), grp, rng())
    assert not leak.perm_ok(lambda z_, g_, r_: np.array(z_, copy=True), z.to_numpy(), grp, rng())  # сдвиг 0


def test_fit_step_recovers_relative_target_and_keeps_market(pr):
    """Признак = относительная цель + малый шум: ẑ восстанавливает её; ln F = M_d + ẑ сохраняет рынок."""
    rng = np.random.default_rng(2)
    z_all = np.log(pr["y"] + EPS)
    z_all = z_all - z_all.groupby(pr["tp"]).transform("mean")
    X = np.column_stack([z_all.to_numpy() + rng.normal(0, 0.05, len(pr)), rng.normal(size=len(pr))])
    ok = np.ones(len(pr), bool)
    p = {"n_estimators": 80, "learning_rate": 0.1, "num_leaves": 8, "min_child_samples": 20, "random_state": 1, "n_jobs": 1, "verbose": -1}
    r = train.fit_step(pr, X, ok, 2020, 42, sp={**SP, "ntrees": [80]}, params=p)
    te = r["test"]
    truth = z_all.loc[pr["date"].dt.year == 2020].to_numpy()
    assert np.corrcoef(te["zhat"], truth)[0, 1] > 0.9
    assert r["meta"]["max_tp_fit"] <= "2018-12-31"
    lf3 = pd.Series(np.random.default_rng(4).normal(-8, 1, len(te)), index=te.index)
    out = rel.combine(lf3, te["zhat"], te["date"])
    assert leak.identity_max(out, lf3, te["date"]) <= 1e-12


def test_fit_step_refuses_steps_from_2022(pr):
    with pytest.raises(SystemExit):
        train.fit_step(pr, np.zeros((len(pr), 2)), np.ones(len(pr), bool), 2022, 42)


def test_slice_w0_equals_f3_and_keeps_market_for_any_w():
    f = _frame_f3(30)
    D = pd.DataFrame({"date": f["date"], "ticker": f["ticker"], "f": np.exp(f["lf"]), "lm252": f["z"]})
    assert np.array_equal(sloy.xs_ln(D, 0.0).to_numpy(), np.log(D["f"]).to_numpy())
    for w in (0.375, 1.0):
        x = sloy.xs_ln(D, w)
        assert leak.identity_max(x, np.log(D["f"]), D["date"]) <= 1e-12
    noanchor = D.assign(lm252=D["lm252"] + D["date"].dt.dayofyear * 0 + np.where(D["ticker"] == "T00", 5.0, 0.0))
    assert not np.allclose(sloy.xs_ln(noanchor, 1.0), sloy.xs_ln(D, 1.0))  # якорь действует


def test_unknown_flag_refused():
    with pytest.raises(SystemExit) as e:
        run.main(["--bogus"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e2:
        run.main([])
    assert e2.value.code not in (0, None)
