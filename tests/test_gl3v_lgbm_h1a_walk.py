"""В2-H1A: проход. Блок остановки не в обучении (№ 99), пары по t⁺ ≤ D (№ 142), шаги только 2017–2021, ключ (Д5), отказ перезаписи — без обучения."""
import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1a import feats, guard, walk
from models_v2.gl3v.t3 import eng


def _pairs():
    """Синтетические пары одной бумаги 2014–2021: date — рабочие дни, tp — следующий рабочий день."""
    d = pd.bdate_range("2014-01-01", "2021-12-30")
    return pd.DataFrame({"date": d[:-1], "tp": d[1:], "ticker": "A"}).reset_index(drop=True)


@pytest.mark.parametrize("Y", guard.YEARS)
def test_real_split_is_honest_on_synthetic_pairs(Y):
    pr = _pairs()
    fit, es, test, _ = eng.make_split(pr, Y, walk.spec())
    assert walk.split_problems(pr, fit, es, test, Y) == []
    assert pr.loc[es, "date"].dt.year.eq(Y - 1).all() and pr.loc[test, "date"].dt.year.eq(Y).all()


def test_mutant_es_block_in_training_caught():
    pr = _pairs()
    fit, es, test, _ = eng.make_split(pr, 2019, walk.spec())
    bad = walk.split_problems(pr, np.union1d(fit, es), es, test, 2019)
    assert any("№ 99" in b for b in bad)


def test_mutant_pairs_by_date_instead_of_t_plus_caught():
    pr = _pairs()
    Y = 2019
    fit, es, test, _ = eng.make_split(pr, Y, walk.spec())
    by_d = pr.index[pr["date"] <= pd.Timestamp(Y - 2, 12, 31)].to_numpy()  # последняя пара года Y−2 имеет t⁺ в Y−1
    assert len(by_d) == len(fit) + 1
    assert any("№ 142" in b for b in walk.split_problems(pr, by_d, es, test, Y))


def test_fit_steps_refuses_dishonest_split_and_late_years(monkeypatch):
    pr = _pairs()
    inp = (pr, np.zeros((len(pr), 2)), np.zeros(len(pr)), np.zeros(len(pr)), np.ones(len(pr), bool), [])
    with pytest.raises(guard.DevError):
        walk.fit_steps(inp, inp[1], 42, 1, years=(2017, 2022))
    real = eng.make_split
    monkeypatch.setattr(eng, "make_split", lambda p, Y, s: (lambda f, e, t, r: (np.union1d(f, e), e, t, r))(*real(p, Y, s)))
    with pytest.raises(guard.DevError):
        walk.fit_steps(inp, inp[1], 42, 1, years=(2019,))


def test_years_beyond_2021_refused():
    for bad in ((2022,), (2017, 2022), ()):
        with pytest.raises(guard.DevError):
            guard.check_years(bad)
    assert guard.check_years(guard.YEARS) == guard.YEARS


def _frame():
    d = pd.bdate_range("2019-01-01", periods=10)
    return pd.DataFrame({"date": d, "ticker": "A", "vol20": 1.0, "vol60": 2.0, "lx": 3.0, "lx5": 4.0})


def test_key_tracks_every_input(monkeypatch):
    monkeypatch.setattr(walk.keys, "data_sha", lambda: "d")
    F = _frame()
    fp = feats.fingerprint(F, feats.GROUPS["BOTH"])
    k0 = walk.key_of("BOTH", 42, feats.GROUPS["BOTH"], None, fp)
    assert k0 == walk.key_of("BOTH", 42, feats.GROUPS["BOTH"], None, fp)
    assert k0 != walk.key_of("BOTH", 43, feats.GROUPS["BOTH"], None, fp)  # seed
    assert k0 != walk.key_of("BOTH", 42, feats.GROUPS["VOL"], None, fp)  # столбцы
    assert k0 != walk.key_of("BOTH", 42, feats.GROUPS["BOTH"], 252, fp)  # лаг контроля
    assert k0 != walk.key_of("BOTH", 42, feats.GROUPS["BOTH"], None, feats.fingerprint(F.assign(lx=9.0), feats.GROUPS["BOTH"]))  # значения признаков
    monkeypatch.setattr(walk.keys, "data_sha", lambda: "other")
    assert k0 != walk.key_of("BOTH", 42, feats.GROUPS["BOTH"], None, fp)  # данные


def test_second_write_with_other_key_is_refused_same_key_is_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(walk, "OUT", tmp_path)
    monkeypatch.setattr(walk.keys, "data_sha", lambda: "d")
    F = _frame()
    names = feats.GROUPS["VOL"]
    key = walk.key_of("VOL", 42, names, None, feats.fingerprint(F, names))
    pq = walk.series_path("VOL", 42)
    pd.DataFrame({"x": [1]}).to_parquet(pq)
    pq.with_suffix(".json").write_text(json.dumps({"key": key}))
    assert walk.run_series("VOL", 42, names, F=F, ext=tmp_path) == "cached"
    pq.with_suffix(".json").write_text(json.dumps({"key": "чужой"}))
    with pytest.raises(FileExistsError):
        walk.run_series("VOL", 42, names, F=F, ext=tmp_path)
    with pytest.raises(FileExistsError):  # тот же ряд с другим лагом контроля — другой ключ
        pq.with_suffix(".json").write_text(json.dumps({"key": key}))
        walk.run_series("VOL", 42, names, F=F, lag=252, ext=tmp_path)
