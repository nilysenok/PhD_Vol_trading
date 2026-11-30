"""T3C14: PIT рядов g5, g22 (№ 102, «закрыто + 1»): известные ответы проверок по мета, мутации «h5 обучен на незакрытых парах» и «h22 с будущими парами», чтение рядов (только date, ticker, f;
геометрическое среднее зёрен, № 221 (а)). Синтетика; реальные мета читаются только в отдельном тесте на чтение."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import c2core
from models_v2.gl3v.t3c14 import fit as F, run, spec as S
from tests.gl3v_t3c14_helpers import caught, mutant

TP = pd.Series(pd.to_datetime(["2016-06-01"] * 100 + ["2017-06-01"] * 50 + ["2018-06-01"] * 30))  # закрыто к 31.12.2016: 100; к 31.12.2017: 150; к 31.12.2018: 180


def s22(year, n_fit, max_tp):
    return {"year": year, "n_fit": n_fit, "max_tp_fit": max_tp}


def test_g22_pit_known_answers_and_boundaries():
    assert F.g22_pit([s22(2019, 150, "2017-12-31")], TP) == [], "граница 31.12.(Y−2) включена: 150 закрытых пар"
    assert len(F.g22_pit([s22(2019, 151, "2017-12-29")], TP)) == 1, "n_fit больше закрытых — «закрыто + 1»"
    assert len(F.g22_pit([s22(2019, 150, "2018-01-02")], TP)) == 1, "последняя пара обучения закрыта после 31.12.(Y−2)"
    assert len(F.g22_pit([s22(2019, 151, "2018-01-02")], TP)) == 2


def test_mutations_g22_pit_boundary_and_count_caught():
    steps = [s22(2019, 151, "2018-06-01")]

    def chk(mod):
        assert len(mod.g22_pit(steps, TP)) == 2

    m1 = mutant("fit", ("cut = pd.Timestamp(y - 2, 12, 31)", "cut = pd.Timestamp(y - 1, 12, 31)"), tag="g22_closed_plus_1")
    m2 = mutant("fit", ("        if int(s[\"n_fit\"]) > closed:\n", "        if False:\n"), tag="g22_count")
    assert not caught(chk, F) and caught(chk, m1) and caught(chk, m2)


@pytest.fixture()
def pit_world(tmp_path, monkeypatch):
    """Синтетические мета рядов h5 и h22 и матрицы с датами t⁺; честные — нарушений нет."""
    pr = pd.DataFrame({"tp": TP})
    monkeypatch.setattr(c2core, "matrix2", lambda h, feat, tgt, scope: (pr,))
    h5 = tmp_path / "h5.json"
    h5.write_text(json.dumps({"models": [{"model_year": 2018, "year": 2018, "n_fit": 100}, {"model_year": 2018, "year": 2019, "n_fit": 100}]}))
    g22 = [tmp_path / f"g22_{s}.json" for s in S.SEEDS]
    for p in g22:
        p.write_text(json.dumps({"steps": [s22(2018, 100, "2016-12-30"), s22(2019, 150, "2017-12-29")]}))
    monkeypatch.setattr(S, "H5_META", {"dev": h5, "full": h5})
    monkeypatch.setattr(S, "g22_meta", lambda scope: g22)
    return h5, g22


def test_check_pit_honest_is_clean_and_each_violation_is_reported(pit_world):
    h5, g22 = pit_world
    assert F.check_pit("dev") == []
    h5.write_text(json.dumps({"models": [{"model_year": 2018, "year": 2018, "n_fit": 101}]}))  # h5 обучен на паре, закрытой позже
    bad = F.check_pit("dev")
    assert len(bad) == 1 and bad[0].startswith("h5: ") and F.check_pit("dev", ("g22",)) == []
    h5.write_text(json.dumps({"models": [{"model_year": 2020, "year": 2019, "n_fit": 1}]}))  # модель года 2020 применена в 2019
    assert len(F.check_pit("dev")) == 1
    g22[1].write_text(json.dumps({"steps": [s22(2019, 151, "2017-12-29")]}))
    assert any(b.startswith("h22 g22_43") for b in F.check_pit("dev", ("g22",)))


def test_mutations_check_pit_dropped_branches_caught(pit_world):
    h5, g22 = pit_world
    h5.write_text(json.dumps({"models": [{"model_year": 2018, "year": 2018, "n_fit": 101}]}))
    g22[0].write_text(json.dumps({"steps": [s22(2019, 151, "2017-12-29")]}))

    def chk5(mod):
        assert mod.check_pit("dev", ("g5",))

    def chk22(mod):
        assert mod.check_pit("dev", ("g22",))

    m5 = mutant("fit", ('bad += ["h5: " + b for b in f13.h5_pit(steps, pr5["tp"])]', "bad += []"), tag="no_h5")
    m22 = mutant("fit", ('bad += [f"h22 {p.name}: " + b for b in g22_pit(steps, pr22["tp"])]', "bad += []"), tag="no_h22")
    assert not caught(chk5, F) and caught(chk5, m5) and not caught(chk22, F) and caught(chk22, m22)


def test_cli_pit_returns_one_on_violation_and_zero_when_clean(pit_world, capsys):
    h5, _ = pit_world
    assert run.pit() == 0 and "нарушений PIT нет" in capsys.readouterr().out
    h5.write_text(json.dumps({"models": [{"model_year": 2018, "year": 2018, "n_fit": 999}]}))
    assert run.pit() == 1 and "НАРУШЕН" in capsys.readouterr().out


def _write(tmp_path, name, d):
    p = tmp_path / name
    d.to_parquet(p)
    return p


def test_load_g22_is_mean_of_logs_over_seeds_and_mutation_single_seed_caught(tmp_path, monkeypatch):
    keys_ = pd.DataFrame({"date": pd.to_datetime(["2017-01-03", "2017-01-04"]), "ticker": ["A", "A"]})
    ps = [_write(tmp_path, f"s{s}.parquet", keys_.assign(f=f, rv=[9.0, 9.0])) for s, f in zip(S.SEEDS, ([1.0, 2.0], [4.0, 2.0], [16.0, 2.0]))]
    monkeypatch.setattr(S, "g22_files", lambda scope: ps)
    expect = np.log([4.0, 2.0])  # геометрическое среднее 1, 4, 16 = 4; (2, 2, 2) = 2
    assert np.allclose(F.load_g22("dev")["g22"].to_numpy(), expect, atol=1e-9)
    m = mutant("fit", ("g = np.mean([np.log(d[\"f\"].to_numpy(float) + S.EPS) for d in fr], axis=0)", "g = np.log(fr[0][\"f\"].to_numpy(float) + S.EPS)"), tag="g22_one_seed")

    def chk(mod):
        assert np.allclose(mod.load_g22("dev")["g22"].to_numpy(), expect, atol=1e-9)

    assert not caught(chk, F) and caught(chk, m)


def test_load_refuses_mismatched_seed_keys_and_reads_only_three_columns(tmp_path, monkeypatch):
    k1 = pd.DataFrame({"date": pd.to_datetime(["2017-01-03", "2017-01-04"]), "ticker": ["A", "A"], "f": [1.0, 2.0]})
    ps = [_write(tmp_path, f"a{i}.parquet", k1) for i in range(3)]
    ps[2] = _write(tmp_path, "b.parquet", k1.assign(date=pd.to_datetime(["2017-01-03", "2017-01-05"])))
    monkeypatch.setattr(S, "g22_files", lambda scope: ps)
    with pytest.raises(AssertionError):
        F.load_g22("dev")
    seen = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append(k.get("columns")), real(p, *a, **k))[1])
    later = _write(tmp_path, "later.parquet", k1.assign(date=pd.to_datetime(["2022-01-10", "2022-01-11"])))
    monkeypatch.setattr(S, "H5_FILES", {"dev": ps[0], "full": later})
    F.load_g5("full")
    assert seen == [["date", "ticker", "f"]] * 2, "читаются только date, ticker, f (столбец rv содержит цели 2022 года)"


def test_load_g_merges_both_series_outer_and_leaves_gaps_nan(tmp_path, monkeypatch):
    d5 = pd.DataFrame({"date": pd.to_datetime(["2017-01-03", "2017-01-04"]), "ticker": ["A", "A"], "f": [1.0, 2.0]})
    d22 = pd.DataFrame({"date": pd.to_datetime(["2017-01-04", "2017-01-05"]), "ticker": ["A", "A"], "f": [3.0, 5.0]})
    monkeypatch.setattr(S, "H5_FILES", {"dev": _write(tmp_path, "h5.parquet", d5), "full": None})
    monkeypatch.setattr(S, "g22_files", lambda scope: [_write(tmp_path, f"g{i}.parquet", d22) for i in range(3)])
    g = F.load_g(("g5", "g22"), "dev").set_index("date")
    assert np.isnan(g.loc["2017-01-03", "g22"]) and np.isnan(g.loc["2017-01-05", "g5"]) and np.isclose(g.loc["2017-01-04", "g22"], np.log(3.0))
    assert list(F.load_g(("g5",), "dev").columns) == ["date", "ticker", "g5"]


def test_real_g_metas_exist_and_have_the_fields_pit_needs():
    """Реальные мета только читаются: поля, на которых держится проверка PIT (карточка, разд. 4)."""
    for sc in ("dev", "full"):
        d = json.loads(S.H5_META[sc].read_text())
        assert all({"model_year", "year", "n_fit"} <= set(s) for s in (d.get("steps") or d.get("models")))
        for p in S.g22_meta(sc):
            assert all({"year", "n_fit", "max_tp_fit"} <= set(s) for s in json.loads(p.read_text())["steps"])
