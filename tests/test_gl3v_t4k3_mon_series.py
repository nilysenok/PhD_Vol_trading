"""K3-0, мутанты M1 (вложение dev-части MON), M2 (геом. среднее трёх зёрен), M8, M13 (запись рядов); известный ответ HS22′. Синтетика, реестр и каталоги — временные."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t4k3 import frame as F, mon_full as MF, reg as R
from tests.gl3v_t4k3_helpers import make_key, make_mon, no_real_registry_writes  # noqa: F401

P = {i: (str(n) * 64)[:64] for n, i in enumerate(R.IDS)}


def _series(n_dev=40, n_all=60, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2021-01-04", periods=n_all)
    df = pd.DataFrame({"date": np.repeat(d, 2), "ticker": np.tile(["A", "B"], n_all), "rv": np.exp(rng.normal(-8, 0.1, 2 * n_all)), "f": np.exp(rng.normal(-8, 0.1, 2 * n_all))})
    return df, df.iloc[: 2 * n_dev].reset_index(drop=True)


@pytest.fixture
def env(tmp_path, monkeypatch, no_real_registry_writes):  # noqa: F811
    monkeypatch.setattr(keys, "data_sha", lambda: "d" * 64)
    reg = R.Reg(tmp_path / "REESTR.csv", tmp_path / "K3_RUN.json")
    reg.register(params=P, code=R.code_sha())
    out, t3 = tmp_path / "out", tmp_path / "t3"
    out.mkdir()
    t3.mkdir()
    full, dev = _series()
    for s in R.SEEDS:
        dev.to_parquet(t3 / f"T3c11.M22.h22.s{s}.parquet")
    calls = []

    def stub(fc):
        def f(cfg, seed, scope):
            calls.append((seed, scope))
            return fc.copy(), None, [{"year": 2021}], ["x"]
        return f
    return dict(reg=reg, out=out, t3=t3, full=full, dev=dev, stub=stub, calls=calls)


def _run(e, fc, seed=42, reg=None):
    return MF.run(seed, reg or e["reg"], e["out"], e["t3"], forecast=e["stub"](fc))


# ---- M1: dev-часть full побитно равна T3c11.M22

def test_m1_dev_part_bitwise_ok_writes_series_and_meta(env):
    p = _run(env, env["full"])
    assert p.exists() and R.mon_meta(42, env["out"]).exists()
    meta = pd.read_json(R.mon_meta(42, env["out"]), typ="series")
    assert meta["dev_rows_bitwise"] == len(env["dev"]) and meta["code_sha"] == env["reg"].load()["code_sha"]


def test_m1_one_ulp_in_dev_part_refused_nothing_written(env):
    bad = env["full"].copy()
    bad.loc[5, "f"] = np.nextafter(bad.loc[5, "f"], 1.0)
    with pytest.raises(R.Refusal):
        _run(env, bad)
    assert not R.mon_file(42, env["out"]).exists() and not R.mon_meta(42, env["out"]).exists()


def test_m1_missing_dev_rows_and_changed_rv_refused(env):
    with pytest.raises(R.Refusal):
        _run(env, env["full"].iloc[2:].reset_index(drop=True))
    bad = env["full"].copy()
    bad.loc[3, "rv"] *= 1.0001
    with pytest.raises(R.Refusal):
        _run(env, bad)
    assert not list(env["out"].iterdir())


def test_m1_check_dev_part_known_answer_counts_rows():
    full, dev = _series()
    assert MF.check_dev_part(full, dev) == len(dev)


# ---- M2: геом. среднее трёх зёрен, не одно зерно

def test_m2_geo_mean_known_answer_and_single_seed_mutation():
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp("2021-01-04"), "A")], names=["date", "ticker"])
    s = [pd.Series([np.exp(v)], index=idx) for v in (1.0, 2.0, 6.0)]
    assert np.isclose(MF.geo_mean(s).iloc[0], 3.0)
    assert not np.isclose(np.log(s[0].iloc[0]), 3.0), "мутант: одно зерно"
    with pytest.raises(R.Refusal):
        MF.geo_mean(s[:2])
    with pytest.raises(R.Refusal):
        MF.geo_mean(s[:2] + [pd.Series([1.0], index=idx.set_levels(["B"], level=1))])


def test_m2_mon_ln_reads_all_three_seed_files(env):
    for s, k in zip(R.SEEDS, (1.0, 1.1, 1.3)):
        env["full"].assign(f=env["full"]["f"] * k).to_parquet(R.mon_file(s, env["out"]))
    got = MF.mon_ln(env["out"])
    ref = np.log(env["full"].set_index(["date", "ticker"])["f"]) + np.mean(np.log([1.0, 1.1, 1.3]))
    assert np.allclose(got.to_numpy(), ref.to_numpy(), atol=1e-12)
    R.mon_file(44, env["out"]).unlink()
    with pytest.raises(Exception):
        MF.mon_ln(env["out"])


# ---- M8 / M13: регистрация и отказ перезаписи

def test_m8_unregistered_run_refused_before_forecast_is_called(env, tmp_path):
    other = R.Reg(tmp_path / "R2.csv", tmp_path / "RUN2.json")
    with pytest.raises(R.Refusal):
        _run(env, env["full"], reg=other)
    assert env["calls"] == [] and not list(env["out"].iterdir())


def test_m8_run_key_without_registry_pair_refused(env):
    env["reg"].path.write_text("")                       # ключ RUN есть, строки в реестре нет — расчёт не начат
    with pytest.raises(R.Refusal):
        _run(env, env["full"])
    assert env["calls"] == [] and not list(env["out"].iterdir())


def test_m13_second_run_refused_files_unchanged(env):
    p = _run(env, env["full"])
    before = (p.read_bytes(), R.mon_meta(42, env["out"]).read_bytes())
    with pytest.raises(R.Refusal):
        _run(env, env["full"])
    assert (p.read_bytes(), R.mon_meta(42, env["out"]).read_bytes()) == before and len(env["calls"]) == 1


def test_wrong_seed_refused(env):
    with pytest.raises(R.Refusal):
        _run(env, env["full"], seed=41)


# ---- frame.write: известный ответ, M8, M13

def _fkey():
    key = make_key(n=300)
    return key, make_mon(key)


def test_frame_write_ok_then_second_write_refused(env):
    key, mon = _fkey()
    paths = F.write(env["reg"], env["out"], key, mon)
    assert all(p.exists() for p in paths)
    hp = pd.read_parquet(paths[0])
    assert len(hp) == len(key) and np.array_equal(hp["lnf"].to_numpy(), F.build(key, mon)["HS22p"].to_numpy())
    g = pd.read_parquet(paths[1])
    assert len(g) == int(key["dev"].sum()) and g["mbar"].iloc[0] == 0.0
    before = [p.read_bytes() for p in paths]
    with pytest.raises(R.Refusal):
        F.write(env["reg"], env["out"], key, mon)
    assert [p.read_bytes() for p in paths] == before


def test_frame_write_unregistered_writes_nothing(env, tmp_path):
    key, mon = _fkey()
    with pytest.raises(R.Refusal):
        F.write(R.Reg(tmp_path / "R3.csv", tmp_path / "RUN3.json"), env["out"], key, mon)
    assert not list(env["out"].iterdir())


def test_frame_write_known_answer_mutation_wrong_weights_in_key_refused(env):
    key, mon = _fkey()
    bad = key.assign(HS22=0.5 * key["lx"] + 0.5 * key["P5"])      # ключ собран с весами ½/½: при MON := F3 HS22′ ≢ HS22
    with pytest.raises(R.Refusal):
        F.write(env["reg"], env["out"], bad, mon)
    assert not list(env["out"].iterdir())


def test_build_refuses_when_mon_missing_in_key_rows():
    key, mon = _fkey()
    with pytest.raises(R.Refusal):
        F.build(key, mon.iloc[1:])
