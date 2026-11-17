"""W12-AG, `wag_walk.run` и сборка выходов: реестр до расчёта, отказ при существующем файле, d / t_plus = S-RCK побитно, F > 0 и конечен, вложение AGe, ранние даты.
Реальная RV новых рядов не читается: `real_rv` подменён синтетической целью (seed 80510); запись — только в tmp_path (боевой `data/regen/harj_struct/W12/AG` не создаётся). Потоки ≤ 4."""
from __future__ import annotations

import runpy
import sys

import numpy as np
import pandas as pd
import pytest

import test_s18_wag_ver as V
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import wag_syn as SY
from models_v2.s18 import wag_walk as W
from test_s18_wag_ver import fr

S_RUN = 80510
REAL_RV = W.real_rv        # исходная функция: фикстура `runs` подменяет W.real_rv на время модуля


class Bomb(Exception):
    """Реальная цель прочитана до отказа."""


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Один боевой `run` ag1 и age на синтетической цели положительного мира (≈ 40 с)."""
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("wag_out")
    Y = SY.positive(fr(), S_RUN)
    mp.setattr(W, "OUT", out)
    mp.setattr(W.REG, "require", lambda team, cfg, *a, **k: None)
    mp.setattr(W, "real_rv", lambda: Y.copy())
    res = {"out": out, "Y": Y, "ag1": W.run("ag1"), "age": W.run("age")}
    yield res
    mp.undo()


def test_registry_before_any_data(monkeypatch, tmp_path):
    """Нет в реестре ALL_TRIALS — отказ до чтения данных и до записи."""
    t = tmp_path / "trials.csv"
    t.write_text("id\nW11-Z1\n", encoding="utf-8")
    orig = W.REG.require
    monkeypatch.setattr(W.REG, "require", lambda team, cfg: orig(team, cfg, trials=t))
    monkeypatch.setattr(W, "OUT", tmp_path / "o")
    monkeypatch.setattr(W, "real_rv", lambda: (_ for _ in ()).throw(Bomb("цель прочитана до реестра")))
    with pytest.raises(SystemExit):
        W.run("ag1")
    assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit):
        W.run("no_such_variant")


def test_existing_output_refused_before_data(monkeypatch, tmp_path):
    monkeypatch.setattr(W.REG, "require", lambda team, cfg, *a, **k: None)
    monkeypatch.setattr(W, "OUT", tmp_path)
    f = tmp_path / "W12-AG1.parquet"
    f.write_bytes(b"X")
    monkeypatch.setattr(W, "real_rv", lambda: (_ for _ in ()).throw(Bomb("цель прочитана при существующем выходе")))
    with pytest.raises(SystemExit):
        W.run("ag1")
    assert f.read_bytes() == b"X" and sorted(p.name for p in tmp_path.iterdir()) == ["W12-AG1.parquet"]


def test_nonfinite_or_nonpositive_f_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(W.REG, "require", lambda team, cfg, *a, **k: None)
    monkeypatch.setattr(W, "OUT", tmp_path)
    monkeypatch.setattr(W, "real_rv", lambda: SY.null(fr(), S_RUN + 1))
    monkeypatch.setattr(W, "walk", lambda Fr, var, **k: [])
    for bad in (np.nan, -1.0, np.inf):
        def asm(Fr, var, parts, layers=True, bad=bad):
            df = pd.DataFrame(dict(F=np.ones(len(Fr["d"]))))
            df.loc[5, "F"] = bad
            return df
        monkeypatch.setattr(W, "assemble", asm)
        with pytest.raises(SystemExit):
            W.run("age")
        assert list(tmp_path.iterdir()) == [], "запись при F = %r" % bad


def test_ag1_output_contract(runs):
    df, Y = runs["ag1"], runs["Y"]
    rck = pd.read_parquet(W.RCK, columns=["d", "t_plus", "C", "F", "pi"])
    assert np.array_equal(df["d"].to_numpy(), rck["d"].to_numpy()) and np.array_equal(df["t_plus"].to_numpy(), rck["t_plus"].to_numpy()), "d / t_plus ≠ S-RCK"
    assert np.array_equal(df["rv"].to_numpy(), Y) and np.array_equal(df["F0"].to_numpy(), rck["F"].to_numpy()) and np.array_equal(df["pi0"].to_numpy(), rck["pi"].to_numpy())
    assert np.array_equal(df["C_R"].to_numpy(), rck["C"].to_numpy())
    for c in ("F", "F_fr", "C", "X1", "pi"):
        assert np.isfinite(df[c]).all() and (df[c] > 0).all(), "%s не конечен или ≤ 0" % c
    f = W.OUT / "W12-AG1.parquet"
    assert f.exists() and pd.read_parquet(f).equals(df) and not (W.OUT / "W12-AG1.parquet.tmp").exists()
    for c in ("dH", "dH_ordfix", "lam", "active", "n_train", "refit_AG", "lnV_d", "neff", "kl", "wmax", "close_V", "close_RV", "a0", "a11", "w_0.01", "G_0.0001_b3"):
        assert c in df.columns, "нет колонки %s" % c
    with pytest.raises(SystemExit):
        W.run("ag1")                                   # повтор — отказ


def test_ag1_protocol_active_dates_and_fallback(runs):
    df = runs["ag1"]
    act = df["active"].to_numpy(bool)
    assert act.sum() == 1549 and df.loc[act, "d"].min() == pd.Timestamp("2020-08-03"), "окно включения"
    assert df.loc[act, "refit_AG"].nunique() == 75 and (df.loc[act, "n_train"] >= 630).all()
    assert (df.loc[act, "refit_AG"] <= df.loc[act, "d"]).all(), "переоценка из будущего"
    off = ~act | (df["lam"].fillna(0).to_numpy() == 0.0)
    assert (df.loc[off, "dH"] == 0).all() and np.array_equal(df.loc[off, "C"].to_numpy(), df.loc[off, "C_R"].to_numpy()) and np.array_equal(df.loc[off, "F_fr"].to_numpy(), df.loc[off, "F0"].to_numpy())
    assert (df.loc[~act, [f"a{j}" for j in range(12)]].to_numpy() == 0).all()
    assert (df.loc[act, "lam"].isin([0.0, 1e-2, 1e-3, 1e-4])).all() and (df.loc[act, "lam"] > 0).sum() > 100, "стенд: положительный мир не включил механизм"
    on = act & (df["lam"].to_numpy() > 0)
    assert (df.loc[on, "dH"] != 0).any() and np.isfinite(df.loc[on, "neff"]).all() and (df.loc[on, "wmax"] >= 1).all()


def test_pre_inclusion_f_equals_layers_over_c_r(runs):
    """До включения ΔH = 0 ⇒ C = C_R ⇒ F = слои над C_R (рекурсия PIT: ранние строки не видят позднего ΔH)."""
    df, Y = runs["ag1"], runs["Y"]
    F = W.frame(Y)
    lay = CL.layers(F["x"], F["CR"], F["gap"])
    inc = int(np.flatnonzero(df["active"].to_numpy(bool))[0])
    assert inc > 600 and np.array_equal(df["F"].to_numpy()[:inc], lay["F"].to_numpy()[:inc]), "F до включения ≠ слои над C_R"
    assert not np.array_equal(df["F"].to_numpy(), lay["F"].to_numpy()), "слои не пересчитаны над новым C"
    c1 = CL.layers(F["x"], df["C"].to_numpy(), F["gap"])
    assert np.array_equal(c1["F"].to_numpy(), df["F"].to_numpy()), "F ≠ слоям над C = C_R·e^{ΔH}"


def test_age_equals_srck_nest(runs):
    """W12-AGe: w ≡ 1 тем же кодом — ΔH ≡ 0, C = C_R, F_fr = F⁰ побитно, F = слои над C_R (абляция того же мира); активные даты те же."""
    df, Y = runs["age"], runs["Y"]
    assert (df["dH"] == 0).all() and np.array_equal(df["C"].to_numpy(), df["C_R"].to_numpy()) and np.array_equal(df["F_fr"].to_numpy(), df["F0"].to_numpy())
    F = W.frame(Y)
    assert np.array_equal(df["F"].to_numpy(), CL.layers(F["x"], F["CR"], F["gap"])["F"].to_numpy()), "AGe: слои над C_R ≠ F"
    assert df["active"].sum() == 1549 and (df["a0"] == 0).all()
    assert (df.loc[df["active"], "lam"] == 0.0).all() and "dH_ordfix" not in df.columns


def test_real_rv_join_equals_rck(monkeypatch):
    """Склеивание: `real_rv()` (окно M) совпадает с колонкой rv сохранённого S-RCK побитно — стык, не новый ряд."""
    r = pd.read_parquet(W.RCK)
    if "rv" not in r.columns:
        pytest.skip("в rck.parquet нет колонки rv")
    assert np.array_equal(REAL_RV(), r["rv"].to_numpy(float)), "real_rv ≠ rv S-RCK"


def test_module_main_requires_explicit_run(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["wag_walk"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("models_v2.s18.wag_walk", run_name="__main__")
    assert "--run" in str(e.value)
