"""Р6-K8A, K8-0: кадры C8 — sha архивных единиц (отказ при подмене), ключи, y, dev ≤ 2021-12-31, известные М17, живой FIX не читается. Тесты автора; мутанты — у тестировщика."""
import hashlib
import pickle

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import inputs as I7
from models_v2.gl3v.t4c8 import inputs as I

KNOWN = {  # М17 dev: ARH8 разд. 2, карточки C8 разд. 1, C7_DEV
    1: dict(lb0=0.2725, llin=0.2733, lf0=0.2836, ll=0.2781),
    5: dict(lb0=0.3682, lf0=0.3708, ll=0.3678, lx=0.3797),
    22: dict(lb0=0.5265, lf0=0.5308, lx=0.5358, ll=0.5265, lm=0.5109),
}


def m17(fr, col):
    r = fr["y"].to_numpy() / np.exp(fr[col].to_numpy())
    return fr.assign(q=r - np.log(r) - 1.0).groupby("ticker")["q"].mean().mean()


def test_pin_is_sha_of_real_unit_files_and_load_ok():
    for name, sha in I.PIN_UNITS.items():
        assert hashlib.sha256((I.T4 / name).read_bytes()).hexdigest() == sha
        assert "series" in I.load_unit(name)


def test_wrong_pin_refused_with_message(monkeypatch):
    name = "T4C7H1.unit_h1_O.pkl"
    monkeypatch.setitem(I.PIN_UNITS, name, "0" * 64)
    with pytest.raises(I.NotFrozen, match="sha256"):
        I.load_unit(name)
    with pytest.raises(I.NotFrozen):
        I.frame(1)


def test_substituted_file_refused_before_unpickle(monkeypatch, tmp_path):
    name = "T4C7H1.unit_h1_O.pkl"
    bomb = pickle.dumps({"series": {}, "key": None})
    (tmp_path / name).write_bytes(bomb)
    monkeypatch.setattr(I, "T4", tmp_path)
    with pytest.raises(I.NotFrozen):
        I.load_unit(name)
    monkeypatch.setitem(I.PIN_UNITS, name, hashlib.sha256(bomb).hexdigest())
    assert I.load_unit(name) == {"series": {}, "key": None}  # sha совпал — читается ровно эти байты


def test_unit_outside_pin_refused():
    with pytest.raises(I.NotFrozen, match="нет в PIN"):
        I.load_unit("T4C7H22.unit_h22_O.pkl")


@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_frame_dev_bounds_keys_and_published_qlike(h):
    fr = I.frame(h)
    assert fr["date"].max() <= I.DEV_END and fr["tp"].max() <= I.DEV_END and (fr["tp"] > fr["date"]).all() and (fr["y"] > 0).all()
    assert fr["ticker"].nunique() == 17 and not fr.duplicated(["date", "ticker"]).any()
    assert np.array_equal(fr["lm"].to_numpy(), 0.5 * (fr["lx"].to_numpy() + fr["ll"].to_numpy()))
    n5, n7 = I.SOURCES[h]
    key = I.load_unit(n7 or n5)["key"].reset_index(drop=True)
    assert len(fr) == len(key) and (fr["date"].to_numpy() == pd.to_datetime(key["date"]).to_numpy()).all()
    assert (fr["ticker"].to_numpy() == key["ticker"].to_numpy()).all() and np.allclose(fr["y"], key["y"], rtol=1e-9, atol=0)
    for col, want in KNOWN[h].items():
        assert m17(fr, col) == pytest.approx(want, abs=5e-4), (h, col)


def test_components_are_the_archive_series_bitwise():
    fr = I.frame(1)
    u5, u7 = I.load_unit("T4C5H1.unit_h1_O.pkl"), I.load_unit("T4C7H1.unit_h1_O.pkl")
    assert np.array_equal(fr["lb0"].to_numpy(), np.asarray(u5["series"]["B0"], float)) and np.array_equal(fr["lb0"].to_numpy(), np.asarray(u7["series"]["B0"], float))
    assert np.array_equal(fr["llin"].to_numpy(), np.asarray(u7["series"]["LIN"], float))
    f5 = I.frame(5)
    assert np.array_equal(f5["lanc"].to_numpy(), np.asarray(I.load_unit("T4C7H5.unit_h5_O.pkl")["series"]["ANC"], float)) and np.array_equal(f5["lb0"].to_numpy(), f5["lanc"].to_numpy())
    f22 = I.frame(22)
    assert np.allclose(f22["lb0"], f22["ll"], rtol=0, atol=1e-12)  # h22: B0 = резерв LightGBM = канал L


def test_frame_equals_c7_frame_without_live_fix(monkeypatch):
    def boom(h):
        raise AssertionError("живой FIX прочитан")
    monkeypatch.setattr(I7, "live_versions", boom)
    fr = I.frame(1)  # живой FIX не читается: boom не сработал
    monkeypatch.setattr(I7, "live_versions", lambda h: [])
    ref = I7.frame(1, "dev")
    assert len(ref) == len(fr)
    for mine, theirs in (("lf0", "lk"), ("lx", "lx"), ("ll", "ll"), ("y", "y")):
        assert np.array_equal(fr[mine].to_numpy(), ref[theirs].to_numpy())


def test_key_mismatch_between_unit_and_c7_refused(monkeypatch):
    real = I.c7_frame
    monkeypatch.setattr(I, "c7_frame", lambda h: real(h).assign(y=lambda d: d["y"] * 1.001))
    with pytest.raises(I.SpecMismatch, match="y кадра"):
        I.frame(1)
    monkeypatch.setattr(I, "c7_frame", lambda h: real(h).iloc[:-1])
    with pytest.raises(I.SpecMismatch):
        I.frame(1)


def test_f0_of_unit_must_match_core(monkeypatch):
    real = I.c7_frame
    monkeypatch.setattr(I, "c7_frame", lambda h: real(h).assign(lf0=lambda d: d["lf0"] + 1e-6))
    with pytest.raises(I.SpecMismatch, match="F⁰"):
        I.frame(1)


def test_unit_key_beyond_dev_refused():
    k = pd.DataFrame({"date": [pd.Timestamp("2021-12-30")], "ticker": ["A"], "tp": [pd.Timestamp("2022-01-04")], "y": [1.0]})
    with pytest.raises(I.SpecMismatch, match="dev"):
        I._key({"key": k}, "u")


def test_non_ln_series_refused():
    with pytest.raises(I.SpecMismatch, match="не ln"):
        I._series({"series": {"B0": np.array([0.3, 0.4])}}, "u", 2)
    with pytest.raises(I.SpecMismatch, match="длина"):
        I._series({"series": {"B0": np.array([-8.0])}}, "u", 2)


def test_cli_requires_check_flag_and_writes_nothing():
    with pytest.raises(SystemExit):
        I.main([])
    with pytest.raises(ValueError):
        I.frame(3)
