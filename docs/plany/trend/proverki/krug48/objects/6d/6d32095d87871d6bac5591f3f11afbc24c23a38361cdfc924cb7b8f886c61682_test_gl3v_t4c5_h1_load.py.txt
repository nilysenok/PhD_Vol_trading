"""Р5-C5H1, G9: кадр h1 из `T4C4H1.unit_h1_O.pkl` — только dev; QLIKE и γ не считаются."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import h1_core as C, h1_load as L, h1_steps as S

pytestmark = pytest.mark.skipif(not L.PKL.exists(), reason="нет T4C4H1.unit_h1_O.pkl")


@pytest.fixture(scope="module")
def fr():
    return L.load_h1()


def test_frame_dev_only_columns_and_scale(fr):
    assert list(fr.columns) == list(C.COLS) and len(fr) == 21454 and fr["ticker"].nunique() == 17
    assert fr["tp"].max() <= pd.Timestamp("2021-12-31") and (fr["tp"] > fr["date"]).all()
    assert fr["lf"].median() < -3.0 and np.isfinite(fr["lf"]).mean() > 0.99      # ln F, не уровни


def test_frame_refuses_beyond_dev(tmp_path, monkeypatch):
    import pickle
    key = pd.DataFrame({"date": [pd.Timestamp("2021-12-30")], "ticker": ["A"], "y": [1e-4], "tp": [pd.Timestamp("2022-01-04")]})
    p = tmp_path / "u.pkl"
    p.write_bytes(pickle.dumps({"key": key, "series": {"B0": np.array([-8.0])}}))
    with pytest.raises(RuntimeError):
        L.load_h1(p)


def test_x_defined_for_all_six_steps_on_real_frame_without_qlike(fr):
    for name in ("M1", "M1o", "M1p"):
        x = S.x_for(name, fr)
        assert x.shape == (len(fr),) and np.isfinite(x).mean() > (0.4 if name == "M1p" else 0.8)
    assert np.isfinite(S.x_for("M1w", fr, fr)).mean() > 0.8
    assert np.isfinite(S.x_for("M1wo", fr, fr)).mean() > 0.8
