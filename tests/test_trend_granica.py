"""Л3: граница данных 27.02.2026 — ряды обрезаются сразу при чтении."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "trend"))
import perezapusk_lib as L  # noqa: E402


def _series():
    d = pd.to_datetime(["2026-02-26", "2026-02-27", "2026-03-02", "2026-03-03", "2026-12-01"])
    return pd.DataFrame({"ticker": "X", "date": d, "close": [1.0, 2.0, 3.0, 4.0, 5.0]})


def _fake_swf(tmp_path):
    _series().to_parquet(tmp_path / "ohlcv_daily_full.parquet")
    vp = _series().rename(columns={"close": "sigma_h1"})
    vp.to_parquet(tmp_path / "vpred_aligned.parquet")
    return SimpleNamespace(DATA_DIR=tmp_path)


def test_clip_date_keeps_boundary_and_drops_after():
    out = L.clip_date(_series(), "date")
    assert out["date"].max() == pd.Timestamp("2026-02-27")
    assert len(out) == 2


def test_load_inputs_never_returns_dates_after_cutoff(tmp_path):
    daily, vpred = L.load_inputs(_fake_swf(tmp_path))
    assert daily["date"].max() <= L.CUTOFF and vpred["date"].max() <= L.CUTOFF
    assert len(daily) == 2 and len(vpred) == 2


def test_mutation_clip_removed_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "clip_date", lambda df, col, cutoff=L.CUTOFF: df)
    daily, _ = L.load_inputs(_fake_swf(tmp_path))
    assert daily["date"].max() > L.CUTOFF  # без обрезки позже границы видны ряды — тест выше упал бы


def test_cutoff_is_27_feb_2026():
    assert L.CUTOFF == pd.Timestamp("2026-02-27")
