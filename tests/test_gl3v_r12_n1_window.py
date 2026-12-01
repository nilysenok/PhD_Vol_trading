"""Р9-N1b (класс № 223 а): ряды N1 `_dev` / `_full` получают `files_by_window` при заморозке; окна читателя STAT не смешиваются."""
import pandas as pd
import pytest

from models_v2.gl3v.common import fix_h_s12 as S12
from models_v2.gl3v.stat import series as sser


def _years(frames) -> set:
    return {int(y) for f in frames for y in f["date"].dt.year.unique()}


def _write(p, years):
    d = pd.DataFrame({"date": pd.to_datetime([f"{y}-03-01" for y in years]), "ticker": "SBER", "rv": 1.0, "f": 1.0})
    d.to_parquet(p)


def _fbw(dev, full):
    return {"dev": [[str(dev)]], "full": [[str(full)]]}


def test_synthetic_window_without_fbw_mixes_windows_and_with_fbw_does_not(tmp_path):
    dev, full = tmp_path / "X_dev.parquet", tmp_path / "X_full.parquet"
    _write(dev, [2019, 2020, 2021])
    _write(full, [2019, 2020, 2021, 2022, 2023, 2024, 2025])
    series = {str(dev): "a", str(full): "b"}
    honest = {"h": 22, "kl": "KL0", "series": series, "files_by_window": _fbw(dev, full)}
    assert _years(sser.version_frames(honest, "dev")) == {2019, 2020, 2021}
    assert {2022, 2023, 2024, 2025} <= _years(sser.version_frames(honest, "full"))
    mutant = {k: v for k, v in honest.items() if k != "files_by_window"}  # мутант: версия без files_by_window
    assert _years(sser.version_frames(mutant, "dev")) != {2019, 2020, 2021}  # окно dev смешано с full — ловится


def test_real_n1_freezes_files_by_window_and_windows_are_separate():
    if not all(p.exists() for p in S12.HJ22_FILES):
        pytest.skip("нет рядов N1")
    _, files, _, _, extra = S12._hj22(22)
    fbw = extra["files_by_window"]
    assert fbw == {"dev": [[S12.frz.rel(files[0])]], "full": [[S12.frz.rel(files[1])]]}
    v = {"h": 22, "kl": "KL0", "series": {S12.frz.rel(p): "x" for p in files}, "files_by_window": fbw}
    assert max(_years(sser.version_frames(v, "dev"))) <= 2021
    assert {2022, 2023, 2024, 2025} <= _years(sser.version_frames(v, "full"))
