"""Р4-TAB3: схема ряда гибрида h1 (`T4C4K.full_h1`): явный столбец прогноза f_F, понятный отказ на неизвестной схеме."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.tab3 import load


def _hyb(tmp_path):
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-03", "2020-01-03"]), "ticker": ["AFLT", "SBER"], "rv": [4e-4, 2e-4],
                      "tp": pd.to_datetime(["2020-01-06"] * 2), "f_H": [3e-4, 3e-4], "f_X": [3.5e-4, 3e-4], "f_L": [3.6e-4, 2.5e-4],
                      "f_B0": [3.6e-4, 2.5e-4], "f_F": [3.9e-4, 2.1e-4], "f_D1r": [3.6e-4, 2.5e-4], "f_C1k": [9e-4, 9e-4]})
    p = tmp_path / "T4C4K.full_h1.parquet"
    d.to_parquet(p, index=False)
    return p


def test_hybrid_h1_schema_takes_f_F_not_other_channels(tmp_path):
    (fr,) = load.read_frames(_hyb(tmp_path))
    assert list(fr.columns) == ["date", "ticker", "rv", "f"]
    assert np.allclose(fr["f"], [3.9e-4, 2.1e-4])  # f_F, а не f_H / f_L / f_C1k


def test_real_hybrid_h1_m17_own_keys_and_table_rows_computed():
    """Реальный ряд T4C4K.full_h1: М17 на своих 39 488 ключах = 0,3689 (H1_FIX_KEYS.md); в TAB_ITOG_3.8_63 три метрики посчитаны."""
    import csv

    from models_v2.gl3v.tab3 import calc, metr, spec

    from gl3v_fixt7_indep import m17_of

    path = spec.DATA / "T4/T4C4K.full_h1.parquet"  # ряд ЗАКРЫТОГО цикла 4 (схема f_F); канал гибрида действующего выпуска (блок `hybrid` манифеста) — не он (Р7-T8)
    keys, ls = calc._own(load.read_frames(path))
    assert len(keys) == 39488 and round(metr.m17_of(keys, ls), 4) == round(m17_of(pd.read_parquet(path), "f_F", "full"), 4)  # число — независимый пересчёт из файла, не константа
    rows = [r for r in csv.DictReader(open(spec.TAB / "TAB_ITOG_3.8_63.csv", encoding="utf-8")) if r["модель"] == "Гибрид" and r["h"] == "1"]
    assert len(rows) == 3 and all(r["статус"] == "посчитано" and float(r["значение"]) > 0 for r in rows)


def test_unknown_schema_is_refused_with_message(tmp_path):
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-03"]), "ticker": ["AFLT"], "rv": [4e-4], "pred": [3e-4]})
    p = tmp_path / "x.parquet"
    d.to_parquet(p, index=False)
    with pytest.raises(load.NoSeries, match="столбца прогноза"):
        load.read_frames(p)
