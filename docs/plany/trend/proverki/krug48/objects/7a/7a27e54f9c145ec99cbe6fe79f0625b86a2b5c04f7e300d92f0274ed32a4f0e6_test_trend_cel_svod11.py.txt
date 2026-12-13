"""Л36: сводка (знак разработки и ворот) с точками последнего круга реестра и двойниками `exd` круга 11 (в реестр не входят)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "trend"))
import cel_run as R  # noqa: E402
import cel_svod as SV  # noqa: E402

REESTR = pd.DataFrame({"name": ["a3", "a4", "b3+dv", "b4+dv", "b3+exd"], "sharpe": [0.5, 0.4, -0.2, 0.3, 0.1], "krug": [1, 1, 11, 11, 11]})


def row(num, s3, s4, v3, v4):
    return {"num": str(num), "s3": s3, "s4": s4, "S3_sharpe": str(v3), "S4_sharpe": str(v4)}


ROWS = [row(1, "a3", "a4", 0.7, -0.1), row(2, "b3+dv", "b4+dv", -0.5, 0.2)]


def test_last_round_points_counted_in_sign_match():
    cnt, bad = SV.sign_rows(REESTR, ROWS)
    assert cnt["S3"] == (2, 2) and cnt["S4"] == (1, 2) and cnt["вместе"] == (3, 4) and cnt["пары (обе)"] == (1, 2)
    assert bad == ["a4"]


def test_registry_cut_before_last_round_fails():
    old = REESTR[REESTR["krug"] <= 10]                     # мутация: реестр читается до круга 10
    with pytest.raises(KeyError):
        SV.sign_rows(old, ROWS)


def test_exd_twin_without_registry_row_not_counted_but_registry_twin_is():
    rows = ROWS + [row(3, "b3+exd", "b4+exd", 0.3, 0.4)]   # S3-двойник в реестре есть, S4-двойника нет
    cnt, _ = SV.sign_rows(REESTR, rows)
    assert cnt["S3"] == (3, 3) and cnt["S4"] == (1, 2) and cnt["пары (обе)"] == (1, 2)


def test_missing_non_twin_point_still_raises():
    with pytest.raises(KeyError):
        SV.sign_rows(REESTR, [row(1, "zz3", "a4", 0.1, 0.1)])


def test_read_reestr_all_takes_last_round_from_file():
    df = SV.read_reestr_all()
    raw = pd.read_csv(R.REESTR, usecols=["krug"])
    assert len(df) == len(raw) and df["krug"].max() == raw["krug"].max()
