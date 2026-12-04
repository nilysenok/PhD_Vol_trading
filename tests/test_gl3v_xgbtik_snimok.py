"""xgbtik: снимок матрицы — отсечка по дате при чтении, цели, признаки не сдвинуты в будущее, ±inf → NaN; мутанты."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import snimok as S0

COLS, OWN = ["rv", "o1", "e1", "e2"], ["rv", "o1"]
LAST = pd.Timestamp("2015-02-27")


def fixtures(tmp_path, after=None):
    """Значения кодируют день: rv = 1 + i, o1 = 10 i, e1 = 100 i, e2 = 1000 i (i — номер дня бумаги). after: подмена значений с даты."""
    days = pd.bdate_range("2015-01-01", "2015-04-30")
    own, pit = [], []
    for t, shift in (("AAA", 0), ("BBB", 5)):
        i = np.arange(len(days)) + shift
        d = pd.DataFrame({"date": days, "ticker": t, "rv": 1.0 + i, "o1": 10.0 * i, "e1": 100.0 * i, "e2": 1000.0 * i})
        d.loc[d["date"] == "2015-01-20", "e2"] = np.inf
        d.loc[d["date"] == "2015-01-21", "e2"] = -np.inf
        if after is not None:
            d.loc[d["date"] > after, ["rv", "o1", "e1", "e2"]] = -7.0
        own.append(d[["date", "ticker", "rv", "o1"]].assign(date=lambda x: x["date"].dt.date))
        pit.append(d[["date", "ticker", "e1", "e2"]])
    po, pp = tmp_path / "own.parquet", tmp_path / "pit.parquet"
    pd.concat(own).to_parquet(po)
    pd.concat(pit).to_parquet(pp)
    return po, pp


def props(s, tmp_path):
    po, pp = fixtures(tmp_path)
    seen, orig = [], pd.read_parquet

    def spy(*a, **k):  # строки позже отсечки не должны быть материализованы при чтении ни одного файла
        d = orig(*a, **k)
        seen.append(pd.to_datetime(d["date"]).max())
        return d
    pd.read_parquet = spy
    try:
        df = s.build_panel(po, pp, LAST, COLS, OWN)
    finally:
        pd.read_parquet = orig
    assert len(seen) == 2 and max(seen) <= LAST, f"прочитаны даты после отсечки: {seen}"
    assert df["date"].max() <= LAST and len(df) == 2 * len(pd.bdate_range("2015-01-01", LAST))
    for t, g in df.groupby("ticker"):
        i = (g["rv"] - 1.0).to_numpy() - (5 if t == "BBB" else 0)
        assert np.allclose(g["o1"], 10 * (i + (5 if t == "BBB" else 0))) and np.allclose(g["e1"], 100 * (i + (5 if t == "BBB" else 0)))
        assert np.allclose(g["y5"].iloc[:-5], g["rv"].iloc[5:]) and g["y5"].iloc[-5:].isna().all()  # цель = RV дня t+5; хвост без цели
        assert (g["tp5"].iloc[:-5].to_numpy() == g["date"].iloc[5:].to_numpy()).all()
    assert df.loc[df["date"].isin(pd.to_datetime(["2015-01-20", "2015-01-21"])), "e2"].isna().all()  # ±inf → NaN


def silent(s, tmp_path):
    """Подмена значений после даты D не меняет признаки до D и цели, закрытые до D."""
    D = pd.Timestamp("2015-02-10")
    a = s.build_panel(*fixtures(tmp_path / "a"), LAST, COLS, OWN)
    b = s.build_panel(*fixtures(tmp_path / "b", after=D), LAST, COLS, OWN)
    ea, eb = a[a["date"] <= D].reset_index(drop=True), b[b["date"] <= D].reset_index(drop=True)
    assert ea[COLS].equals(eb[COLS]), "признаки до D изменились от подмены значений после D"
    done = ea["tp5"] <= D
    assert ea.loc[done, "y5"].equals(eb.loc[done, "y5"])


@pytest.fixture
def dirs(tmp_path):
    for n in ("a", "b", "p"):
        (tmp_path / n).mkdir()
    return tmp_path


def test_snapshot_known_answer(tmp_path):
    props(S0, tmp_path)


def test_snapshot_future_does_not_matter(dirs):
    silent(S0, dirs)


@pytest.mark.parametrize("old,new", [
    ("df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)", 'df[cols] = df.groupby("ticker")[cols].shift(-1).replace([np.inf, -np.inf], np.nan)'),  # признаки на день вперёд
    ('filters=[("date", "<=", last.date())]', "filters=None"),  # собственные признаки после отсечки
    ('filters=[("date", "<=", last)]', "filters=None"),  # внешние признаки после отсечки
    ("replace([np.inf, -np.inf], np.nan)", "replace([np.inf], np.nan)"),  # -inf остаётся
])
def test_snapshot_mutants_caught(dirs, old, new):
    pkg = H.mutant(dirs, "snimok.py", old, new)
    s = H.mod(pkg, "snimok")
    with pytest.raises(Exception):
        props(s, dirs / "p")
        silent(s, dirs)
