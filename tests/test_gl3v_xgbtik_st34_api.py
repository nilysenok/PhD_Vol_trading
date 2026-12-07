"""st34: загрузчик рядов (запись с sha256, отказ при порче, переадресация `st` и прежних имён на `st31_ryad`), имена, таблица dev (ширина ≤ 60 знаков, состав строк), счёт строк по годам."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_synt as S, st31_engine as E31, st31_ryad as R31, st34_dev as D, st34_engine as E, st34_ryad as R

PS = S.synthetic_panel(tickers=("AAA", "BBB"), seed=3, spike=("AAA", "2019-06-12", "jump", 1e6))


def test_names_and_parse():
    assert E.NAMES == ("lpc62k", "lpc62g", "lpc62m", "l0c62g", "lxc62g", "lxc62m", "lpceg")
    assert [E.parse(n) for n in E.NAMES] == [("p", "62", "k"), ("p", "62", "g"), ("p", "62", "m"), ("0", "62", "g"), ("x", "62", "g"), ("x", "62", "m"), ("p", "e", "g")]
    with pytest.raises(ValueError):
        E.parse("lp62g")


def test_api_write_load_and_sha_guard(tmp_path):
    out = R.write_all(PS, tmp_path, ("lpc62g", "lxc62m"))
    assert len(out) == 6 and len(list(tmp_path.glob("*.parquet"))) == 6 and len(list(tmp_path.glob("*.sha256"))) == 6
    fr = R.load_opora("lxc62m", 5, tmp_path)
    assert list(fr.columns) == ["ticker", "date", "h", "f", "opora", "repl", "yakor", "pravilo", "n_par"] and len(fr) == len(PS)
    pd.testing.assert_frame_equal(fr, R.build(PS, "lxc62m", 5)[0], check_exact=True)
    assert R.check_all(PS, tmp_path, ("lpc62g", "lxc62m"))
    f = R31.path("lpc62g", 5, tmp_path)
    f.write_bytes(f.read_bytes() + b"x")  # порча файла
    with pytest.raises(ValueError):
        R.load_opora("lpc62g", 5, tmp_path)
    assert not R.check_all(PS, tmp_path, ("lpc62g",))
    with pytest.raises(FileNotFoundError):
        R.load_opora("lpceg", 1, tmp_path)
    with pytest.raises(ValueError):  # чужое имя — отказ той же функцией круга 10
        R.load_opora("xyz", 1, tmp_path)


def test_old_names_and_st_are_redirected_to_st31():
    for v in ("st", "lp62g", "l062k"):
        pd.testing.assert_frame_equal(R.load_opora(v, 5), R31.load_opora(v, 5))


def test_clip_counts_by_year_only_rows():
    c = R.clip_counts(PS, "lpceg", 5, old=E31.forecast(PS, "lpeg", 5)[0])  # отличие от `lpeg` круга 10 не больше числа строк с ограниченным скачком (на боевой панели — `--sverka`)
    assert set(c) == set(range(2014, 2023)) and all(len(v) == 3 for v in c.values())
    assert sum(v[1] for v in c.values()) > 0 and all(d <= b <= a for a, b, d in c.values())


def test_dev_table_width_and_rows(tmp_path):
    ex = {"exp": 0.3, "T2a": 0.28, "T2b": 0.29}
    m = {n: {h: dict(ex) for h in (1, 5, 22)} for n in D.REFS}
    m["p1"] = {h: {"exp": 0.29} for h in (1, 5, 22)}
    rows = D.table_rows(m)
    assert len(rows) == 2 + 5 * len(D.REFS) and D.REFS == E.NAMES + ("st",) and len(D.REFS) == 8
    D.write_table(rows, tmp_path)
    md = (tmp_path / "OPORY_K11_dev.md").read_text().splitlines()
    assert max(len(x) for x in md) <= 60
    got = list(csv.reader(open(tmp_path / "OPORY_K11_dev.csv")))
    assert got[0] == ["pokazatel", "h1", "h5", "h22", "sred"] and got[1][0] == "K14 dev" and got[-1][0] == "st exp/K14"
    assert got[5][0] == "lpc62k / K14" and float(got[5][1]) == pytest.approx(0.28 / 0.29, abs=1e-4)  # lpc62k / K14 в лучшей форме (T2a)
