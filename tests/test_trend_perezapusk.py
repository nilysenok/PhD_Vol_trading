"""Л3: сверка перезапуска с сохранённым — известный ответ на синтетике и мутации."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "trend"))
import perezapusk_lib as L  # noqa: E402


def _frame(pos, ticker="X", strat="S3_Donchian", appr="A"):
    d = pd.date_range("2023-01-02", periods=len(pos), freq="B")
    pos = np.asarray(pos, dtype=float)
    return pd.DataFrame({"date": d, "strategy": strat, "tf": "daily", "ticker": ticker, "approach": appr,
                         "test_year": 2023, "position": pos, "daily_gross_return": pos * 0.01})


POS = [0, 1, 1, 0, -1, -1, 0, 1, 1, 1]


def _row(summ):
    return summ.iloc[0]


def test_identical_series_share_one():
    _, s, by = L.compare(_frame(POS), _frame(POS))
    r = _row(s)
    assert r["share_same"] == 1.0 and r["max_dpos"] == 0 and r["max_dret"] == 0
    assert r["n"] == 10 and r["only_new"] == 0 and r["only_old"] == 0
    assert by["n_diff"].sum() == 0


def test_known_difference_three_days_flipped():
    new = list(POS)
    new[1], new[4], new[8] = 0, 1, -1  # 1->0 (dpos 1), -1->1 (dpos 2), 1->-1 (dpos 2)
    _, s, by = L.compare(_frame(new), _frame(POS))
    r = _row(s)
    assert abs(r["share_same"] - 0.7) < 1e-12
    assert r["max_dpos"] == 2
    assert abs(r["max_dret"] - 0.02) < 1e-12
    assert by["n_diff"].sum() == 3


def test_mutation_position_shifted_one_day_is_caught():
    old = _frame(POS)
    new = old.copy()
    new["position"] = new["position"].shift(1).fillna(0.0)  # мутация: позиция сдвинута на день
    new["daily_gross_return"] = new["position"] * 0.01
    _, s, _ = L.compare(new, old)
    assert _row(s)["share_same"] < 1.0 and _row(s)["max_dpos"] > 0


def test_missing_dates_reported_not_hidden():
    old = _frame(POS)
    new = old.iloc[:-2]
    _, s, _ = L.compare(new, old)
    r = _row(s)
    assert r["only_old"] == 2 and r["n"] == 8 and r["share_same"] == 1.0


def test_split_by_ticker_and_year():
    old = pd.concat([_frame(POS, "X"), _frame(POS, "Y")], ignore_index=True)
    new = old.copy()
    new.loc[(new["ticker"] == "Y") & (new.index % 10 == 3), "position"] = 1.0
    _, _, by = L.compare(new, old)
    assert by[by["ticker"] == "X"]["n_diff"].sum() == 0
    assert by[by["ticker"] == "Y"]["n_diff"].sum() == 1


def test_duplicate_keys_counted():
    old = _frame(POS)
    new = pd.concat([old, old.iloc[:1]], ignore_index=True)
    meta, _, _ = L.compare(new, old)
    assert meta["dup_new"] == 1 and meta["dup_old"] == 0


def test_exec_shas_known_answer_and_content_sensitive(tmp_path):
    import perezapusk as P
    for n in P.EXEC_FILES:
        (tmp_path / n).write_bytes(b"abc")
    abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert P.exec_shas(tmp_path) == {n: abc for n in P.EXEC_FILES}
    (tmp_path / P.EXEC_FILES[0]).write_bytes(b"abd")                      # мутация: правка файла меняет sha
    got = P.exec_shas(tmp_path)
    assert got[P.EXEC_FILES[0]] != abc and got[P.EXEC_FILES[1]] == abc


def test_exec_shas_of_commit_c22a_match_recorded_values(tmp_path):
    import subprocess
    import perezapusk as P
    for n in P.EXEC_FILES:
        src = subprocess.run(["git", "show", f"c22a4b367:moex_volatility/scripts/{n}"], cwd=L.ROOT, capture_output=True)
        if src.returncode:
            import pytest
            pytest.skip("коммит c22a4b367 недоступен")
        (tmp_path / n).write_bytes(src.stdout)
    got = P.exec_shas(tmp_path)
    assert got["strategies_walkforward_v4.py"].startswith("4ed96c72") and got["strategies_walkforward.py"].startswith("85fe8568")


def test_run_meta_contains_script_shas():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "trend" / "perezapusk.py").read_text(encoding="utf-8")
    assert '"scripts_sha256": exec_shas(scripts)' in src                   # запись sha в meta_run_*.json при запуске
