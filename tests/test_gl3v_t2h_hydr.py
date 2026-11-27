"""Р3-T2H: анализ HYDR — известные ответы на синтетике и мутанты (копии модуля в scratchpad/gl3v/R3T2H/)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2h import hydr

MUT_DIR = Path(os.environ.get("T2H_MUT_DIR", "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3T2H"))


def mutant(name: str, old: str, new: str):
    """Копия `t2h/hydr.py` с одной подменой; подмена обязана найтись ровно один раз."""
    src = Path(hydr.__file__).read_text()
    assert src.count(old) == 1, (name, src.count(old))
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    p = MUT_DIR / f"hydr_mut_{name}.py"
    p.write_text(src.replace(old, new))
    spec = importlib.util.spec_from_file_location(f"hydr_mut_{name}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def syn(h_loss: float = 0.5) -> pd.DataFrame:
    """17 бумаг, годы 2017–2018, по 2 строки на бумагу-год: потеря 1,0 у 16 бумаг, h_loss у HYDR."""
    rows = []
    for k in range(17):
        t = "HYDR" if k == 3 else f"T{k:02d}"
        for y in (2017, 2018):
            for j in range(2):
                rows.append((pd.Timestamp(y, 1, 1 + j), t, y, h_loss if t == "HYDR" else 1.0 + (0.2 if y == 2018 and k == 0 else 0.0)))
    return pd.DataFrame(rows, columns=["date", "ticker", "year", "L"])


def test_contrib_sums_to_loto_minus_m17_known_answer():
    r = syn()
    q = hydr.per_ticker(r)
    lt = hydr.loto(q, 1.1)
    c = hydr.contrib(r, r["year"])
    assert abs(c["delta"].sum() - (lt["loto_hydr"] - lt["m17"])) < 1e-12
    assert abs(hydr.check_sum(r)) < 1e-12
    m17_man = (15 * 1.0 + 1.1 + 0.5) / 17  # бумага T00: потери 1,0 (2017) и 1,2 (2018) → 1,1; HYDR — 0,5; остальные 15 — 1,0
    assert abs(lt["m17"] - m17_man) < 1e-12
    assert abs(lt["loto_hydr"] - (15 + 1.1) / 16) < 1e-12 and lt["rank"] == 1


def test_loto_crossing_only_hydr_and_margin_sign():
    r = syn()
    lt = hydr.loto(hydr.per_ticker(r), 1.0)  # М17 = 0,976 < 1,0 < М17 без HYDR = 1,00625
    assert lt["cross"] == ["HYDR"] and lt["n_cross"] == 1
    assert lt["margin"] > 0 and lt["shift_hydr"] > lt["margin"]


def test_mutation_divisor_17_instead_of_16_caught():
    m = mutant("div17", "/ (len(n) - 1)", "/ len(n)")
    r = syn()
    assert abs(hydr.contrib(r, r["year"])["delta"].sum() - (hydr.loto(hydr.per_ticker(r), None)["loto_hydr"] - hydr.per_ticker(r).mean())) < 1e-12
    bad = m.contrib(r, r["year"])["delta"].sum() - (hydr.loto(hydr.per_ticker(r), None)["loto_hydr"] - hydr.per_ticker(r).mean())
    assert abs(bad) > 1e-4


def test_mutation_loto_includes_the_ticker_itself_caught():
    m = mutant("loto17", "(s - x) / (len(q) - 1)", "(s - x) / len(q)")
    q = hydr.per_ticker(syn())
    assert abs(m.loto(q, None)["loto_hydr"] - hydr.loto(q, None)["loto_hydr"]) > 1e-3


def test_window_group_edges():
    r = pd.DataFrame({"date": pd.to_datetime(["2021-12-31", "2022-01-01", "2022-02-28", "2022-03-01", "2020-05-05"]), "ticker": "X", "L": 1.0})
    r["year"] = r["date"].dt.year
    g = hydr.window_group(r).tolist()
    assert g == ["прочие даты", hydr.SHOCK_LABEL, hydr.SHOCK_LABEL, "2022, кроме янв.–фев.", "2020"]


def test_mutation_window_edge_caught():
    m = mutant("win", 'pd.Timestamp("2022-02-28")', 'pd.Timestamp("2022-03-31")')
    r = pd.DataFrame({"date": pd.to_datetime(["2022-03-15"]), "ticker": "X", "L": 1.0})
    r["year"] = 2022
    assert hydr.window_group(r).iloc[0] != m.window_group(r).iloc[0]


def test_shock_known_answer_and_sign():
    d = pd.DataFrame({"date": pd.to_datetime(["2022-01-10"] * 2), "ticker": ["A", "B"], "rv": [4.0, 1.0], "rv_m0": [1.0, 1.0], "e": [np.log(2.0), np.log(1.0)], "L": [1.0, 2.0]})
    s = hydr.shock(d)
    assert abs(s.loc["A", "tgt"] - np.log(4.0)) < 1e-12 and abs(s.loc["A", "fc"] - np.log(2.0)) < 1e-12  # прогноз = цель − ошибка
    assert abs(s.loc["B", "fc"]) < 1e-12


def test_real_t2_full_numbers_match_saved_tables():
    r = hydr.rows("t2", 22)
    lt = hydr.loto(hydr.per_ticker(r), 1.100)
    assert abs(lt["m17"] - 1.075545) < 5e-7 and lt["cross"] == ["HYDR"] and lt["rank"] == 1  # M17_ALL.csv: 1.075545
    assert abs(hydr.check_sum(r)) < 1e-12
    assert len(r["ticker"].unique()) == 17 and r["year"].max() == 2025 and (r["rv"] > 0).all()


@pytest.mark.parametrize("key", ["t2", "T2U.Kv", "t1_final", "t3", "T3c3.F3"])
def test_hydr_is_lowest_loss_ticker_for_every_series(key):
    assert hydr.loto(hydr.per_ticker(hydr.rows(key, 22)), None)["rank"] == 1
