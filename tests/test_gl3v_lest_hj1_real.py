"""LEST HJ1: сквозная сверка записанных рядов и выходов (после `--run`): независимый пересчёт М17 dev и full из файлов рядов (pandas, QLIKE = r − ln r − 1), окна (2026 нет), порядок «регистрация раньше рядов»,
воспроизведение K1E1 движком листа, решение В2 из STUPENI.csv. Только чтение; расчёт ступеней здесь не запускается, кроме контрольного пересчёта опоры K1E1 (dev) для сверки с сохранённым рядом."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lest_hj1 import ctl, out, reg, run, spec as S

pytestmark = pytest.mark.skipif(not (S.REZ / "STUPENI.csv").exists(), reason="расчёт листа ещё не выполнен")


def rows() -> dict:
    with open(S.REZ / "STUPENI.csv", newline="", encoding="utf-8") as f:
        return {r["name"]: r for r in csv.DictReader(line for line in f if not line.startswith("# "))}


def m17_of(name: str, window: str) -> float:
    d = pd.read_parquet(S.series_path(name, window))
    d = d[d["rv"] > 0]
    r = d["rv"] / d["f"]
    d = d.assign(q=r - np.log(r) - 1.0, year=pd.to_datetime(d["date"]).dt.year)
    ys = range(2017, 2022) if window == "dev" else range(2017, 2026)
    return float(d[d["year"].isin(list(ys))].groupby("ticker")["q"].mean().mean())


@pytest.mark.parametrize("name", [s.name for s in S.ALL])
def test_m17_recomputed_independently_from_series_files(name):
    st = rows()[name]
    assert m17_of(name, "dev") == pytest.approx(float(st["m17_dev"]), abs=1e-7)
    assert m17_of(name, "full") == pytest.approx(float(st["m17_full"]), abs=1e-7)


def test_windows_no_2026_and_dev_targets_before_2022():
    for s in S.ALL:
        dev, full = (pd.read_parquet(S.series_path(s.name, w)) for w in ("dev", "full"))
        assert pd.to_datetime(dev["tp"]).max() <= pd.Timestamp("2021-12-31") and pd.to_datetime(full["tp"]).max() <= pd.Timestamp("2025-12-31")
        assert pd.to_datetime(full["date"]).max() <= pd.Timestamp("2025-12-31") and pd.to_datetime(dev["date"]).min() >= pd.Timestamp("2017-01-01")
        assert len(dev) == 21454 and len(full) == 39475


def test_registration_before_series_and_results_present_once():
    assert reg.check() == [] and run.cmd_series_check() == [] and out.check() == []
    assert reg.counts()["reg"] == 12 and reg.counts()["res"] == 12


def test_base_k1e1_reproduced_bitwise_by_sheet_engine_dev():
    c = ctl.recompute("K1E1", "dev")
    assert c["ok"] and c["max_rel_f"] == 0.0 and c["n_common"] == c["n_stored"] == 21454


def test_decision_from_table_is_k1e1_because_e2_fails_crisis_only():
    t = rows()
    e2 = t["E2"]
    assert e2["gate_pass"] == e2["tickers_pass"] == e2["years_pass"] == "да" and e2["crisis_pass"] == "нет" and e2["b2_pass"] == "нет"
    assert t["K1E1"]["b2_pass"] == "да"
    with open(S.REZ / "RESHENIE.csv", newline="", encoding="utf-8") as f:
        dec = {r["criterion"]: r for r in csv.DictReader(line for line in f if not line.startswith("# "))}
    assert dec["В2"]["step"] == "K1E1" and dec["В1"]["step"] == "DJ" and dec["В2"]["influences_choice"] == "да" and dec["В1"]["influences_choice"].startswith("нет")


def test_non_admitted_steps_never_selected():
    t = rows()
    assert [n for n, r in t.items() if r["admitted"] == "да"] == ["E2", "K1E1"]
    with open(S.REZ / "RESHENIE.csv", newline="", encoding="utf-8") as f:
        dec = {r["criterion"]: r for r in csv.DictReader(line for line in f if not line.startswith("# "))}
    assert t[dec["В2"]["step"]]["admitted"] == "да"
