"""HARJ-DEFEKT, реальная панель (только чтение): выходы в `docs/plany/harj/DEFEKT/` равны пересборке; числа выходов равны независимому пересчёту; `--check` ничего не пишет; сверка с `harj_k2` (SKAN.csv круга 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_defekt import __main__ as cli, run

pytestmark = pytest.mark.skipif(not (run.OUT / "PARY.csv").exists(), reason="выходы ещё не записаны")


@pytest.fixture(scope="module")
def built():
    return run.build()


def test_files_equal_rebuild():
    assert run.check() == []


def test_check_writes_nothing(tmp_path, capsys):
    out = tmp_path / "нет"
    assert run.check(out) == ["PARY.csv", "SKAN_17.csv", "PRAVILO.md"] and not out.exists()
    before = {f.name: f.stat().st_mtime_ns for f in run.OUT.iterdir()}
    assert cli.main(["--check"]) == 0 and capsys.readouterr().out.strip() == "ok"
    assert before == {f.name: f.stat().st_mtime_ns for f in run.OUT.iterdir()}
    assert cli.main(["--bad"]) == 2


def test_numbers_equal_recount(built):
    """Независимый пересчёт из панели: дефектных дней, пар по h, окна и цель IRAO."""
    p = built["p"]
    r = np.log(p["close"] / p.groupby("ticker")["close"].shift(1)).abs()
    assert int((r > np.log(5)).sum()) == 1
    pary = pd.read_csv(run.OUT / "PARY.csv", parse_dates=["дата_t", "дата_цели", "дефектный_день"])
    assert pary.groupby("горизонт").size().to_dict() == {1: 23, 5: 23, 22: 23} and set(pary["бумага"]) == {"IRAO"}
    d = p[p["ticker"] == "IRAO"]["date"].reset_index(drop=True)
    j = int(d[d == pd.Timestamp("2015-01-20")].index[0])
    for h in (1, 5, 22):
        g = pary[pary["горизонт"] == h]
        assert set(g["дата_t"]) == {d[j - h]} | {d[j + k] for k in range(22)}
        assert set(g["дата_цели"]) == {d[j]} | {d[j + k + h] for k in range(22)}
    first = (run.OUT / "PRAVILO.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("Итог: дней-дефектов по правилу |ln(close_t/close_(t−1))| > ln 5 — 1; кандидатов сверх правила — ")


def test_matches_k2_skan_csv():
    k2 = pd.read_csv(run.K2_SKAN, comment="#")
    day = k2[k2["вид"] == "день"].iloc[0]
    assert (day["бумага"], day["дата"]) == ("IRAO", "2015-01-20")
    assert set(k2[(k2["вид"] == "пары") & (k2["якорь"].astype(str) == "2017")]["исключено"]) == {23}


def test_k2_keys_equal(built):
    assert built["k2"][1]["равны"] and built["k2"][5]["равны"] and built["k2"][1]["n"] == built["k2"][5]["n"] == 23


def test_no_2026_dates_printed():
    for name in ("PARY.csv", "SKAN_17.csv", "PRAVILO.md"):
        assert "2026-" not in (run.OUT / name).read_text(encoding="utf-8")
