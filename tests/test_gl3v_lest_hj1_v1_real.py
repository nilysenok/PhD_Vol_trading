"""LEST HJ1, В1-Ж348: числа таблицы владельцу равны независимому пересчёту из рядов (pandas, QLIKE = r − ln r − 1), выбор E2 пересчитывается правилом из STUPENI.csv, пороги устойчивости ступень не отсекают
(E2 не проходит кризис 2020 по В2, но выбрана), прежние выходы не тронуты (sha по git — в GATES_V1.md). Мутант «знак сравнения с R9 перевёрнут» ловится. Только чтение."""
from __future__ import annotations

import csv
import inspect
import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lest_hj1 import v1, v1_out, spec as S

V1 = S.REZ / "V1"
pytestmark = pytest.mark.skipif(not (V1 / "TABLICA_VLADELTSU.csv").exists(), reason="выходы V1 ещё не записаны")


def _csv(p) -> list:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("# ")))


@pytest.fixture(scope="module")
def fr():
    return v1.frames()


@pytest.fixture(scope="module")
def tab() -> dict:
    return {r["key"]: r for r in _csv(V1 / "TABLICA_VLADELTSU.csv")}


def q(d: pd.DataFrame) -> pd.Series:
    d = d[d["rv"] > 0]
    r = d["rv"] / d["f"]
    return r - np.log(r) - 1.0


def joined(cand: pd.DataFrame, ref: pd.DataFrame, base: pd.DataFrame, w: str) -> pd.DataFrame:
    """Общие строки (date, ticker) кандидата, ссылки и опоры K1E1 (она даёт tp); окно dev — цель ≤ 31.12.2021, full — цель ≤ 31.12.2025; год — по дате прогноза."""
    k = base[["date", "ticker", "tp"]]
    m = k.merge(cand[["date", "ticker", "rv", "f"]], on=["date", "ticker"]).merge(ref[["date", "ticker", "rv", "f"]].rename(columns={"rv": "rv2", "f": "f2"}), on=["date", "ticker"])
    m = m[(m["rv"] > 0) & (m["rv2"] > 0) & (pd.to_datetime(m["tp"]) <= pd.Timestamp("2021-12-31" if w == "dev" else "2025-12-31"))].copy()
    r1, r2 = m["rv"] / m["f"], m["rv2"] / m["f2"]
    m["a"], m["b"], m["year"] = r1 - np.log(r1) - 1.0, r2 - np.log(r2) - 1.0, pd.to_datetime(m["date"]).dt.year
    return m


def worse(m: pd.DataFrame) -> tuple:
    t = m.groupby("ticker")[["a", "b"]].mean()
    y = m.groupby(["year", "ticker"])[["a", "b"]].mean().groupby("year").mean()
    return int((t["a"] > t["b"]).sum()), len(t), int((y["a"] > y["b"]).sum()), len(y)


def test_selected_is_e2_by_rule_from_stupeni_csv_and_first_line(tab):
    rows = _csv(S.REZ / "STUPENI.csv")
    lad = [{"n": int(r["n"]), "name": r["name"], "d": r["d"] == "да", "w": r["w"] == "да", "m": r["m"] == "да", "J": r["J"] == "да", "reest_years": 2, "m17_full": float(r["m17_full"])} for r in rows]
    assert v1.choose(lad, S.gate()) == "E2"
    assert (V1 / "REZULTAT_V1.md").read_text(encoding="utf-8").splitlines()[0].startswith("Выбрана по В1-Ж348: E2 (UPR12.HJ1.E2)")
    e2 = next(r for r in rows if r["name"] == "E2")
    assert e2["b2_pass"] == "нет" and e2["crisis_pass"] == "нет"  # В2 ступень отсекает, В1-Ж348 — нет: пороги устойчивости не участвуют
    assert e2["admitted"] == "да" and float(tab["E2"]["m17_full"]) == pytest.approx(float(e2["m17_full"]), abs=1e-8)


@pytest.mark.parametrize("key", ["E2", "K1E1", "DJ"])
def test_m17_of_ladder_steps_equal_independent_recount(tab, key):
    for w, ys in (("dev", range(2017, 2022)), ("full", range(2017, 2026))):
        d = pd.read_parquet(S.series_path(key, w))
        d = d[d["rv"] > 0].assign(q=q(d), year=lambda x: pd.to_datetime(x["date"]).dt.year)
        want = float(d[d["year"].isin(list(ys))].groupby("ticker")["q"].mean().mean())
        assert float(tab[key][f"m17_{w}"]) == pytest.approx(want, abs=1e-8)


@pytest.mark.parametrize("key", ["E2", "K1E1", "R9", "FINAL", "DJ"])
def test_worse_counts_equal_independent_recount(fr, tab, key):
    for ref, col in (("R9", "R9"), ("K1E1", "K1E1")):
        for w in v1.W:
            got = (tab[key][f"worse_vs_{col}_tickers_{w}_of17"], tab[key][f"worse_vs_{col}_years_{w}_of{5 if w == 'dev' else 9}"])
            if key == ref:
                assert got == ("—", "—")
                continue
            t, nt, y, ny = worse(joined(fr[key][w], fr[ref][w], fr["K1E1"][w], w))
            assert got == (f"{t}/{nt}", f"{y}/{ny}"), (key, ref, w)


def test_stability_columns_equal_independent_recount_and_do_not_cut(fr, tab):
    for key in ("E2", "R9", "DJ"):
        for w, ny in (("dev", 5), ("full", 9)):
            m = joined(fr[key][w], fr["K1E1"][w], fr["K1E1"][w], w)
            t = m.groupby("ticker")[["a", "b"]].mean()
            y = m.groupby(["year", "ticker"])[["a", "b"]].mean().groupby("year").mean()
            assert int(((100 * (t["a"] / t["b"] - 1)) > 1.0).sum()) == int(tab[key][f"ref_tickers_over1_{w}_of17"])
            assert int(((100 * (y["a"] / y["b"] - 1)) > 1.0).sum()) == int(tab[key][f"ref_years_over1_{w}_of{ny}"])
    assert float(tab["E2"]["ref_crisis2020_pct"]) > 1.0 and tab["E2"]["role"].startswith("выбор по В1-Ж348")  # кризис не пройден — ступень не отсечена


def test_reproduction_command_is_green():
    assert v1_out.cmd_check() == []


def test_mutant_flipped_sign_vs_r9_is_caught(fr):
    src = inspect.getsource(v1)
    old = '"worse_t": int((T["a"] > T["b"]).sum())'
    assert src.count(old) == 1
    mod = types.ModuleType("v1_mut")
    mod.__package__, mod.__file__ = v1.__package__, v1.__file__
    exec(compile(src.replace(old, '"worse_t": int((T["a"] < T["b"]).sum())'), v1.__file__, "exec"), mod.__dict__)
    honest, mut = v1.pair(fr["DJ"]["dev"], fr["R9"]["dev"], "dev"), mod.pair(fr["DJ"]["dev"], fr["R9"]["dev"], "dev")
    assert honest["worse_t"] == 17 and mut["worse_t"] == 0  # DJ хуже R9 на всех 17 бумагах; мутант это скрывает — таблица владельцу пересчитана независимо (тест выше)


def test_frames_stop_at_2025_and_prior_outputs_exist():
    fr = v1.frames()
    for k, d in fr.items():
        assert pd.to_datetime(d["full"]["date"]).max() <= pd.Timestamp("2025-12-31"), k
    assert (S.REZ / "STUPENI.csv").exists() and (S.REZ / "REZULTAT.md").exists()
