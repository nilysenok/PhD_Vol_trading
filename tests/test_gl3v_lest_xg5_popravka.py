"""LEST XG5, поправка 04.12.2026 (окно full — по дате прогноза): число «по дате цели» из рядов = независимый пересчёт (QLIKE r − ln r − 1, т⁺ из панели); известный ответ владельца 0,6232 / 0,6262 / 0,6234;
85 пар с датой цели 05.01–12.01.2026; граница t⁺ = 31.12.2025 включительно; мутанты: «по дате цели выдано за по дате прогноза», «обрезка по дате цели не работает», граница строго меньше, число в файле подменено.
Прежний `--check` остаётся зелёным. Только чтение (запись — во временный каталог)."""
from __future__ import annotations

import csv
import inspect
import io
import json
import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lest_xg5 import frames, report as R, run, spec as S
from models_v2.gl3v.upr8 import evalr as E

pytestmark = pytest.mark.skipif(not (S.REZ / R.POP).exists(), reason="поправка 2026 ещё не записана")
TP_END = pd.Timestamp("2025-12-31")


@pytest.fixture(scope="module")
def st() -> dict:
    return json.loads(run.ROWS.read_text())


@pytest.fixture(scope="module")
def dat(st) -> dict:
    return R.popravka_data(st)


def mutate(module, *pairs):
    src = inspect.getsource(module)
    for old, new in pairs:
        assert src.count(old) == 1, f"в исходнике {src.count(old)} вхождений {old!r}"
        src = src.replace(old, new)
    mod = types.ModuleType(module.__name__ + "_mut")
    mod.__package__, mod.__file__ = module.__package__, module.__file__
    exec(compile(src, module.__file__, "exec"), mod.__dict__)
    return mod


def recount(fs: list, P: pd.DataFrame, by_target: bool) -> float:
    """Независимый М17 full: потери QLIKE по зёрнам усредняются на ключе (дата, бумага); окно по дате цели — строки с t⁺ ≤ 31.12.2025; бумаги — поровну."""
    def one(i: int, d: pd.DataFrame) -> pd.Series:
        r = (d["rv"] / d["f"]).where(d["rv"] > 0)  # пары с RV ≤ 0 в метрику не входят
        return (r - np.log(r) - 1.0).rename(i).to_frame().join(d[["date", "ticker"]]).set_index(["date", "ticker"])[i]
    q = [one(i, d) for i, d in enumerate(fs)]
    L = pd.concat(q, axis=1).mean(axis=1).rename("q").reset_index().merge(P, on=["date", "ticker"])
    if by_target:
        L = L[L["tp"] <= TP_END]
    return float(L.groupby("ticker")["q"].mean().mean())


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return data.load("full")[["date", "ticker", "tp5"]].rename(columns={"tp5": "tp"})


def test_by_target_boundary_known_answer_and_missing_tp_refused():
    tp = pd.DataFrame({"date": pd.to_datetime(["2025-12-24", "2025-12-29", "2025-12-30", "2025-12-30"]), "ticker": ["A", "A", "A", "B"],
                       "tp5": pd.to_datetime(["2025-12-30", "2025-12-31", "2026-01-01", "2026-01-05"])})
    fs = [pd.DataFrame({"date": tp["date"], "ticker": tp["ticker"], "rv": 1.0, "f": 1.0})]
    kept, drop = R.by_target(fs, tp)
    assert len(kept[0]) == 2 and drop == {"n": 2, "tp_min": pd.Timestamp("2026-01-01"), "tp_max": pd.Timestamp("2026-01-05")}  # t⁺ = 31.12.2025 включительно остаётся
    with pytest.raises(ValueError):
        R.with_tp(fs, tp.iloc[:2])


def test_mutant_boundary_strictly_less_is_caught():
    tp = pd.DataFrame({"date": pd.to_datetime(["2025-12-29"]), "ticker": ["A"], "tp5": pd.to_datetime(["2025-12-31"])})
    fs = [pd.DataFrame({"date": tp["date"], "ticker": tp["ticker"], "rv": 1.0, "f": 1.0})]
    mut = mutate(R, ('[m[m["tp"] <= TP_END][["date", "ticker", "rv", "f"]]', '[m[m["tp"] < TP_END][["date", "ticker", "rv", "f"]]'))
    assert len(R.by_target(fs, tp)[0][0]) == 1 and len(mut.by_target(fs, tp)[0][0]) == 0  # честная версия оставляет пару с t⁺ = 31.12.2025, мутант её теряет


def test_pairs_dropped_are_85_with_targets_05_to_12_january_2026(dat):
    d = dat["drop"]
    assert (d["n"], d["tp_min"], d["tp_max"]) == (85, pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-12")) and d["tp_max"] < pd.Timestamp("2026-03-02")


def test_numbers_equal_owner_known_answer_and_independent_recount(dat, st, panel):
    rows, ref = dat["rows"], frames.refs("full")
    xl6, i5 = S.rid("XL6", S.K1), S.rid("I5", S.K1)
    assert [round(rows[k]["tgt"], 4) for k in ("K2", xl6, i5)] == [0.6262, 0.6232, 0.6234]  # числа проверяющих: по дате цели
    got = {"K2": ref["K2"], xl6: frames.final("XL6", S.K1, "full"), i5: frames.final("I5", S.K1, "full")}
    for k, fs in got.items():
        assert rows[k]["tgt"] == pytest.approx(recount(fs, panel, True), abs=1e-9), k
        assert rows[k]["fwd"] == pytest.approx(recount(fs, panel, False), abs=1e-9), k  # по дате прогноза — то же число, что в STUPENI.csv
    stup = {r["id"]: r for r in csv.DictReader(io.StringIO((S.REZ / "STUPENI.csv").read_text(encoding="utf-8")))}
    assert (stup["LAD.XG5.XL6.К1"]["М17_full"], stup["UPR8.XG5.I5·К1"]["М17_full"]) == ("0,6228", "0,6230") and (round(rows["K2"]["fwd"], 4)) == 0.6258


def test_gate_and_selection_unchanged_and_text_says_so(dat, st):
    md = (S.REZ / R.POP).read_text(encoding="utf-8")
    assert all((x["fwd"] <= S.gate()) == (x["tgt"] <= S.gate()) for x in dat["rows"].values())
    assert "не меняется" in md and "МЕНЯЕТСЯ" not in md and "НЕТ" not in md and "0,9021" in md
    assert R.P1 in md and R.OKNO in md and "строки до 2026-01" in md and "05.01.2026–12.01.2026" in md


def test_popravka_check_is_green_and_previous_check_still_green():
    assert R.popravka_check() == [] and R.check() == []


def test_mutant_target_date_given_as_forecast_date_is_caught(monkeypatch):
    orig = R.popravka_data

    def mutant(st, tp=None):
        d = orig(st, tp)
        return {**d, "rows": {k: {**x, "fwd": x["tgt"]} for k, x in d["rows"].items()}}  # «по дате цели» выдано за «по дате прогноза»
    monkeypatch.setattr(R, "popravka_data", mutant)
    bad = R.popravka_check()
    assert any("не равно STUPENI.csv" in b for b in bad) and any("совпало" in b for b in bad) and any("не равен сборке" in b for b in bad)


def test_mutant_no_trimming_by_target_is_caught(monkeypatch):
    monkeypatch.setattr(R, "by_target", lambda fs, tp=None: (fs, {"n": 0, "tp_min": pd.Timestamp("2026-01-05"), "tp_max": pd.Timestamp("2026-01-12")}))
    bad = R.popravka_check()
    assert any("обрезка по дате цели не сработала" in b for b in bad) and any("совпало" in b for b in bad)


def test_mutant_number_substituted_in_file_is_caught(tmp_path, monkeypatch, st, dat):
    stupeni = (S.REZ / "STUPENI.csv").read_text(encoding="utf-8")
    monkeypatch.setattr(S, "REZ", tmp_path)  # запись — только во временный каталог; ROWS.json читается боевой (run.ROWS задан при импорте)
    (tmp_path / "STUPENI.csv").write_text(stupeni, encoding="utf-8")
    good = R.popravka_md(st, dat)
    (tmp_path / R.POP).write_text(good, encoding="utf-8")
    assert R.popravka_check() == []
    (tmp_path / R.POP).write_text(good.replace("0,6232", "0,6233"), encoding="utf-8")
    assert any("не равен сборке" in b for b in R.popravka_check())
