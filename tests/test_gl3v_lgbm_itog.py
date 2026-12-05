"""Лист В1-ITOG: свёртки QLIKE по годам и бумагам — известный ответ на синтетике, мутанты, CLI, граница дат (без сети и без рядов на диске)."""
from __future__ import annotations

import csv
import json
from fractions import Fraction

import pandas as pd
import pytest

from models_v2.gl3v.common import m17
from models_v2.gl3v.lgbm_itog import __main__ as cli
from models_v2.gl3v.lgbm_itog import calc, load, refs, render, tables

YEARS = (2019, 2020, 2022)
SESSION_IDS = ("H1-5.VOL", "H22-2.S3", "H22-11.ENS", "H22-18.ENSK1", "H1-5.OBA", "H5-7.SREZ", "H22-11.ENS.K", "H22-18.ENSK1.K")  # + итоговые версии после ворот № 5–8 (В14-ITOG)


def _frame():
    """17 бумаг, три года, разное число строк (у T16 в 2020 — одна): общая синтетика `m17._syn` с ручным расчётом на дробях."""
    rows = m17._syn(YEARS)
    cnt: dict = {}
    recs = []
    for t, y, a, _ in rows:
        j = cnt.setdefault((t, y), 0)
        cnt[(t, y)] += 1
        recs.append({"ticker": t, "year": y, "a": float(a), "date": pd.Timestamp(y, 1, 1) + pd.Timedelta(days=j), "rv": 1.0})
    return rows, pd.DataFrame(recs)


def _truth(rows):
    Q, M, D2, D1 = m17._exact(rows, YEARS)
    ya = sum(m17._exact(rows, (y,))[1] for y in YEARS) / len(YEARS)
    return {"m17": float(M), "years_a": float(ya), "years_b": float(D1), "rows": float(D2)}


def _same(a: dict, b: dict) -> bool:
    return all(abs(a[k] - b[k]) < 1e-12 for k in b)


def test_known_answer_four_numbers_equal_manual_fractions_and_differ():
    rows, L = _frame()
    t = _truth(rows)
    s = calc.summary(L, YEARS)
    assert _same(s, t), (s, t)
    vals = sorted(t.values())
    assert min(b - a for a, b in zip(vals, vals[1:])) > 1e-4, "свёртки должны быть попарно различны на этой синтетике"
    assert calc.check_vs_evalq(L, YEARS) < 1e-12


def test_year_views_known_answer_per_year():
    rows, L = _frame()
    for y in YEARS:
        p = calc.year_pair(L, y)
        sub = [r for r in rows if r[1] == y]
        assert abs(p["view_b"] - float(sum(r[2] for r in sub) / len(sub))) < 1e-12
        assert abs(p["view_a"] - float(m17._exact(rows, (y,))[1])) < 1e-12
    y2020 = calc.year_pair(L, 2020)
    assert abs(y2020["view_a"] - y2020["view_b"]) > 1e-4, "виды (а) и (б) различны при разной длине рядов бумаг"


@pytest.mark.parametrize("name,repl", [("mean_of_years_b", "mean_of_rows"), ("m17_period", "mean_of_rows"), ("mean_of_years_a", "mean_of_years_b"),
                                       ("mean_of_years_b", "mean_of_years_a"), ("m17_period", "mean_of_years_b")])
def test_mutants_swapping_aggregation_are_caught(monkeypatch, name, repl):
    """«по годам = по строкам», «М17 = по строкам», перепутанные виды (а)/(б): итог перестаёт совпадать с ручным расчётом."""
    rows, L = _frame()
    monkeypatch.setattr(calc, name, getattr(calc, repl))
    assert not _same(calc.summary(L, YEARS), _truth(rows))


def test_year_by_date_not_by_t_plus_and_mutant_caught():
    """2019 — год ДАТЫ прогноза (определение T2019). Строки с датой 30.12.2019 и t⁺ в 2020 остаются в 2019; мутант «год по t⁺» их теряет."""
    rows, L = _frame()
    L = L.copy()
    L["tp"] = L["date"] + pd.Timedelta(days=1)
    mv = L["ticker"].isin(["T00", "T01"]) & (L["year"] == 2019) & (L["date"] == pd.Timestamp(2019, 1, 1))  # по одной строке; у бумаг в 2019 остаются другие
    L.loc[mv, "date"] = pd.Timestamp(2019, 12, 30)
    L.loc[mv, "tp"] = pd.Timestamp(2020, 1, 3)
    true = calc.year_pair(L, 2019)
    mut = L.assign(year=L["tp"].dt.year)
    assert true["n_rows"] == int((L["year"] == 2019).sum())
    assert calc.year_pair(mut, 2019)["n_rows"] < true["n_rows"]
    assert abs(calc.year_pair(mut, 2019)["view_b"] - true["view_b"]) > 1e-6 or abs(calc.year_pair(mut, 2019)["view_a"] - true["view_a"]) > 1e-6


def test_refusal_when_not_17_tickers():
    _, L = _frame()
    with pytest.raises(m17.M17Refusal):
        calc.year_m17(L[L["ticker"] != "T00"], 2019)


def test_ok_row_marks_fail_and_tolerance_logic():
    assert tables.ok_row("x", 1, "q", 0.5, 0.5 + 5e-7, "s", 1e-6)[-1] == "ok"
    assert tables.ok_row("x", 1, "q", 0.5, 0.5 + 2e-6, "s", 1e-6)[-1] == "FAIL"
    assert tables.tol_of(0.9280038419) == tables.TOL_EXACT          # эталон с ≥ 6 знаками
    assert abs(tables.tol_of(0.3737) - (5e-5 + 1e-9)) < 1e-12        # эталон округлён до 4 знаков
    assert tables.ok_row("x", 1, "q", 0.5, None, "s", 1e-6)[-1] == "FAIL"


def test_cli_unknown_flag_refuses_without_write(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tables, "OUT", tmp_path)
    monkeypatch.setattr(tables, "build", lambda root: pytest.fail("build не должен вызываться при отказе"))
    for argv in (["--bogus"], ["--help-me"], [], ["--write", "--check"], ["--wri"]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_check_writes_nothing_and_detects_difference(monkeypatch, tmp_path, capsys):
    fake = {"ITOG_SUMMARY.csv": "id,max_date\nx,2025-12-30\n", "ITOG_SVERKA.csv": "status\nok\n", "ITOG_FILES.csv": "sha_check\n", "ITOG_SLOZHNOST.csv": "inputs_vs_SLOZHNOST_V2\n",
            "ITOG_USTOJ_SVERKA.csv": "status\nok\n"}
    monkeypatch.setattr(tables, "OUT", tmp_path)
    monkeypatch.setattr(tables, "build", lambda root: dict(fake))
    for n, t in fake.items():
        (tmp_path / n).write_text(t, encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert cli.main(["--check"]) == 0
    (tmp_path / "ITOG_SUMMARY.csv").write_text("id,max_date\nx,2025-12-29\n", encoding="utf-8")
    assert cli.main(["--check"]) == 1
    assert (tmp_path / "ITOG_SUMMARY.csv").read_text(encoding="utf-8") == "id,max_date\nx,2025-12-29\n"  # --check не переписал
    assert set(before) == {p.name for p in tmp_path.iterdir()}


def test_write_refuses_on_red_reconciliation(monkeypatch, tmp_path):
    fake = {"ITOG_SUMMARY.csv": "id,max_date\nx,2025-12-30\n", "ITOG_SVERKA.csv": "status\nFAIL\n", "ITOG_FILES.csv": "sha_check\n", "ITOG_SLOZHNOST.csv": "inputs_vs_SLOZHNOST_V2\n",
            "ITOG_USTOJ_SVERKA.csv": "status\nok\n"}
    monkeypatch.setattr(tables, "OUT", tmp_path)
    monkeypatch.setattr(tables, "build", lambda root: dict(fake))
    assert cli.main(["--write"]) == 1
    assert list(tmp_path.iterdir()) == []


def test_printed_reader_never_loads_rows_from_2026_03_02(tmp_path):
    d = pd.DataFrame({"date": pd.to_datetime(["2025-12-30", "2026-03-01", "2026-03-02", "2026-04-10"]), "ticker": ["A"] * 4, "year": [2025, 2026, 2026, 2026],
                      "rv_actual": [1.0] * 4, "rv_pred": [1.0] * 4})
    d.to_parquet(tmp_path / "p.parquet")
    (fr,), _ = load.load_printed("p.parquet", tmp_path)
    assert fr["date"].max() < load.FORBIDDEN_FROM
    assert (fr["date"] <= load.LAST).all() and len(fr) == 1
    mut = pd.read_parquet(tmp_path / "p.parquet")  # мутант: чтение без фильтра видит строки отложенной выборки
    assert (mut["date"] >= load.FORBIDDEN_FROM).any()


def test_clip_drops_2016_and_2026():
    d = pd.DataFrame({"date": pd.to_datetime(["2016-12-30", "2017-01-02", "2025-12-30", "2026-01-05"]), "ticker": "A", "rv": 1.0, "f": 1.0})
    (c,) = load.clip([d])
    assert list(c["date"].dt.year) == [2017, 2025]


def test_data_root_priority(monkeypatch, tmp_path):
    monkeypatch.setenv(load.ENV, str(tmp_path))
    assert load.data_root() == tmp_path.resolve()
    assert load.data_root(str(tmp_path / "x")).name == "x"
    monkeypatch.delenv(load.ENV)
    assert load.data_root() == load.REPO


def test_use_root_restores_value(tmp_path):
    old = load.t19spec.ROOT
    with load.use_root(tmp_path):
        assert load.t19spec.ROOT == tmp_path
    assert load.t19spec.ROOT == old


def test_refs_parse_targets_2019_and_print():
    t = refs.targets2019()
    assert t[1] == (0.29, 0.284) and t[5] == (0.382, 0.372) and t[22] == (0.455, 0.445)
    assert refs.tseli_print(22)[0] == 0.87 and refs.tseli_target(22) == 0.85
    assert refs.tseli(22, "точная")[0] == 0.928 and refs.tseli(22, "простая")[0] == 0.9331


def test_claim_says_not_confirmed_when_series_differ():
    s0 = {"m17": 0.8444, "years_a": 0.8700, "years_b": 0.8702, "rows": 0.8444}
    f3 = {"m17": 0.9280, "years_a": 0.9598, "years_b": 0.9600, "rows": 0.9280}
    rs = [{"ver": {"id": "S0.print.h22"}, "sum": s0}, {"ver": {"id": "T3c3.F3"}, "sum": f3}, {"ver": {"id": "UPR10.LG22.T400"}, "sum": f3}]
    text = render.claim(rs)
    assert "не подтверждается" in text and "0.8700" in text and "0.9280" in text
    same = [{"ver": {"id": "S0.print.h22"}, "sum": s0}, {"ver": {"id": "T3c3.F3"}, "sum": s0}, {"ver": {"id": "UPR10.LG22.T400"}, "sum": s0}]
    assert "не подтверждается" not in render.claim(same)


def test_written_summary_matches_fix_manifest_numbers():
    """Записанная таблица (если собрана) совпадает с числами манифестов FIX: ≤ 1e-6 там, где манифест хранит ≥ 6 знаков; иначе — округление."""
    p = tables.OUT / "ITOG_SUMMARY.csv"
    if not p.exists():
        pytest.skip("таблица ещё не собрана")
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["id"].startswith("S0.") or r["id"] in SESSION_IDS:  # печатные ряды и версии сессии — не в манифестах FIX (сверка сессии — test_gl3v_lgbm_itog_session.py)
            continue
        n = load.fix_entry(int(r["h"]), r["id"], r["kl"])["numbers"]
        assert abs(float(r["m17_full"]) - n["m17_full"]) <= tables.tol_of(n["m17_full"]), r["id"]
        assert abs(float(r["by_years_b"]) - n["d1_full"]) <= tables.tol_of(n["d1_full"]), r["id"]
        assert r["max_date"] < "2026-03-02"


def test_versii_ids_unique_and_have_complexity_rows():
    ids = [v["id"] for v in tables.read_versions()]
    assert len(ids) == len(set(ids))
    assert set(ids) <= set(refs.slozhnost()), "для каждой версии есть строка сложности (или «не записано»)"
    json.dumps(ids)
