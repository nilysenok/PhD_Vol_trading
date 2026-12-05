"""В21-ITOG, таблицы итога: «Устойчивость h22» (H22-60.BAG, H22-60.BAGK1 рядом с `.K`), число открытий full, примечание к таблице владельца.

Известные ответы — `VOROTA_REZULTAT.csv` ворот № 9 и № 10 (0,889434 и 0,867029), годы — оттуда же; независимый счёт — своим циклом по рядам (без `lgbm_itog.calc`).
Мутанты: вклад года по строкам года вместо строк периода, перепутанный знак разности, чтение без sha, чтение без предиката даты, ряды с разными строками.
"""
from __future__ import annotations

import csv
import json
import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_itog import load, refs, session, tables, ustoj
from models_v2.gl3v.lgbm_itog import ustoj_text

OUT = tables.OUT
YEARS = tuple(range(2017, 2026))
KNOWN = {"H22-60.BAG": 0.889434, "H22-60.BAGK1": 0.867029}
KNOWN_K = {"H22-11.ENS.K": 0.863762, "H22-18.ENSK1.K": 0.839556}
FORBID = pd.Timestamp("2026-03-02")


def _written(name: str) -> list:
    p = OUT / name
    if not p.exists():
        pytest.skip(f"{name} ещё не собран")
    return list(csv.DictReader(open(p, encoding="utf-8", newline="")))


def _file_json(cand: str, col: str):
    r = next(csv.DictReader(open(refs.VOROTA / cand / "VOROTA_REZULTAT.csv", encoding="utf-8", newline="")))
    return json.loads(r[col])


def _independent(rel: str) -> pd.DataFrame:
    """Потери ряда своим кодом: QLIKE шкалы О = r − ln r − 1, r = rv / f; годы по дате; предикат даты при чтении."""
    p = load.REPO / rel
    if not p.exists():
        pytest.skip(f"нет ряда {rel}")
    d = pd.read_parquet(p, columns=["date", "ticker", "rv", "f"], filters=[("date", "<", FORBID)])
    d = d[(d["date"] >= "2017-01-01") & (d["date"] <= "2025-12-31")].copy()
    r = d["rv"].to_numpy(float) / d["f"].to_numpy(float)
    d["a"], d["year"] = r - np.log(r) - 1.0, d["date"].dt.year
    return d.sort_values(["ticker", "date"]).reset_index(drop=True)


def _m17(d: pd.DataFrame, years=YEARS) -> float:
    return float(np.mean([d.loc[(d["ticker"] == t) & d["year"].isin(years), "a"].mean() for t in sorted(d["ticker"].unique())]))


# ---------- известные ответы и годы ----------

@pytest.mark.parametrize("cand", list(KNOWN))
def test_known_answers_m17_full_and_years_equal_gate_files(cand):
    res = ustoj.result(cand)
    assert res["m17_full"] == pytest.approx(KNOWN[cand], abs=5e-7) and res["status"] == "не пройдены" and res["goal"] == 0.85
    assert sorted(res["years"]) == list(YEARS)
    rows = {r["year"]: r for r in _written("ITOG_USTOJ.csv") if r["stable"] == cand}
    assert float(rows["full"]["m17_stable"]) == pytest.approx(res["m17_full"], abs=1e-9)
    for y in YEARS:
        assert float(rows[str(y)]["m17_stable"]) == pytest.approx(res["years"][y], abs=1e-9)


@pytest.mark.parametrize("cand,kid", list(ustoj.PAIRS))
def test_k_rows_next_to_stable_equal_gate_files_and_known_numbers(cand, kid):
    ref = _file_json(cand, "k_by_year")[kid]
    assert ref["all"] == pytest.approx(KNOWN_K[kid], abs=5e-7)
    rows = {r["year"]: r for r in _written("ITOG_USTOJ.csv") if r["stable"] == cand}
    assert float(rows["full"]["m17_k"]) == pytest.approx(ref["all"], abs=1e-9)
    for y in YEARS:
        assert float(rows[str(y)]["m17_k"]) == pytest.approx(ref[str(y)], abs=1e-9)
        d = float(rows[str(y)]["m17_stable"]) - float(rows[str(y)]["m17_k"])
        assert float(rows[str(y)]["diff"]) == pytest.approx(d, abs=2e-9)  # (девять знаков в CSV) разность = устойчивая − `.K` (знак: плюс — устойчивая хуже)
    assert float(rows["full"]["diff"]) > 0 and float(rows["2020"]["diff"]) > 0.1 and float(rows["2024"]["diff"]) < 0


@pytest.mark.parametrize("cand", list(KNOWN))
def test_years_equal_independent_recount_of_series(cand):
    d = _independent(ustoj.SERIES_REL.format(cand))
    assert len(d) == 39488 and d["date"].max() < FORBID
    res = ustoj.result(cand)
    assert _m17(d) == pytest.approx(res["m17_full"], abs=1e-9)
    for y in YEARS:
        assert _m17(d, (y,)) == pytest.approx(res["years"][y], abs=1e-9)


def test_sverka_is_all_ok_and_covers_full_years_rows_dates_k_and_sum():
    rows = _written("ITOG_USTOJ_SVERKA.csv")
    assert rows and all(r["status"] == "ok" for r in rows)
    for cand, kid in ustoj.PAIRS:
        what = [r["quantity"] for r in rows if r["id"] in (cand, kid)]
        assert "М17 full" in what and "строк full" in what and "дат full" in what and "сумма вкладов годов = разность М17" in what
        assert sum(q.startswith("М17 года") for q in what) == 18  # девять лет у ряда и девять у `.K`


# ---------- вклад года в разность М17 ----------

def _synth_pair(extra_a: float = 0.0):
    """Две бумаги, годы разной длины (A: 2 строки в 2020 и 4 в 2021; B: 3 и 1); потери a и b заданы напрямую."""
    keys = [("A", "2020-01-02"), ("A", "2020-01-03"), ("A", "2021-01-04"), ("A", "2021-01-05"), ("A", "2021-01-06"), ("A", "2021-01-07"),
            ("B", "2020-01-02"), ("B", "2020-01-03"), ("B", "2020-01-04"), ("B", "2021-01-05")]
    base = pd.DataFrame(keys, columns=["ticker", "date"])
    base["date"] = pd.to_datetime(base["date"])
    base["year"] = base["date"].dt.year
    a = base.assign(a=[1.0, 2.0, 3.0, 3.0, 5.0, 5.0, 0.5, 0.5, 2.0, 4.0 + extra_a])
    b = base.assign(a=[1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 1.0, 1.0])
    return a, b


def test_year_contrib_known_answer_by_hand():
    a, b = _synth_pair()
    # бумага A: n = 6, разности по годам 2020: 0 + 1 = 1; 2021: 1 + 1 + 3 + 3 = 8; бумага B: n = 4, 2020: 0 + 0 + 1 = 1; 2021: 3
    c = ustoj.year_contrib(a, b)
    assert c[2020] == pytest.approx((1 / 6 + 1 / 4) / 2) and c[2021] == pytest.approx((8 / 6 + 3 / 4) / 2)
    m = lambda x: np.mean([x[x["ticker"] == t]["a"].mean() for t in ("A", "B")])  # М17 по определению: среднее по бумагам от среднего потерь бумаги
    assert sum(c.values()) == pytest.approx(m(a) - m(b), abs=1e-12)


def test_year_contrib_mutant_by_rows_of_year_does_not_sum_to_diff_and_swapped_args_flip_sign():
    a, b = _synth_pair()
    good = ustoj.year_contrib(a, b)
    m = a.merge(b[["date", "ticker", "a"]], on=["date", "ticker"], suffixes=("_a", "_b"))
    wrong = (m["a_a"] - m["a_b"]) / m.groupby(["ticker", "year"])["a_a"].transform("size")  # мутант: n_t — строки бумаги в году, не за период
    bad = {int(y): float(s) / 2 for y, s in wrong.groupby(m["year"]).sum().items()}
    want = sum(good.values())
    assert abs(sum(bad.values()) - want) > 0.1 and abs(sum(good.values()) - want) < 1e-12
    assert ustoj.year_contrib(b, a) == pytest.approx({y: -v for y, v in good.items()})


def test_year_contrib_refuses_rows_that_differ():
    a, b = _synth_pair()
    with pytest.raises(ValueError, match="разные строки"):
        ustoj.year_contrib(a, b.iloc[:-1])
    with pytest.raises(ValueError, match="разные строки"):
        ustoj.year_contrib(a.iloc[1:], b)


@pytest.mark.parametrize("cand,kid", list(ustoj.PAIRS))
def test_vklad_of_each_year_sums_to_m17_diff_and_equals_independent_calc(cand, kid):
    rows = {r["year"]: r for r in _written("ITOG_USTOJ.csv") if r["stable"] == cand}
    tot = float(rows["full"]["diff"])
    assert sum(float(rows[str(y)]["contrib"]) for y in YEARS) == pytest.approx(tot, abs=5e-9)  # девять округлённых до 1e-9 слагаемых; точная сумма (1e-12) — в ITOG_USTOJ_SVERKA.csv
    assert sum(float(rows[str(y)]["contrib_share_pct"]) for y in YEARS) == pytest.approx(100.0, abs=0.05)  # девять долей, округлённых до 0,01
    ds, dk = _independent(ustoj.SERIES_REL.format(cand)), _independent(f"data/regen/gl3v_lgbm/h22m/{kid}.full.h22.parquet")
    assert len(ds) == len(dk) and (ds[["date", "ticker"]].to_numpy() == dk[["date", "ticker"]].to_numpy()).all()
    n = ds.groupby("ticker")["a"].transform("size")
    contrib = ((ds["a"] - dk["a"]) / n).groupby(ds["year"]).sum() / ds["ticker"].nunique()
    assert tot == pytest.approx(_m17(ds) - _m17(dk), abs=2e-9)
    assert float(contrib.sum()) == pytest.approx(_m17(ds) - _m17(dk), abs=1e-12)  # точная сумма независимого разложения = разность М17
    for y in YEARS:
        assert float(rows[str(y)]["contrib"]) == pytest.approx(float(contrib[y]), abs=1e-9)


# ---------- открытия full ----------

def test_otkryt_count_is_ten_with_split_h1_2_h5_1_h22_7_from_vorota_csv():
    ops = ustoj.openings()
    vc = [r for r in csv.DictReader(open(ustoj.VOROTA_CSV, encoding="utf-8", newline="")) if r["status"] == "разрешено"]
    assert len(vc) == len(ops) == 10 and [o[1] for o in ops] == [r["candidate"] for r in sorted(vc, key=lambda r: int(re.search(r"ворота № (\d+)", r["note"]).group(1)))]
    assert [o[0] for o in ops] == list(range(1, 11))
    assert {h: sum(o[2] == h for o in ops) for h in (1, 5, 22)} == {1: 2, 5: 1, 22: 7}
    assert [(o[0], o[1], o[4]) for o in ops[-2:]] == [(9, "H22-60.BAG", "не пройдены"), (10, "H22-60.BAGK1", "не пройдены")]


def test_otkryt_table_numbers_equal_gate_files_and_text_has_count():
    md = (OUT / "ITOG.md").read_text(encoding="utf-8")
    assert "Открытий full за сессию — **10** (h1 — 2, h5 — 1, h22 — 7)" in md
    for o in ustoj.openings():
        r = next(csv.DictReader(open(refs.VOROTA / o[1] / "VOROTA_REZULTAT.csv", encoding="utf-8", newline="")))
        assert o[5] == pytest.approx(float(r["m17_full"]), abs=1e-12) and f"| № {o[0]} | `{o[1]}` | h{o[2]} |" in md


def test_otkryt_mutant_count_by_status_other_than_allowed_is_caught(tmp_path, monkeypatch):
    p = tmp_path / "VOROTA.csv"
    rows = list(csv.reader(open(ustoj.VOROTA_CSV, encoding="utf-8", newline="")))
    rows[-1][1] = "ожидает"  # десятая строка не «разрешено»: открытий должно стать девять
    with open(p, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    monkeypatch.setattr(ustoj, "VOROTA_CSV", p)
    assert len(ustoj.openings()) == 9


# ---------- чтение: sha до данных, предикат даты ----------

def test_series_wrong_sha_refuses_before_reading_data(monkeypatch):
    res = ustoj.result("H22-60.BAG") | {"sha": "0" * 64}
    monkeypatch.setattr(session.pd, "read_parquet", lambda *a, **k: pytest.fail("данные прочитаны до проверки sha"))
    with pytest.raises(ValueError, match="sha256 файла"):
        ustoj.load_series("H22-60.BAG", res)


def test_series_read_has_date_predicate_and_mutant_without_it_is_caught(monkeypatch):
    seen = []
    real = pd.read_parquet

    def spy(*a, **k):
        seen.append(k.get("filters"))
        return real(*a, **k)
    monkeypatch.setattr(session.pd, "read_parquet", spy)
    L = ustoj.load_series("H22-60.BAG", ustoj.result("H22-60.BAG"))
    assert seen == [[("date", "<", FORBID)]] and L["date"].max() < FORBID and len(L) == 39488
    monkeypatch.setattr(session.pd, "read_parquet", lambda *a, **k: real(*a, **{x: y for x, y in k.items() if x != "filters"}))  # мутант: чтение без предиката
    d = real(load.REPO / ustoj.SERIES_REL.format("H22-60.BAG"), columns=["date"])
    if (d["date"] >= FORBID).any():
        with pytest.raises(ValueError, match="≥ 2026-03-02"):
            ustoj.load_series("H22-60.BAG", ustoj.result("H22-60.BAG"))


# ---------- тексты и сборка ----------

def test_section_15_and_note_follow_numbers_and_owner_column_now_is_unchanged():
    md = (OUT / "ITOG.md").read_text(encoding="utf-8")
    assert "## 15. Устойчивость h22" in md and md.index("## 15.") > md.index("## 14.")
    s15 = md[md.index("## 15."):]
    for cand, v in KNOWN.items():
        assert f"| `{cand}` |" in s15 and ustoj_text.six(v) in s15
    for kid, v in KNOWN_K.items():
        assert ustoj_text.six(v) in s15
    sec11 = md[md.index("## 11."):md.index("## 12.")]
    cells = {m.group(1): m.group(2) for m in re.finditer(r"^\| h22[^|]*\(`([^`]+)`\) \| [^|]+ \| ([^|]+) \|", sec11, re.M) if "М17 full" in m.group(0)}
    assert cells == {"H22-11.ENS.K": "0,8638", "H22-18.ENSK1.K": "0,8396"}  # «Сейчас» прежнее (итоговые версии не менялись)
    note = sec11[sec11.index("**Примечание к строкам h22.**"):]
    assert "0,889434" in note and "0,867029" in note and "0,863762" in note and "0,839556" in note and "не меняется" in note and "ворота № 9 и № 10" in note
    for w in ("одна реализация", "16 наборам", "ухудшает модель", "консервативн", "не пройдены", "не отбираются"):
        assert w in s15, w


def test_owner_csv_now_column_not_changed_by_this_sheet():
    rows = {(r["number"], r["version"]): r for r in _written("ITOG_VLADELEC.csv")}
    h22 = {r["version"]: float(r["now"]) for r in rows.values() if r["number"].endswith("М17 full 2017–2025") and r["version"].startswith("H22-")}
    assert h22 == {"H22-11.ENS.K": pytest.approx(0.863762, abs=5e-7), "H22-18.ENSK1.K": pytest.approx(0.839556, abs=5e-7)}
    assert len(rows) == 8


def test_red_row_of_ustoj_sverka_stops_the_write():
    ok = {n: "status\nok\n" for n in ("ITOG_SVERKA.csv", "ITOG_FILES.csv", "ITOG_SLOZHNOST.csv", "ITOG_USTOJ_SVERKA.csv")}
    assert tables.problems(ok) == []
    assert len(tables.problems(ok | {"ITOG_USTOJ_SVERKA.csv": "status\nFAIL\n"})) == 1  # расхождение с VOROTA_REZULTAT.csv — отказ записи


def test_sverka_row_fails_on_value_off_gate_file_by_more_than_tolerance():
    assert ustoj._row("c", "q", 0.889434 + 2e-9, 0.889434, "s", ustoj.TOL)[-1] == "FAIL" and ustoj._row("c", "q", 0.889434 + 5e-10, 0.889434, "s", ustoj.TOL)[-1] == "ok"


def test_build_is_idempotent_and_equals_written_files():
    root = tables.Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
    if not root.exists():
        pytest.skip("нет корня данных базовой ветки")
    t1, t2 = tables.build(root), tables.build(root)
    assert t1 == t2 and not tables.problems(t1)
    for name in ("ITOG_USTOJ.csv", "ITOG_USTOJ_SVERKA.csv", "ITOG.md"):
        assert (OUT / name).read_text(encoding="utf-8") == t1[name], name
