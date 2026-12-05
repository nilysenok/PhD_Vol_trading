"""Лист В14-ITOG: итоговые версии в таблицах итога — таблица владельца, QLIKE по годам (независимый счёт по ряду), сложность, тест 2019, ряд по зёрнам.

Известные ответы — файлы ворот (`VOROTA_REZULTAT.csv`, `VOROTA.csv`), `T19K.csv`, `LISTYA.csv`; счёт по годам — своим циклом, без `lgbm_itog.calc`. Мутанты: знак «К цели», порядок версий, префикс столбца зёрен,
чтение без sha, строка отложенной выборки.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_itog import itogovye as it
from models_v2.gl3v.lgbm_itog import load, refs, session, tables

NEW = ("H1-5.OBA", "H5-7.SREZ", "H22-11.ENS.K", "H22-18.ENSK1.K")
OUT = tables.OUT
FORBID = pd.Timestamp("2026-03-02")


def _written(name: str) -> list:
    p = OUT / name
    if not p.exists():
        pytest.skip(f"{name} ещё не собран")
    return list(csv.DictReader(open(p, encoding="utf-8", newline="")))


# ---------- таблица владельца (vladelets) ----------

@pytest.mark.parametrize("now,goal,plank", [(0.36, 0.37, "цель"), (0.37, 0.37, "цель"), (0.3774, 0.37, "+2 %"), (0.3775, 0.37, "+5 %"), (0.3885, 0.37, "+5 %"),
                                            (0.3886, 0.37, "вне +5 %"), (0.386889, 0.372, "+5 %"), (0.8638, 0.85, "+2 %")])
def test_vladelets_plank_known_answers(now, goal, plank):
    got = it.plank(now, goal)
    assert got.startswith(plank if plank != "цель" else "цель выполнена"), got
    assert (plank == "цель") == (now <= goal)  # ровно цель — выполнена


def test_vladelets_to_goal_sign_known_and_mutant_is_caught():
    assert it.to_goal_pct(0.386889, 0.372) == pytest.approx(4.0, abs=0.005)      # хуже цели на 4,0 % — плюс (как в журнале «+4,0 %»)
    assert it.to_goal_pct(0.2648, 0.284) < 0 and it.to_goal_pct(0.85, 0.85) == 0
    swapped = lambda now, goal: 100.0 * (goal / now - 1.0)                        # мутант: перевёрнутое отношение
    assert abs(swapped(0.386889, 0.372) - it.to_goal_pct(0.386889, 0.372)) > 0.1
    assert it.to_goal_pct(1.1, 1.0) == pytest.approx(10.0) and swapped(1.1, 1.0) < 0


def _fin(m17: dict, t19: dict) -> dict:
    by = {v: {"h": h, "sum": {"m17": m17[v]}} for v, h in (("H1-5.OBA", 1), ("H5-7.SREZ", 5), ("H22-11.ENS.K", 22), ("H22-18.ENSK1.K", 22))}
    return {"by": by, "vals": t19}


def test_vladelets_rows_are_six_numbers_plus_signal_row_in_order_and_follow_inputs():
    m17 = {"H1-5.OBA": 0.36, "H5-7.SREZ": 0.62, "H22-11.ENS.K": 0.86, "H22-18.ENSK1.K": 0.84}
    t19 = {"H1-5.OBA": 0.26, "H5-7.SREZ": 0.39, "H22-11.ENS.K": 0.41, "H22-18.ENSK1.K": 0.39}
    rows = it.owner_rows(_fin(m17, t19))
    assert [(r[1], r[3]) for r in rows] == [("H1-5.OBA", 0.36), ("H5-7.SREZ", 0.62), ("H22-11.ENS.K", 0.86), ("H1-5.OBA", 0.26), ("H5-7.SREZ", 0.39), ("H22-11.ENS.K", 0.41),
                                           ("H22-18.ENSK1.K", 0.84), ("H22-18.ENSK1.K", 0.39)]
    assert [r[2] for r in rows] == [0.37, 0.8, 0.85, 0.284, 0.372, 0.445, 0.85, 0.445]        # цели: ворота (TSELI_12) и тест 2019 (таблица 3.5)
    swap = it.owner_rows(_fin(m17 | {"H22-11.ENS.K": 0.84, "H22-18.ENSK1.K": 0.86}, t19))      # мутант: перепутаны версии h22 без сигнала и с сигналом
    assert swap[2][3] != rows[2][3] and swap[6][3] != rows[6][3]


def test_vladelets_written_table_numbers_equal_gate_files():
    rows = _written("ITOG_VLADELEC.csv")
    assert len(rows) == 8
    full = {r["version"]: float(r["now"]) for r in rows if r["number"].endswith("М17 full 2017–2025")}
    for cand in NEW:
        assert abs(full[cand] - refs.vorota(cand)["m17_full"]) <= 1e-9, cand           # известный ответ: VOROTA_REZULTAT, до 1e-9
    t19 = {(r["version"], r["number"].split(",")[0]): float(r["now"]) for r in rows if "тест 2019" in r["number"]}
    assert t19[("H5-7.SREZ", "h5")] == pytest.approx(0.386889, abs=6e-7)               # lgbm_h5a (T19.md)
    for cand, var in (("H1-5.OBA", "а"), ("H22-11.ENS.K", "слои"), ("H22-18.ENSK1.K", "слои")):
        key = (cand, "h1" if cand == "H1-5.OBA" else "h22") if cand != "H22-18.ENSK1.K" else (cand, "h22 с дивидендным сигналом")
        assert t19[key] == pytest.approx(refs.t19_separate(cand, var), abs=1e-9)
    for r in rows:
        assert float(r["to_goal_pct"]) == pytest.approx(100 * (float(r["now"]) / float(r["goal"]) - 1), abs=0.006)
        assert (float(r["now"]) <= float(r["goal"])) == r["level"].startswith("цель выполнена")


def test_vladelets_section_is_in_itog_md():
    p = OUT / "ITOG.md"
    if not p.exists():
        pytest.skip("ITOG.md не собран")
    sec = p.read_text(encoding="utf-8").split("## 11. Таблица владельца")[1].split("## 12.")[0]
    assert "| Число | Цель | Сейчас | К цели, % | Планка |" in sec and sum(1 for ln in sec.splitlines() if ln.startswith("| ") and "(`H" in ln) == 8


# ---------- ряд по зёрнам (session_seeds) ----------

def _seeds_file(tmp_path, dates, f_scale=(1.0, 2.0, 3.0)):
    d = pd.DataFrame({"date": pd.to_datetime(dates), "ticker": "A", "rv": 1.0, "tp": pd.to_datetime(dates)})
    for s, k in zip((42, 43, 44), f_scale):
        d[f"F_s{s}"], d[f"G_s{s}"], d[f"w_s{s}"] = 10.0, k, 0.5
    p = tmp_path / "s5.parquet"
    d.to_parquet(p)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_seeds_loader_takes_G_columns_one_frame_per_seed_and_mutant_prefix_is_caught(tmp_path):
    p, sha = _seeds_file(tmp_path, ["2025-12-30"])
    frames, files = session.load_session_seeds(p.name, sha, tmp_path)
    assert [float(f["f"].iloc[0]) for f in frames] == [1.0, 2.0, 3.0] and files == [(p.name, sha, sha)]    # G_s*, не F_s* (= 10)
    mut, _ = session.load_session_seeds(p.name, sha, tmp_path, prefix="F_s")                              # мутант: прочитана база вместо версии
    assert [float(f["f"].iloc[0]) for f in mut] == [10.0, 10.0, 10.0]
    L = load.build_L(frames)                                                                                # потеря строки — среднее потерь зёрен
    q = lambda f: 1.0 / f - math.log(1.0 / f) - 1.0
    assert float(L["a"].iloc[0]) == pytest.approx(np.mean([q(1.0), q(2.0), q(3.0)]), rel=1e-12)


def test_seeds_loader_refuses_wrong_sha_before_reading_and_never_loads_deferred_rows(tmp_path, monkeypatch):
    p, sha = _seeds_file(tmp_path, ["2025-12-30", "2026-03-02", "2026-04-10"])
    frames, _ = session.load_session_seeds(p.name, sha, tmp_path)
    assert all(len(f) == 1 and f["date"].max() < FORBID for f in frames)
    real = pd.read_parquet
    monkeypatch.setattr(session.pd, "read_parquet", lambda *a, **k: real(*a, **{x: y for x, y in k.items() if x != "filters"}))   # мутант: чтение без предиката
    with pytest.raises(ValueError, match="≥ 2026-03-02"):
        session.load_session_seeds(p.name, sha, tmp_path)
    monkeypatch.setattr(session.pd, "read_parquet", lambda *a, **k: pytest.fail("данные прочитаны до проверки sha"))
    with pytest.raises(ValueError, match="sha256 файла"):
        session.load_session_seeds(p.name, "0" * 64, tmp_path)


def test_vorota_h5_has_no_dev_and_dates_in_result_so_they_come_from_package_known_answers():
    r = refs.vorota("H5-7.SREZ")
    assert r["dates"] is None and r["m17_dev"] == 0.361472 and r["dev_tol"] == 6e-7 and r["rows"] == 39488
    assert abs(r["m17_full"] - 0.62022855125) <= 1e-9 and abs(r["base_m17_full"] - 0.625725804366) <= 1e-9
    assert refs.vorota("H1-5.OBA")["dates"] == 2325 and refs.vorota("H22-11.ENS.K")["dev_tol"] == 1e-9


def test_sverka_session_skips_dates_when_not_recorded_and_flags_dev_beyond_known_answer_tolerance(monkeypatch):
    L = pd.DataFrame({"date": pd.to_datetime(["2019-01-01"]), "ticker": ["A"], "rv": 1.0, "year": 2019, "a": 0.1})
    ver = {"ver": {"id": "H5-7.SREZ", "src": "session_seeds"}, "h": 5, "sum": {"m17": 0.62}, "dev_m17": 0.361472, "L": L, "files": [("p", "a" * 64, "a" * 64)]}
    base = {"ver": {"id": tables.BASE_OF[5], "src": "fix"}, "h": 5, "sum": {"m17": 0.6257}}
    ref = {"m17_full": 0.62, "m17_dev": 0.361472, "dev_tol": 6e-7, "base_m17_full": 0.6257, "rows": 1, "dates": None, "series_sha256": "a" * 64}
    monkeypatch.setattr(refs, "vorota", lambda cand: ref)
    out = tables.sverka_session(ver, [ver, base])
    assert not any("дат" in r[2] for r in out) and all(r[-1] == "ok" for r in out)
    assert tables.BASE_OF == {1: "T3c5.F2f", 5: "UPR8.LG5.GF175", 22: "T3c3.F3"}
    ver["dev_m17"] = 0.361472 + 1e-6                                                                       # мутант: dev сдвинут больше допуска 6e-7
    assert [r[2] for r in tables.sverka_session(ver, [ver, base]) if r[-1] != "ok"] == ["М17 dev"]


def test_gate_numbers_and_status_follow_vorota_files_for_all_eight():
    assert {c: refs.gate_no(c) for c in ("H22-2.S3", "H1-5.VOL", "H22-11.ENS", "H22-18.ENSK1", "H22-11.ENS.K", "H22-18.ENSK1.K", "H1-5.OBA", "H5-7.SREZ")} == \
        {"H22-2.S3": 1, "H1-5.VOL": 2, "H22-11.ENS": 3, "H22-18.ENSK1": 4, "H22-11.ENS.K": 5, "H22-18.ENSK1.K": 6, "H1-5.OBA": 7, "H5-7.SREZ": 8}
    st = {c: refs.gate_status(c) for c in NEW}
    assert st == {"H1-5.OBA": "пройдены", "H5-7.SREZ": "пройдены", "H22-11.ENS.K": "не пройдены", "H22-18.ENSK1.K": "пройдены"}
    for c, goal in (("H1-5.OBA", 0.37), ("H22-11.ENS.K", 0.85), ("H22-18.ENSK1.K", 0.85)):                    # статус = сравнение чисел с целью, не слова
        assert (refs.vorota(c)["m17_full"] <= goal) == (st[c] == "пройдены")
    r5 = refs.vorota("H5-7.SREZ")
    assert (r5["m17_full"] <= r5["base_m17_full"]) == (st["H5-7.SREZ"] == "пройдены")                         # у h5 правило: не хуже GF175 на тех же строках


# ---------- QLIKE по годам: независимый счёт по ряду (years) ----------

def _naive_years(rel: str, cols: list, sha: str) -> dict:
    """{год: (вид (а), вид (б))}: потеря строки r − ln r − 1, r = rv / f (среднее по зёрнам); циклы по бумагам и годам, без `lgbm_itog.calc`."""
    p = load.REPO / rel
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
    d = pd.read_parquet(p, columns=["date", "ticker", "rv"] + cols, filters=[("date", "<", FORBID)])
    d = d[(d["rv"] > 0) & (pd.to_datetime(d["date"]).dt.year <= 2025)]
    d["loss"] = np.mean([d["rv"].to_numpy() / d[c].to_numpy() - np.log(d["rv"].to_numpy() / d[c].to_numpy()) - 1 for c in cols], axis=0)
    d["y"] = pd.to_datetime(d["date"]).dt.year
    out = {}
    for y in range(2017, 2026):
        sub = d[d["y"] == y]
        out[y] = (float(np.mean([sub[sub["ticker"] == t]["loss"].mean() for t in sorted(sub["ticker"].unique())])), float(sub["loss"].mean()))
    return out


@pytest.mark.parametrize("cand", NEW)
def test_years_both_views_of_new_versions_equal_independent_recount(cand):
    ver = next(v for v in tables.read_versions() if v["id"] == cand)
    if not (load.REPO / ver["path"]).exists():
        pytest.skip("нет ряда версии")
    cols = ["G_s42", "G_s43", "G_s44"] if ver["src"] == "session_seeds" else ["f"]
    want = _naive_years(ver["path"], cols, session.expected_sha(ver["series_id"]))
    rows = [r for r in _written("ITOG_YEARS.csv") if r["id"] == cand]
    assert [int(r["year"]) for r in rows] == list(range(2017, 2026))
    for r in rows:
        a, b = want[int(r["year"])]
        assert float(r["view_a_m17_of_year"]) == pytest.approx(a, abs=1e-8) and float(r["view_b_pool_of_year"]) == pytest.approx(b, abs=1e-8), (cand, r["year"])


def test_years_h5_by_year_equal_gate_result_by_year():
    rows = {int(r["year"]): float(r["view_a_m17_of_year"]) for r in _written("ITOG_YEARS.csv") if r["id"] == "H5-7.SREZ"}
    for y in range(2017, 2026):
        assert rows[y] == pytest.approx(refs.vorota_h5_year(y), abs=1e-9), y


def test_years_section_has_four_final_rows_in_two_views():
    p = OUT / "ITOG.md"
    if not p.exists():
        pytest.skip("ITOG.md не собран")
    sec = p.read_text(encoding="utf-8").split("## 13. QLIKE по годам")[1].split("## 14.")[0]
    assert "вид (а): М17 года" in sec and "вид (б): пул года" in sec and sec.count("`H1-5.OBA`") == 2 and sec.count("`H22-18.ENSK1.K`") == 2


# ---------- 2019 (t2019) ----------

def test_t2019_separate_run_known_answers():
    for vid, var, ans in (("H1-5.OBA", "а", 0.2648), ("H1-5.VOL", "а", 0.2703), ("UPR8.LG5.GF175", "КЛ1", 0.4045), ("H22-11.ENS.K", "слои", 0.4116), ("H22-18.ENSK1.K", "слои", 0.3928)):
        assert refs.t19_separate(vid, var) == pytest.approx(ans, abs=5e-5), vid       # четыре знака печати T19.md
    with pytest.raises(ValueError, match="нет строки теста 2019"):
        refs.t19_separate("H1-5.OBA", "нет такого варианта")


def test_t2019_rows_in_itog_2019_csv_and_h5a_call():
    rows = [r for r in _written("ITOG_2019.csv") if r["definition"].startswith("D:")]
    assert [r["id"] for r in rows][:2] == ["H1-5.OBA", "H1-5.VOL"] and len(rows) == len(set(r["id"] for r in rows)) == 2 * len(NEW) and all(r["n_rows"] == "4284" for r in rows)
    srez = {r["id"]: float(r["view_a_m17"]) for r in rows}
    assert srez["UPR8.LG5.GF175"] == pytest.approx(0.404545, abs=6e-7)
    root = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
    if not (root / "moex_volatility/data/features/features_all.parquet").exists() or not (load.REPO / "data/regen/gl3v_lgbm/t19/UPR8.LG5.GF175.t19.s42.parquet").exists():
        pytest.skip("нет панели или рядов теста 2019 для вызова lgbm_h5a")
    got = refs.t19_h5a(root)
    assert got["t19"] == pytest.approx(0.386889, abs=6e-7) and got["t19_base"] == pytest.approx(0.404545, abs=6e-7) and got["m17_dev"] == pytest.approx(0.361472, abs=6e-7)
    assert [r for r in _written("ITOG_2019.csv") if r["id"] == "H5-7.SREZ" and r["definition"].startswith("D:")][0]["view_a_m17"] == f"{got['t19']:.9f}"


def test_t2019_rows_2019_of_full_series_equal_t19k_common_series():
    rows = {(r["id"], r["quantity"]): r for r in _written("ITOG_SVERKA.csv")}
    got = [r for (i, q), r in rows.items() if q.startswith("2019 общего ряда full")]
    assert {r["id"] for r in got} == {"H1-5.OBA", "H1-5.VOL", "UPR8.LG5.GF175", "H22-11.ENS.K", "H22-18.ENSK1.K", "H5-7.SREZ"} and all(r["status"] == "ok" for r in got)


# ---------- сложность (slozh) ----------

def _fmt(x: float) -> str:
    """Запись как в прежних строках: десятичная запятая, пробел — только от 10 000 (41 259,8; 3186,6)."""
    return (f"{x:,.1f}".replace(",", " ") if x >= 1e4 else f"{x:.1f}").replace(".", ",")


def test_slozh_oba_row_follows_listya_and_mutant_kind_is_caught():
    m = refs.listya_means("H1-5.OBA")
    assert m["models"] == 81 and (m["chain"]["n"], m["tr_first"]["n"], m["tr_final"]["n"]) == (27, 27, 27)
    row = refs.slozhnost()["H1-5.OBA"]
    assert row["trees"] == _fmt(m["chain"]["trees"]) == _fmt(m["tr_final"]["trees"]) and row["inputs"] == str(refs.inputs_h1("H1-5.OBA")) == "238"
    for kind in ("chain", "tr_first", "tr_final"):
        assert _fmt(m[kind]["leaves"]) in row["leaves"], kind
    assert _fmt(m["tr_first"]["leaves"]) != _fmt(m["tr_final"]["leaves"])                         # виды различаются: перепутать tr_first и tr_final нельзя
    assert refs.inputs_h1("H1-5.VOL") == 236 and "3186,6" in refs.slozhnost()["H1-5.VOL"]["leaves"] and _fmt(refs.listya_means("H1-5.VOL")["tr_final"]["leaves"]) == "3186,6"


def test_slozh_new_h22_rows_are_the_same_models_as_prior_rows_and_h5_is_gf175_plus_one_weight():
    sl = refs.slozhnost()
    for new, old in (("H22-11.ENS.K", "H22-11.ENS"), ("H22-18.ENSK1.K", "H22-18.ENSK1")):
        assert sl[new]["trees"].split(" (")[0] == sl[old]["trees"].split(" (")[0] and sl[new]["leaves"].split(" (")[0] == sl[old]["leaves"].split(" (")[0]
        assert "30 / 54" in sl[new]["estimates"] and sl[new]["refit"] == sl[old]["refit"]
        a = next(csv.DictReader(open(refs.VOROTA / old / "VOROTA_REZULTAT.csv", encoding="utf-8")))["mon_sha256"]
        b = next(csv.DictReader(open(refs.VOROTA / new / "VOROTA_REZULTAT.csv", encoding="utf-8")))["mon_sha256"]
        assert a == b, "те же ряды MON full → число обучений и деревьев то же"
    assert "K1 — 0 параметров" in sl["H22-18.ENSK1.K"]["params"] and "08602b57" in sl["H22-11.ENS.K"]["params"]
    g, s = sl["UPR8.LG5.GF175"], sl["H5-7.SREZ"]
    assert (s["inputs"], s["leaves"].split(" (")[0], s["trees"].split(" (")[0]) == (g["inputs"], g["leaves"].split(" (")[0], g["trees"]) and s["params"].startswith("1 (вес среза w")
    assert "обучений сверх GF175 — 0" in s["estimates"]


def test_final_table_marks_new_versions_with_gate_and_open_numbers():
    rows = {r["version"]: r for r in _written("ITOG_FINAL.csv")}
    assert [r["version"] for r in _written("ITOG_FINAL.csv")] == ["H1-5.OBA", "H1-5.VOL", "T3c5.F2f", "H5-7.SREZ", "UPR8.LG5.GF175", "H22-11.ENS.K", "H22-18.ENSK1.K", "H22-11.ENS", "H22-18.ENSK1", "T3c3.F3"]
    assert [(rows[c]["gate"], rows[c]["open_no"]) for c in NEW] == [("пройдены", "7"), ("пройдены", "8"), ("не пройдены", "5"), ("пройдены", "6")]
    assert all(rows[c]["role"].startswith("итоговая") for c in NEW) and rows["H1-5.VOL"]["role"].startswith("строкой рядом")
    for c in NEW:
        assert abs(float(rows[c]["m17_full"]) - refs.vorota(c)["m17_full"]) <= 1e-9
        assert json.dumps(float(rows[c]["to_goal_pct"])) and (float(rows[c]["to_goal_pct"]) <= 0) == (float(rows[c]["m17_full"]) <= float(rows[c]["goal_m17_full"]))
