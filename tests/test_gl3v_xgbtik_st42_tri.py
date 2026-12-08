"""ЗК-Л1: таблица «K14, опора без деревьев, версия» (`st42_tri`) — известный ответ на синтетике, сверка с `itog_x026/VKLAD.csv` и независимыми файлами, мутант «опора без деревьев в другой форме».

Синтетика: 17 бумаг × даты 2017–2025 (с датами 2022 и конца декабря 2025, цель которых в январе 2026); потеря K14 — число по строке, опора = 0,5 · K14, версия = 0,6 · K14 (во всех строках): разность опоры к K14 −50,0 %,
версии к опоре +20,0 %; чтение Б не видит строк с целью в 2026 году. Боевые числа — до 6 знаков равны VKLAD.csv (М17 четырёх окон, шаги, p) и SRAVNENIE_K14.csv, VYBOR_K11.csv, STUPENI_K11.csv (чтение Б)."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st37_data as DT, st37_dm as D, st42_tri as TRI
from models_v2.gl3v.xgbtik.consts import DOC

TICKERS = [f"T{k:02d}" for k in range(17)]


def synth() -> pd.DataFrame:
    rng, rows = np.random.default_rng(7), []
    for t in TICKERS:
        for y in range(2017, 2026):
            for md in ("01-10", "03-15", "06-15", "09-20", "12-30" if y == 2025 else "12-20"):
                d = pd.Timestamp(f"{y}-{md}")
                rows.append((t, d, d + pd.Timedelta(days=2), 1.0, float(rng.uniform(0.2, 2.0))))
    W = pd.DataFrame(rows, columns=["ticker", "date", "tdate", "rv", "loss_k"])
    W["loss_o"], W["loss_v"] = 0.5 * W["loss_k"], 0.6 * W["loss_k"]
    return W.sort_values(["date", "ticker"]).reset_index(drop=True)


def test_levels_and_steps_known_answer():
    W = synth()
    lv = TRI.levels(W, ["k", "o", "v"])
    for w in TRI.LEVEL_WIN:
        assert lv["o"][w] == pytest.approx(0.5 * lv["k"][w], rel=1e-12) and lv["v"][w] == pytest.approx(0.6 * lv["k"][w], rel=1e-12)
    st = {(e["a"], e["okno"]): e["razn_pct"] for e in TRI.steps(W, [("o", "k"), ("v", "o")], 1)}
    assert all(st[("o", w)] == pytest.approx(-50.0) and st[("v", w)] == pytest.approx(20.0) for w in TRI.STEP_WIN)


def test_full_b_drops_rows_with_target_in_2026_and_bez2022_drops_2022():
    W = synth()
    n_a = int(D.mask(W, "full").sum())
    n_b = int((D.mask(W, "full") & (W["tdate"] <= pd.Timestamp("2025-12-31"))).sum())
    assert n_a - n_b == 17  # 30.12.2025 + 2 дня = 01.01.2026: по одной строке на бумагу
    e = {x["okno"]: x for x in TRI.steps(W, [("o", "k")], 1)}
    assert e["full"]["n_rows"] == n_a and e["fullB"]["n_rows"] == n_b and e["bez2022"]["n_rows"] == n_a - 17 * 5


def read_vklad() -> list:
    with open(DOC / "itog_x026/VKLAD.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter=";"))


@pytest.fixture(scope="module")
def res():
    return TRI.compute()


def matches_vklad(res: dict) -> bool:
    """Все уровни (М17, % к K14) и шаги (М17, %, p_NW, p_пр) на окнах full, без 2022, 2019, dev таблицы = VKLAD.csv до 6 знаков."""
    names, ok = {"K14": "k", "опора": "o", "опора*": "ob", "версия": "v"}, True
    for r in read_vklad():
        h, w = int(r["h"]), {"full": "full", "bez2022": "bez2022", "2019": "2019", "dev": "dev"}[r["okno"]]
        P = res["per_h"][h]
        if r["tip"] == "uroven" and r["ryad"] in names and names[r["ryad"]] in P["m17"]:
            ok &= round(P["m17"][names[r["ryad"]]][w], 6) == float(r["m17"])
        if r["tip"] == "shag" and r["ryad"] in names and r["baza"] in ("K14", "опора", "опора*"):
            a, b = names[r["ryad"]], names[r["baza"]]
            e = next((x for x in P["steps"] if (x["a"], x["b"], x["okno"]) == (a, b, w)), None)
            if e is not None:
                ok &= round(e["m17_a"], 6) == float(r["m17"]) and round(e["razn_pct"], 6) == float(r["razn_pct"]) and round(e["p_nw"], 6) == float(r["p_nw"]) and round(e["p_proekt"], 6) == float(r["p_proekt"])
    return ok


def test_real_numbers_equal_vklad(res):
    assert matches_vklad(res)
    assert sum(1 for r in read_vklad() if r["tip"] == "shag" and r["ryad"] in ("опора", "версия")) >= 18  # сверка не пуста


def test_real_full_b_against_independent_files(res):
    vyb = DT.vybor()
    with open(DOC / "itog_x026/SRAVNENIE_K14.csv", newline="", encoding="utf-8") as f:
        sr = {int(r["h"]): r for r in csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter=";") if r["okno"] == "fullB"}
    with open(DOC / "krug_11/STUPENI_K11.csv", newline="", encoding="utf-8") as f:
        st = list(csv.DictReader(f, delimiter=";"))
    for h in DT.HS:
        m = res["per_h"][h]["m17"]
        assert round(m["v"]["fullB"], 6) == vyb[h]["M17_full_B"] == round(float(sr[h]["m17_versiya"]), 6)
        assert round(m["k"]["fullB"], 6) == round(float(sr[h]["m17_k14"]), 6)
        o = next(r for r in st if r["stupen"] == DT.OPORA and int(r["h"]) == h and r["forma"] == vyb[h]["forma"])
        assert round(m["o"]["fullB"], 6) == float(o["M17_full_B"].replace(",", "."))


def test_mutant_opora_in_other_form_is_caught(monkeypatch):
    """Мутант «опора без деревьев в другой форме»: вместо формы версии берётся форма T2c15 (не лучшая по dev и не форма версии) — числа расходятся с VKLAD.csv."""
    monkeypatch.setattr(TRI, "opora_form", lambda h, v: "T2c15")
    assert matches_vklad(TRI.compute()) is False


def test_tables_not_wider_than_60_and_no_k14_for_opora(res):
    text = TRI.render_md(res)
    from models_v2.gl3v.xgbtik import st37_tabl as T
    assert T.too_wide(text) == [] and "\n" + "опора " in text and "версия" in text
    assert "K14" not in "".join(ln for ln in TRI.legend(res, 1) if ln.startswith("опора"))
