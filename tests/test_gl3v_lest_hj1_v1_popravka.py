"""LEST HJ1, поправка 04.12.2026: (1) строка точной версии (FINAL + КЛ1) — множитель КЛ1 пересчитывается ежедневно (число значений из рядов = независимый пересчёт `kal.pit.factor`), а не раз в год;
у любой строки с КЛ ≠ КЛ0 такая пометка есть; мутант «КЛ1 как ежегодный» ловится `--check`; (2) окно full: М17 по дате прогноза (17 пар достроены расчётным кодом в памяти) и по дате цели;
известные ответы, независимый пересчёт К1Е1 по сохранённому ряду выпуска, мутанты «по дате цели выдано за по дате прогноза», «достройка расходится с рядом». Только чтение."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import pit
from models_v2.gl3v.lest_hj1 import spec as S, v1, v1_out, v1_text
from models_v2.gl3v.stat import series as sser

V1 = S.REZ / "V1"
pytestmark = pytest.mark.skipif(not (S.REZ / "POPRAVKA_2026.md").exists(), reason="поправка 2026 ещё не записана")
RAW_FINAL = S.ROOT / "data/regen/gl3v/T1/T1-FULL-FINAL_h1.parquet"
K1E1_FULL = S.ROOT / "data/regen/gl3v/T1/T1s5.Z.K1E1.KL0.full.h1.parquet"


def _csv(p) -> list:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("# ")))


@pytest.fixture(scope="module")
def fr():
    return v1.frames()


@pytest.fixture(scope="module")
def pop(fr):
    return v1.popravka_rows(fr)


def distinct_by_date(c: pd.DataFrame) -> dict:
    """Независимый подсчёт: у даты одно значение множителя; сколько дат и разных значений."""
    g = c.groupby("date")["c"]
    assert (g.nunique() == 1).all()
    v = g.first()
    return {"dates": len(v), "distinct": int(v.nunique())}


def raw_factor() -> pd.DataFrame:
    """КЛ1 по закрытым парам из исходного ряда FINAL (до КЛ): `kal.pit.factor` на строках с датой ≤ 2025 — независимо от столбца `c_s0`."""
    d = pd.read_parquet(RAW_FINAL, filters=[("date", ">=", pd.Timestamp("2017-01-01")), ("date", "<=", pd.Timestamp("2025-12-31"))])  # ряды KAL — с 2017 (прогрев 2016 в пул не входит)
    d = d.rename(columns={"y": "rv", "t_plus": "tp"})[["date", "ticker", "rv", "f", "tp"]].reset_index(drop=True)
    d["c"] = pit.factor(d, "KL1")
    return d


def test_kl1_multiplier_is_daily_known_count_equals_independent_recount():
    raw = raw_factor()
    want = {"dev": distinct_by_date(raw[raw["tp"] <= pd.Timestamp("2021-12-31")]), "full": distinct_by_date(raw)}
    got = v1.kl_values()
    assert got == want, (got, want)
    for w in v1.W:
        assert got[w]["distinct"] >= got[w]["dates"] - 4  # множитель меняется каждый день после прогрева (первые даты — c = 1)
    assert (got["dev"]["distinct"], got["full"]["distinct"]) == (1259, 2322)


def test_saved_c_s0_equals_pit_factor_on_raw_series():
    raw = raw_factor().set_index(["date", "ticker"])
    kal = pd.read_parquet(v1._paths(v1.fix_version("exact"))["full"], columns=["date", "ticker", "c_s0"], filters=[("date", "<=", pd.Timestamp("2025-12-31"))]).set_index(["date", "ticker"])
    assert np.abs(raw["c"].reindex(kal.index).to_numpy() - kal["c_s0"].to_numpy()).max() < 1e-12


def test_yearly_multiplier_mutant_is_distinguished_by_the_count():
    raw = raw_factor()
    yearly = raw.assign(c=raw.groupby(raw["date"].dt.year)["c"].transform("first"))  # КЛ1 раз в год: одно значение на год
    assert distinct_by_date(yearly)["distinct"] == 9 and distinct_by_date(raw)["distinct"] > 2000


def test_final_row_in_table_says_daily_and_only_kl_not_kl0_rows_carry_the_count():
    rows = {r["key"]: r for r in _csv(V1 / "TABLICA_VLADELTSU.csv")}
    f = rows["FINAL"]
    assert "ежедневно" in f["reest"] and (f["est_dev"], f["est_full"]) == ("130", "234") and (f["kl"], f["kl_mult_values_dev"], f["kl_mult_values_full"]) == ("KL1", "1259", "2322")
    for k, r in rows.items():
        assert (r["kl"] != "KL0") == (r["kl_mult_values_dev"] != "—"), k  # строка с КЛ ≠ КЛ0 обязана нести число значений множителя
    assert [k for k, r in rows.items() if r["kl"] != "KL0"] == ["FINAL"]
    md = (V1 / "REZULTAT_V1.md").read_text(encoding="utf-8")
    assert "раз в год (5 / 9 переоценок)" not in md and "1259 на dev" in md and "2322 на full" in md and "Исправлено 04.12 по замечанию проверяющего (В1)" in md and "было «переоценка раз в год" in md


def test_mutant_final_reestimated_yearly_is_caught_by_check(monkeypatch):
    orig = v1.meta

    def mutant(key):
        m = orig(key)
        yearly = {"dev": {"dates": 1262, "distinct": 5}, "full": {"dates": 2325, "distinct": 9}}  # множитель КЛ1 «раз в год»: по одному значению на год
        return {**m, "reest": "раз в год", "kl_mult": yearly} if key == "FINAL" else m
    monkeypatch.setattr(v1, "meta", mutant)
    bad = v1_out.cmd_check()
    assert any("TABLICA_VLADELTSU.csv" in b for b in bad) and any("REZULTAT_V1.md" in b for b in bad)


def test_popravka_known_answers_17_pairs_and_selection_unchanged(pop):
    r = pop["rows"]
    assert pop["n"] == 17 and pop["date"] == pd.Timestamp("2025-12-30") and pop["tp_min"] == pop["tp_max"] == pd.Timestamp("2026-01-05")
    assert (round(r["K1E1"]["fwd"], 5), round(r["K1E1"]["tgt"], 5)) == (0.37627, 0.37641)
    assert all(x["fwd"] < x["tgt"] and 0.0001 <= x["tgt"] - x["fwd"] <= 0.0004 for x in r.values())  # сдвиг по слову владельца: 0,0001–0,0004
    assert pop["gate_same"] and pop["choice_fwd"] == pop["choice_tgt"] == "E2"
    assert len(r) == 15  # 13 ступеней + R9 + FINAL


def test_k1e1_by_forecast_equals_independent_recount_from_saved_release_series(pop):
    d = sser.read_frame(K1E1_FULL)
    d = d[d["rv"] > 0]
    ratio = d["rv"] / d["f"]
    want = float((ratio - np.log(ratio) - 1).groupby(d["ticker"]).mean().mean())
    assert pop["rows"]["K1E1"]["fwd"] == pytest.approx(want, abs=1e-9)


def test_by_forecast_refuses_when_common_rows_differ_from_stored_series(fr):
    bad = fr["E2"]["full"].copy()
    bad.loc[bad.index[100], "f"] *= 1.0000001
    with pytest.raises(SystemExit):
        v1.by_forecast("E2", bad)


def test_popravka_file_equals_build_and_table_numbers_agree(pop):
    assert v1_out.cmd_popravka_check(pop) == []


def test_mutant_target_date_given_as_forecast_date_is_caught(pop):
    swapped = {**pop, "rows": {k: {"fwd": x["tgt"], "tgt": x["fwd"]} for k, x in pop["rows"].items()}}
    bad = v1_out.cmd_popravka_check(swapped)
    assert any("не равен сборке" in b for b in bad) and any("R9" in b or "FINAL" in b for b in bad)  # файл и числа R9, FINAL таблицы V1 расходятся с подменой


def test_popravka_text_mentions_owner_words_and_prints_no_2026_values(pop):
    t = (S.REZ / "POPRAVKA_2026.md").read_text(encoding="utf-8")
    assert v1_text.P1 in t and v1_text.OKNO in t and "«2026 не открывалась»" in t and "05.01.2026" in t
    assert "2026-01" not in t  # даты — только ДД.ММ.ГГГГ; в тексте только итоги метрики и счётчик пар
