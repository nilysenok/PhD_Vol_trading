"""T2S7: решение «улучшение» A1–A7 на синтетике с известным ответом: все три зерна (№ 221 а), строгий dev (70), порог A1, A3 по зёрнам, R2 — справка, калибровка на собственном ряде (37), победитель по порядку простоты, запись один раз."""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import calc as kcalc
from models_v2.gl3v.t2 import rule
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s7 import dec, spec as S

TICK = [f"T{i:02d}" for i in range(17)]
YEARS = tuple(range(2017, 2022))


def make(s_noise: float, noise_seed: int, bias: float = 1.0, same_after=None) -> pd.DataFrame:
    """Панель 17 бумаг × 5 лет × 48 дат: цель rv общая (seed 1), прогноз = E[rv]·bias·exp(шум зерна). `same_after` — года, где прогноз = базовому без шума (кандидат не лучше базы)."""
    rng = np.random.default_rng(1)
    dates = pd.to_datetime([f"{y}-{m:02d}-{d:02d}" for y in YEARS for m in range(1, 13) for d in (3, 10, 17, 24)])
    n = len(dates) * 17
    mu = np.repeat(rng.normal(-1, 0.3, size=len(dates)), 17)
    rv = np.exp(mu + rng.normal(0, 0.5, size=n))
    f = np.exp(mu + 0.125) * bias * np.exp(np.random.default_rng(noise_seed).normal(0, s_noise, size=n))
    d = pd.DataFrame({"date": np.repeat(dates, 17), "ticker": TICK * len(dates), "rv": rv, "f": f})
    d["step"], d["trees"] = d["date"].dt.year, 60
    if same_after:
        base = make(0.3, noise_seed)
        m = d["step"].isin(same_after).to_numpy()
        d.loc[m, "f"] = base.loc[m, "f"].to_numpy()
    return d


def seeds_of(s_noise: float, bias: float = 1.0, same_after=None) -> dict:
    return {s: make(s_noise, 100 + s, bias, same_after) for s in S.SEEDS}


@pytest.fixture
def C(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    return replace(S.C, decisions=tmp_path / "d.json", out=out)


@pytest.fixture
def stub(C, monkeypatch):
    """Подмена тяжёлого: чтение рядов, калибровка, М17. Логика решения (A1–A7, R2, окно, запись) — боевая."""
    state = {"cand": seeds_of(0.1), "base": seeds_of(0.3), "calls": []}
    for k in C.cand:
        for p in C.files(k, "dev", C.seeds):
            p.write_bytes(b"x")
    monkeypatch.setattr(reg, "have", lambda h: {i for k in C.cand for i in dec.lad.need_ids(C, k)})
    monkeypatch.setattr(dec.sel, "raw_frames", lambda files, h: [object() for _ in files])
    monkeypatch.setattr(dec.sel, "rows_dev", lambda raw, label, h: (state["calls"].append(("rows_dev", label, tuple(map(id, raw)))) or [{"variant": "KL1", "accepted": False}], "KL0"))
    monkeypatch.setattr(dec.sel, "final_frames", lambda raw, kl, label, h: [])
    monkeypatch.setattr(dec.sel, "m17_pair", lambda raw, fin, h, w: {"M17": 0.5})
    monkeypatch.setattr(dec, "base_frames", lambda C: state["base"])
    monkeypatch.setattr(dec, "seed_frames", lambda C, files, seeds, kl, label: state["cand"])
    return state


def test_better_candidate_on_all_seeds_is_accepted_and_record_is_plain_json(C, stub):
    d = dec.decide(C, "E80")
    assert d["accepted"] is True and all(d["A"]["A"].values()) and d["A"]["gain_pct"] > 1.0 and d["pick"] == "KL0"
    assert dec.dec(C)["E80"]["A"]["A"] == d["A"]["A"] and all(isinstance(v, bool) for v in d["A"]["A"].values()) and d["r2"]["pass"] is True
    assert [r["status"] for r in dec.status(C)] == ["принята", "к счёту"] and dec.next_ids(C) == ["E120"]


def test_equal_candidate_is_not_accepted_and_decision_written_once(C, stub):
    stub["cand"] = seeds_of(0.3)  # те же шумы зёрен, что у базы: эффект нулевой
    d = dec.decide(C, "E80")
    assert d["accepted"] is False and d["A"]["A"]["A1"] is False and abs(d["A"]["gain_pct"]) < 1e-9
    with pytest.raises(SystemExit):
        dec.decide(C, "E80")  # решение пишется один раз


def test_decision_uses_all_three_seeds_not_first_mutation_221a(C, stub, monkeypatch):
    """Мутант «одно зерно вместо среднего» (№ 221 а): кадров меньше числа зёрен — отказ до записи; решение не принимается по первому зерну."""
    monkeypatch.setattr(dec.sel, "raw_frames", lambda files, h: [object()])
    with pytest.raises(SystemExit, match="221"):
        dec.decide(C, "E80")
    assert not C.decisions.exists()
    monkeypatch.setattr(dec.sel, "raw_frames", lambda files, h: [object() for _ in files])
    stub["cand"] = {42: stub["cand"][42]}  # правило сравнения тоже не принимает неполный набор зёрен
    with pytest.raises(KeyError):
        dec.decide(C, "E80")
    assert not C.decisions.exists()


def test_a3_candidate_worse_on_one_seed_is_not_accepted_although_mean_better(C, stub):
    stub["cand"] = {42: make(0.1, 142), 43: make(0.1, 143), 44: make(0.35, 144)}  # третье зерно чуть хуже базы (шум 0,35 против 0,3)
    d = dec.decide(C, "E80")
    A = d["A"]
    assert A["gain_pct"] > 0 and A["seeds_gain"][2] < 0 and A["A"]["A3"] is False and d["accepted"] is False


def test_threshold_a1_known_answer_and_mutation_without_threshold_is_caught(C, stub, monkeypatch):
    """Малый, но устойчивый эффект (0 < эффект < 1,0 %): честное правило отказывает по A1, мутант «порог снят» принимает."""
    stub["base"], stub["cand"] = seeds_of(0.2, bias=1.10), seeds_of(0.2, bias=1.10)
    stub["cand"] = {s: d.assign(f=d["f"] * 0.985) for s, d in stub["cand"].items()}
    d = dec.decide(C, "E80")
    assert 0 < d["A"]["gain_pct"] < 1.0 and d["A"]["A"]["A1"] is False and d["accepted"] is False
    monkeypatch.setattr(dec, "rule_thr", lambda C: 0.0)
    assert dec.decide(C, "E120")["accepted"] is True


def test_r2_is_reference_only_does_not_enter_the_decision(C, stub):
    """Кандидат лучше в 3 годах из 5, в остальных равен базе: R2 (≥ 3 лет) выполнено, A2 (≥ 4 лет) — нет; решение — по A1–A7 (справка не критерий)."""
    stub["cand"] = seeds_of(0.1, same_after=(2020, 2021))
    d = dec.decide(C, "E80")
    assert d["r2"]["pass"] is True and d["A"]["A"]["A2"] is False and d["accepted"] is False


def test_replacing_rule_by_non_inferiority_42_is_caught(C, stub):
    """Мутант «замена правила на (42)»: решение не использует потерю/верхнюю границу (42) — в записи нет ключа `ni`, ключи A1–A7 есть."""
    d = dec.decide(C, "E80")
    assert "ni" not in d and set(d["A"]["A"]) == {f"A{i}" for i in range(1, 8)}


def test_calibration_is_chosen_on_candidates_own_series(C, stub):
    """(37): выбор КЛ — на кадрах ряда самого кандидата и с его меткой, не базы."""
    dec.decide(C, "E120")
    (name, label, raw_ids), = stub["calls"]
    assert name == "rows_dev" and label == "T2S7.E120" and len(raw_ids) == 3


def test_decide_refused_when_not_registered_or_series_missing_writes_nothing(C, monkeypatch):
    with pytest.raises(SystemExit):
        dec.decide(C, "E80")  # нет регистрации и ряда
    monkeypatch.setattr(reg, "have", lambda h: {i for k in C.cand for i in dec.lad.need_ids(C, k)})
    with pytest.raises(SystemExit):
        dec.decide(C, "E80")  # регистрация есть, ряда нет
    assert not C.decisions.exists()


def test_decide_refuses_candidate_with_other_seeds_than_base(C, stub, monkeypatch):
    monkeypatch.setattr(dec.lad, "need_ids", lambda C, k: [])
    other = replace(C, cand={**C.cand, "E80": ("CAP", "x", {"cap": 80, "seeds": (42,)})})
    for p in other.files("E80", "dev", (42,)):
        p.write_bytes(b"x")
    monkeypatch.setattr(dec.sel, "raw_frames", lambda files, h: [object() for _ in files])
    with pytest.raises(SystemExit, match="221"):
        dec.decide(other, "E80")


def put(C, k, accepted):
    reg.save_decision(C.decisions, {"id": k, "accepted": accepted, "pick": "KL0", "cfg": asdict(C.cfg_of(k))})


def test_winner_none_single_and_simpler_wins_unless_complex_better_by_one_percent(C, monkeypatch):
    assert dec.winner(C) is None
    put(C, "E80", False)
    assert dec.winner(C) is None
    put(C, "E120", True)
    fr = {"E80": seeds_of(0.1), "E120": seeds_of(0.1)}
    monkeypatch.setattr(dec, "seed_frames", lambda C, files, seeds, kl, label: fr[label.split(".")[1]])
    assert dec.winner(C) == "E120"  # принята единственная
    C2 = replace(C, decisions=C.decisions.with_name("d2.json"))
    put(C2, "E80", True)
    put(C2, "E120", True)
    assert dec.winner(C2) == "E80"  # E120 не лучше E80 на ≥ 1,0 %: остаётся более простая
    fr["E120"] = seeds_of(0.03)
    assert dec.winner(C2) == "E120"  # лучше на ≥ 1,0 % при A2–A7: заменяет


def test_strict_dev_window_has_no_pairs_closed_after_2021_on_real_base_series():
    """(70): кадры решения не содержат строк с t⁺ > 31.12.2021; мутант «окно по году даты» (без строгой обрезки) такие строки оставляет."""
    base = dec.base_frames(S.C)
    assert set(base) == set(S.SEEDS)
    tp = kcalc._tp_table()[["date", "ticker", "tp22"]]
    for d in base.values():
        m = d.merge(tp, on=["date", "ticker"], how="left")
        assert m["tp22"].max() <= pd.Timestamp("2021-12-31") and d["date"].dt.year.max() == 2021
    raw = sel.raw_frames([[p] for p in S.BASE_FILES], 22)[0]
    by_year = raw[raw["date"].dt.year <= 2021].merge(tp, on=["date", "ticker"], how="left")
    assert (by_year["tp22"] > pd.Timestamp("2021-12-31")).sum() > 0 and len(by_year) > len(base[42])


def test_rule_thresholds_are_the_declared_ones():
    """Критерии не менялись (Ж-323 п. 8): порог A1 — 1,0 %, окно — строгий dev; правило — `t2.rule.compare`."""
    assert S.THR == 1.0 and S.C.state["thr"] == 1.0 and rule.YEARS == tuple(range(2017, 2022)) and dec.rule_thr(S.C) == 1.0
