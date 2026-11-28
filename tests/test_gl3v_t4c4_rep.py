"""Р4-T4C4b: отчёты счёта цикла 4 — известный ответ сравнения F с моделью (знак, p), вырожденная пара, Холм с m = 9, отказ принятой новой ступени на full, сверка М17 отчёта с единицей счёта,
N на день регистрации, F ≡ B0 у резерва, `rep --check` ничего не пишет и совпадает с файлами.

Мутации: пара a/b поменяна местами (знак DM); N Холма = числу строк; допуск новой ступени на full без регистрации; ряд единицы подменён (М17 отчёта ≠ счёта); N программы — по всему живому реестру.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import core, family
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import fullser, rep, reg, tabs
from tests.gl3v_t4c4_helpers import caught

TICK = [f"T{i:02d}" for i in range(17)]


def synth_pair(noise_f: float, noise_b: float, seed: int = 3):
    """17 бумаг, 2017–2021, ~1250 дат; ln прогнозов = ln истины + шум (шумный ряд хуже по QLIKE)."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", "2021-12-31")
    key = pd.DataFrame([(x, t) for x in d for t in TICK], columns=["date", "ticker"])
    lt = rng.normal(-8.0, 0.4, len(key))
    key["y"] = np.exp(lt)
    ser = {"F": lt + noise_f * rng.normal(size=len(key)), "H": lt + noise_b * rng.normal(size=len(key)),
           "X": lt + 0.4 * rng.normal(size=len(key)), "L": lt + 0.4 * rng.normal(size=len(key)), "B0": lt + noise_b * rng.normal(size=len(key))}
    return key, ser


def test_compare_known_answer_better_series_has_small_p_and_positive_advantage():
    key, ser = synth_pair(0.1, 0.6)
    t = tabs.tables(key, ser, "dev")
    r = tabs.compare(t, 5, bases=["H"]).iloc[0]
    assert r["adv_pct"] > 0 and r["p_nw"] < 0.01 and r["p_boot"] < 0.01
    assert r["n_better"] == 17 and r["years_better"] == 5 and r["n_years"] == 5 and not r["same_series"]


def test_compare_worse_series_has_large_p():
    key, ser = synth_pair(0.6, 0.1)
    r = tabs.compare(tabs.tables(key, ser, "dev"), 5, bases=["H"]).iloc[0]
    assert r["adv_pct"] < 0 and r["p_nw"] > 0.9


def test_mutation_swapped_pair_sign_is_caught(monkeypatch):
    key, ser = synth_pair(0.1, 0.6)
    t = tabs.tables(key, ser, "dev")

    def honest():
        assert tabs.compare(t, 5, bases=["H"], with_boot=False).iloc[0]["p_nw"] < 0.01

    honest()
    orig = tabs.pair_table
    monkeypatch.setattr(tabs, "pair_table", lambda L, a, b, years: orig(L, b, a, years))
    assert caught(honest), "мутант «a и b перепутаны» не пойман: знак DM не проверяется"


def test_identical_series_is_degenerate_with_p_one():
    key, ser = synth_pair(0.3, 0.3)
    ser["L"] = ser["F"].copy()
    r = tabs.compare(tabs.tables(key, ser, "dev"), 22, bases=["L"]).iloc[0]
    assert r["same_series"] and r["p_nw"] == 1.0 and r["p_boot"] == 1.0 and r["adv_pct"] == 0.0


def test_sum_of_d_equals_m17_difference():
    key, ser = synth_pair(0.1, 0.6)
    t = tabs.tables(key, ser, "dev")
    assert abs(core.sum_check(tabs.pair_table(t["L"], "F", "H", range(2017, 2022)))) < 1e-12


def test_holm_family_uses_declared_nine_not_row_count():
    p = family.holm_family([0.01, 0.2, 0.5], "main")
    assert p[0] == pytest.approx(0.09)  # m = 9, не 3 (0,03)

    def wrong_n():
        assert family.holm_family([0.01] * 3, "main")[0] == pytest.approx(0.03)

    assert caught(wrong_n)


def test_goals_are_scale_o_values():
    assert tabs.GOAL == {1: 0.300, 5: 0.600, 22: 0.700}
    assert tabs.model_name(5, "H") == "HAR-C" and tabs.model_name(1, "H") == "HAR-J"


def test_full_refuses_new_accepted_stage_without_registration():
    fullser.check_chain(1, {"chain": ["D1"]})
    fullser.check_chain(5, {"chain": []})
    for h, ch in ((1, ["D1", "E1"]), (5, ["E5"]), (22, ["E4"]), (1, [])):
        with pytest.raises(C2.NotFrozen):
            fullser.check_chain(h, {"chain": ch})


def test_dev_table_refuses_series_that_differs_from_unit_score():
    u = fullser.dev_unit(5)
    assert rep.dev_tables(5, u)["m17"]["F"] == pytest.approx(u["scores"]["F"]["m17"], abs=1e-9)
    bad = {**u, "series": {**u["series"], "F": np.asarray(u["series"]["F"]) + 0.1}}
    with pytest.raises(RuntimeError):
        rep.dev_tables(5, bad)


def test_n_registered_ignores_rows_after_last_cycle_4_row(monkeypatch):
    base = tabs.n_registered()
    rows = reestr.read()
    extra = [dict(rows[-1], id=f"ZZ.{i}", h="9") for i in range(5)]
    monkeypatch.setattr(reestr, "read", lambda path=reestr.REESTR: rows + extra)
    assert tabs.n_registered() == base
    assert base >= len(reg.k_ids()) + sum(len(reg.ids(h)) for h in reg.HS)


def test_reserve_full_series_f_equals_b0_bitwise():
    for h in (5, 22):
        key, ser, r = fullser.full_series(h, fullser.dev_unit(h))
        assert r is None and np.array_equal(ser["F"], ser["B0"]) and len(key) == len(ser["F"])


def test_report_check_matches_files_and_writes_nothing():
    names = ["C4_DEV.md", "C4_FULL.md", "C4_FULL_STATS.csv", "C4_R1.csv"]
    h0 = {n: hashlib.sha256((rep.DOC / n).read_bytes()).hexdigest() for n in names}
    rep.main(["--check"])
    assert h0 == {n: hashlib.sha256((rep.DOC / n).read_bytes()).hexdigest() for n in names}
    assert all(Path(rep.DOC / n).exists() for n in names)


def test_report_check_catches_substituted_number(tmp_path, monkeypatch):
    out = rep.outputs()
    for n, s in out.items():
        (tmp_path / n).write_text(s, encoding="utf-8")
    (tmp_path / "C4_FULL.md").write_text(out["C4_FULL.md"].replace("не достигнута", "достигнута", 1), encoding="utf-8")
    monkeypatch.setattr(rep, "DOC", tmp_path)
    with pytest.raises(SystemExit):
        rep.main(["--check"])
