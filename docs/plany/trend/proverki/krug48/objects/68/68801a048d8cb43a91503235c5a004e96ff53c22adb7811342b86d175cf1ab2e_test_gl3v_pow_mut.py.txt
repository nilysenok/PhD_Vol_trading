"""Р7-POW: мутации (подложенные ошибки) — тесты известных ответов обязаны их поймать. Реальные данные не читаются."""
import numpy as np

from models_v2.gl3v.pow import mde


def test_mutation_lag_zero_at_h22_is_caught(monkeypatch):
    """Мутант «лаг HAC = 0 при h22»: SE занижен в ≈ 3,8 раза, MDE на длинном горизонте тоже."""
    assert mde.known_answer_failures() == []
    orig = mde.lag_for_rule
    monkeypatch.setattr(mde, "lag_for_rule", lambda rule, T, h: 0 if h == 22 else orig(rule, T, h))
    bad = mde.known_answer_failures()
    assert bad and any("h22" in b for b in bad)


def test_mutation_lag_zero_shrinks_mde_by_known_factor(monkeypatch):
    """Размер ошибки мутанта: MDE(0,8) при лаге 0 меньше честного в ≈ √(h·2/3) раз на MA(h−1)."""
    rng = np.random.default_rng(11)
    h, m = 22, 60000
    x = np.convolve(rng.normal(size=m + h - 1), np.ones(h), mode="valid")
    d = np.datetime64("2018-01-01") + np.arange(m)
    honest = mde.analyse(x, d, h, "nw")["mde80"]
    monkeypatch.setattr(mde, "lag_for_rule", lambda rule, T, hh: 0)
    wrong = mde.analyse(x, d, h, "nw")["mde80"]
    assert 3.3 < honest / wrong < 4.3


def test_mutation_two_sided_critical_value_is_caught(monkeypatch):
    """Мутант «z для двустороннего α = 0,10» (1,645 вместо 1,2816): iid-тест MDE(0,5) = z·σ/√n ловит."""
    monkeypatch.setattr(mde, "crit_and_factor", lambda rule, T, h: (1.6448536269514722, 1.0))
    assert any("MDE(0,5)" in b for b in mde.known_answer_failures())


def test_mutation_hln_applied_to_nw_rule_is_caught(monkeypatch):
    """Мутант «множитель HLN применён у правила R2/A5» (в нём его нет, f = 1): MDE(0,5) завышается на 1/f − 1 ≈ 11 % — различие заметно."""
    rng = np.random.default_rng(12)
    x = rng.normal(0.0, 1.0, 400)
    d = np.datetime64("2018-01-01") + np.arange(400)
    honest = mde.analyse(x, d, 22, "nw")
    monkeypatch.setattr(mde, "crit_and_factor", lambda rule, T, h: (1.2815515655446004, 0.9))
    wrong = mde.analyse(x, d, 22, "nw")
    assert abs(wrong["mde50"] / honest["mde50"] - 1) > 0.05
