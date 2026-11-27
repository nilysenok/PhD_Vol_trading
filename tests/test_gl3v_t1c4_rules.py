"""T1 цикл 4, ADD1, U5 (лист Р3-T1H): правило принятия, выбор, правило (10), КЛ1 по закрытым парам, проверки отчётов (подмена числа, --check не пишет).
Подложенные ошибки (mutations.md № 103, 125, 158, 164, 178/215, 219): Холм m = 1, контроль не учтён, обратное направление DM, граница 2 %, цель 0,900, подмена числа в таблице."""
from __future__ import annotations

import hashlib
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1 import rules
from models_v2.gl3v.t1c3b import ad_report
from models_v2.gl3v.t1c4 import c4_report, c4_tables as T4, u5_report, u5_tables as U


def test_holm_uses_three_hypotheses_not_one():
    p = np.array([0.02, 0.03, 0.5])
    h3, h1 = stats.holm(p), p
    assert np.allclose(h3, [0.06, 0.06, 0.5]) and not np.allclose(h3, h1)


def _m(delta=2.0):
    return {"delta": delta, "better_years": 4, "worst_pct": 1.0, "ticker_better": 15, "p1": 0.01}


def test_control_explaining_effect_blocks_acceptance():
    """Контроль ≥ 0,5·Δ → условие 6 нарушено; мутант «контроль не учтён» (ctrl None) принимает — обязан отличаться."""
    assert not rules.conditions(_m(), 0.01, 1.2, None)["accepted"]
    assert rules.conditions(_m(), 0.01, 0.4, None)["accepted"]
    assert rules.conditions(_m(), 0.01, None, None)["accepted"] != rules.conditions(_m(), 0.01, 1.2, None)["accepted"]


def test_pick_simplest_within_half_point_of_best():
    rows = pd.DataFrame({"hyp": ["H1", "H2", "H3"], "delta": [2.4, 1.95, 1.0], "accepted": [True, True, True]})
    assert T4.pick(rows) == "H2"  # H2 проще H1 и в пределах 0,5 п.п. от лучшей
    rows["delta"] = [3.0, 1.95, 1.0]
    assert T4.pick(rows) == "H1"  # H2 хуже лучшей больше чем на 0,5
    rows["accepted"] = False
    assert T4.pick(rows) is None


def test_ctrl_summary_permutation_p_and_share():
    s = T4.ctrl_summary([-1.0] * 19 + [2.5], 2.0)
    assert s["n_ge_half"] == 1 and np.isclose(s["p_perm"], (1 + 1) / 21)
    assert T4.ctrl_summary([-1.0] * 20, 2.0)["p_perm"] == pytest.approx(1 / 21)


def _tab(m_k, p_k, m_c=0.61):
    return pd.DataFrame({"key": ["FINAL", "K6x0", "HARC"], "params": [25, 20, 20], "inputs": [2, 1, 2], "M17_full_KL1": [0.64, m_k, m_c],
                         "p1_dev_precise_better": [0.01, p_k, np.nan]})


def test_rule10_simple_passes_and_fails_on_each_condition():
    assert U.decide(_tab(0.62, 0.30))["simple"] == "K6x0"  # цель и dev выполнены
    assert U.decide(_tab(0.62, 0.049))["simple"] == "HARC"  # dev: точная значимо лучше
    assert U.decide(_tab(0.80, 0.30))["simple"] == "HARC"  # цель 0,740 не достигнута
    assert U.decide(_tab(0.62, 0.30))["recommended"] == "K6x0"
    assert U.decide(_tab(0.622, 0.30, 0.61))["recommended"] == "K6x0"  # 0,622/0,61 = 1,0197 ≤ 1,02
    assert U.decide(_tab(0.623, 0.30, 0.61))["recommended"] == "HARC"  # 1,0213 > 1,02: граница 2 % работает
    assert U.decide(_tab(0.7, 0.30, 0.61))["recommended"] == "HARC"  # 0,7/0,61 > 1,02


def test_rule10_mutations_goal_090_and_border_are_caught():
    """Мутанты: цель 0,900 вместо 0,740 принимает M17 0,80; граница 2 % → 20 % принимает 0,70 — обычное правило их отвергает."""
    assert U.GOAL == 0.740 and U.MAX_WORSE == 1.02
    assert U.decide(_tab(0.80, 0.30))["simple"] != "K6x0"


def _syn_L(better: str) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2019-01-01", periods=400)
    base = rng.uniform(0.2, 0.6, len(d))
    a, b = base * (0.8 if better == "a" else 1.2), base
    return pd.DataFrame({"date": d, "ticker": "x", "a": a, "b": b})


def test_dm_direction_precise_better():
    """stats.dm(L, простая, точная): p1 мал, если точная (alt) лучше; мутант (аргументы переставлены) даёт обратное."""
    La, Lb = _syn_L("a"), _syn_L("b")
    ok = stats.dm(La, "b", "a", 5)["nw"]["p1"]
    rev = stats.dm(La, "a", "b", 5)["nw"]["p1"]
    assert ok < 0.01 and rev > 0.99 and stats.dm(Lb, "b", "a", 5)["nw"]["p1"] > 0.99


def test_kl1_uses_only_closed_pairs():
    """КЛ1 на дату d не зависит от пар с t⁺ > d: подмена rv у строк с t⁺ > d_query не меняет множитель в d_query."""
    d = pd.bdate_range("2019-01-01", periods=300)
    rng = np.random.default_rng(1)
    fr = pd.DataFrame({"date": d, "ticker": "a", "rv": rng.uniform(0.5, 2, 300), "f": 1.0, "tp": d + pd.offsets.BDay(5)})
    k0 = pit.factor(fr, "KL1")
    fr2 = fr.copy()
    late = fr2["tp"] > d[200]
    fr2.loc[late, "rv"] = 50.0
    k1 = pit.factor(fr2, "KL1")
    assert np.array_equal(k0[:201], k1[:201]) and not np.array_equal(k0[250:], k1[250:])


def test_reproduces_kal_full():
    assert max(U.gate_kal().values()) <= 1e-9


def _snap(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}


def test_c4_check_ok_reads_only_and_catches_substituted_number(tmp_path, monkeypatch):
    before = _snap(T4.DOCS)
    assert c4_report.check() == [] and _snap(T4.DOCS) == before  # --check не пишет
    d = tmp_path / "C4"
    shutil.copytree(T4.DOCS, d)
    monkeypatch.setattr(c4_report, "D", d)
    st = (d / "dev_stage.csv").read_text().replace("0.9597289890222006", "0.0597289890222006")
    (d / "dev_stage.csv").write_text(st)
    assert any("dev_stage.csv" in m for m in c4_report.check())


def test_add1_and_u5_check_ok_and_catch_substitution(tmp_path, monkeypatch):
    assert ad_report.check() == [] and u5_report.check() == []
    d = tmp_path / "U"
    shutil.copytree(U.DOCS, d)
    monkeypatch.setattr(u5_report, "D", d)
    (d / "u5_variants.csv").write_text((d / "u5_variants.csv").read_text().replace("0.6105841192044243", "0.5105841192044243"))
    assert any("u5_variants.csv" in m for m in u5_report.check())


def test_c4_report_mutation_selected_hypothesis_is_refused(tmp_path, monkeypatch):
    """Если в decision.json появилась принятая гипотеза, отчёт «ни одна не принята» обязан быть отвергнут (нужен лист full)."""
    d = tmp_path / "C4"
    shutil.copytree(T4.DOCS, d)
    monkeypatch.setattr(c4_report, "D", d)
    (d / "decision.json").write_text((d / "decision.json").read_text().replace('"selected": null', '"selected": "H2"'))
    assert any("принята гипотеза" in m for m in c4_report.check())


def test_qlike_direction_known_answer():
    assert evalq.qlike(1.0, 1.0) == 0.0 and evalq.qlike(2.0, 1.0) > 0 and evalq.qlike(1.0, 2.0) > 0
