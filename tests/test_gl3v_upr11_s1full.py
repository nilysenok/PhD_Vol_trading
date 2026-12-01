"""UPR11, лист П1 (толкование (141)): ворота full простой HAR-J h5. Мутанты: «закрыто + 1» в переоценке S1 (обучение по парам с t⁺ в тестовом году) и «ворота full выключены» (`gates.full_ok` всегда да).
Тесты только читают боевые файлы; в реестр и в каталог рядов не пишут (№ 226)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.upr11 import gates, harj, s1full, spec as S

CFG = S.cfg_of("HJ5", ["S1"])


@pytest.fixture(scope="module")
def panel_dev():
    return harj.panel("dev")


def mutant_rows(pr, cfg, a):
    """Мутант «закрыто + 1»: обучение — все пары с датой раньше года a (последний год включён, его t⁺ частично в году a)."""
    return pr.index[pr["date"].dt.year < a].to_numpy(), pd.Timestamp(a - 1, 12, 31)


def by_year(panel):
    s = harj.series_of(CFG, "dev", p=panel)
    return s.groupby(s["date"].dt.year)["f"].apply(lambda x: x.to_numpy()).to_dict()


def test_s1_spec_is_declared():
    assert CFG.k == 2 and CFG.sig and CFG.het == "pool" and CFG.jump and CFG.rv == "d_wm" and harj.anchors_in(CFG.k, S.DEV_YEARS) == [2017, 2019, 2021]


def test_s1_future_targets_do_not_change_earlier_forecasts_and_closed_plus_one_mutant_is_caught(panel_dev, monkeypatch):
    """Цели пар с датой ≥ 2018 искажены: прогнозы 2017–2020 (якоря 2017 и 2019 обучены на датах до 2018) не меняются, 2021 меняется; мутант «закрыто + 1» меняет безопасные годы."""
    p2 = panel_dev.copy()
    late = (p2["date"] >= pd.Timestamp(2018, 1, 1)).to_numpy()
    p2.loc[late, "y5"] = p2.loc[late, "y5"] * 3.0
    a, b = by_year(panel_dev), by_year(p2)
    safe = (2017, 2018, 2019, 2020)
    for y in safe:
        assert np.array_equal(a[y], b[y]), y
    assert not np.array_equal(a[2021], b[2021])  # искажение достигает прогнозов, когда обучение его видит
    monkeypatch.setattr(harj, "train_rows", mutant_rows)
    am, bm = by_year(panel_dev), by_year(p2)
    assert any(not np.array_equal(am[y], bm[y]) for y in safe), "мутант «закрыто + 1» не пойман"


def test_walk_goes_to_next_step_only_after_failure_and_stops_at_first_pass():
    calls = []
    full = {"S1": 0.80, "P1": 0.70, "R2": 0.60}

    def f(k):
        calls.append(k)
        return full[k]

    r = s1full.walk(s1full.LADDER, f, 0.740)
    assert r["winner"] == "UPR11.HJ5.P1" and calls == ["S1", "P1"] and [t["ok"] for t in r["tried"]] == [False, True]
    assert s1full.walk(s1full.LADDER, lambda k: 0.5, 0.740)["winner"] == "UPR11.HJ5.S1"
    assert s1full.walk(s1full.LADDER, lambda k: 0.9, 0.740)["winner"] is None


def test_mutation_gate_off_is_caught_by_walk(monkeypatch):
    honest = s1full.walk(s1full.LADDER, lambda k: {"S1": 0.80, "P1": 0.70, "R2": 0.60}[k], 0.740)["winner"]
    monkeypatch.setattr(gates, "full_ok", lambda m, t: True)  # мутант: ворота full выключены
    mutant = s1full.walk(s1full.LADDER, lambda k: {"S1": 0.80, "P1": 0.70, "R2": 0.60}[k], 0.740)["winner"]
    assert honest == "UPR11.HJ5.P1" and mutant == "UPR11.HJ5.S1" and honest != mutant


def _force_full(monkeypatch, value):
    orig = s1full.m17_of
    monkeypatch.setattr(s1full, "m17_of", lambda fr, stage: value if stage == "full" else orig(fr, stage))


def test_real_series_pass_gate_and_check_is_clean():
    assert s1full.check() == []
    nm = s1full.numbers()
    t = s1full.tried_list(nm)
    assert t[0]["id"] == "UPR11.HJ5.S1" and t[0]["ok"] and t[0]["m17_full"] <= nm["target"] == 0.740
    assert abs(nm["stages"]["S1"]["m17"]["dev"] - 0.3802) < 5e-5  # dev совпадает с отчётом UPR11


def test_check_flags_failed_gate_and_gate_off_mutant_hides_it(monkeypatch):
    _force_full(monkeypatch, 0.80)
    assert any("не прошла ворота" in b for b in s1full.check())  # честные ворота: S1 не прошла, а P1 не посчитана
    monkeypatch.setattr(gates, "full_ok", lambda m, t: True)
    assert s1full.check() == []  # мутант скрывает провал — именно поэтому предыдущая проверка обязана падать на нём


def test_report_equals_rebuild_and_substituted_number_is_caught(tmp_path, monkeypatch):
    txt = s1full.out_path().read_text()
    assert txt == s1full.build() and s1full.main(["--check"]) == 0
    m = f"{s1full.numbers()['stages']['S1']['m17']['full']:.4f}"
    p = tmp_path / "S1_FULL.md"
    p.write_text(txt.replace(m, "0.6000", 1))
    monkeypatch.setattr(s1full, "out_path", lambda: p)
    assert s1full.main(["--check"]) == 1


def test_series_names_carry_window_and_write_refuses_overwrite():
    for s in s1full.STAGES:
        assert f".{s}." in S.series_path("HJ5", "S1", s).name and S.series_path("HJ5", "S1", s).exists()
    with pytest.raises(SystemExit):
        s1full.write_series("S1", {"cfg": CFG})
