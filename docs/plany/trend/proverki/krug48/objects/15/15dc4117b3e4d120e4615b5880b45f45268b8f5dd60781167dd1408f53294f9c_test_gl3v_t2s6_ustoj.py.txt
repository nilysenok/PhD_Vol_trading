"""T2S6: показатели устойчивости u1…u4 — известный ответ на подменённых расчётах, независимые наборы зёрен, сдвиг переоценки, запись один раз, регистрация до счёта."""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s6 import calc, chain, mem, spec as S, ustoj


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


@pytest.fixture
def C(tmp_path, monkeypatch):
    c = replace(S.C, decisions=tmp_path / "d.json")
    monkeypatch.setattr(S, "C", c)
    monkeypatch.setattr(ustoj, "PATH", tmp_path / "USTOJ.csv")
    return c


def accept(C, k):
    reg.save_decision(C.decisions, {"id": k, "accepted": True, "pick": "KL0", "ni": {"loss_pct": 0.0, "upper90_pct": 0.0}, "cfg": asdict(chain.cfg_of(C, k))})


def stub(monkeypatch):
    """Подмена расчётов: «кадр» = (сдвиг, первое зерно); М17 = 0,5 + 0,001·зерно0 (+0,01 при сдвиге); годы и бумаги — детерминированные функции."""
    monkeypatch.setattr(mem, "raws", lambda cx, cfg, seeds, years: (cfg.shift, seeds[0]))
    monkeypatch.setattr(mem, "loss_table", lambda raw, kl="KL0": raw)
    monkeypatch.setattr(mem, "m17_of", lambda L, w: 0.5 + 0.001 * L[1] + (0.01 if L[0] else 0.0))
    monkeypatch.setattr(mem, "by_year", lambda L, w="dev": {y: 0.4 + 0.01 * (y - 2016) + 0.0001 * L[1] for y in mem.DEV})
    monkeypatch.setattr(mem, "by_ticker", lambda L, w="dev": pd.Series({"A": 0.3, "B": 1.0 + 0.0001 * L[1]}))


def test_seed_sets_are_disjoint_and_first_set_is_declared_seeds():
    for n in (1, 3, 10):
        ss = ustoj.seed_sets(n)
        assert len(ss) == ustoj.R == 10 and all(len(s) == n for s in ss) and len({x for s in ss for x in s}) == n * ustoj.R
        assert ss[0] == tuple(range(42, 42 + n))
    assert ustoj.seed_sets(10)[0] == S.SEEDS10


def test_indicators_known_answer(monkeypatch):
    stub(monkeypatch)
    r = ustoj.indicators(None, S.BASE_CFG, "KL0")  # n = 1: зёрна набора r — 42 + r
    m = np.array([0.5 + 0.001 * (42 + k) for k in range(10)])
    assert r["n_seeds"] == 1 and r["kl"] == "KL0"
    assert r["m17_dev"] == pytest.approx(m.mean()) and r["u1"] == pytest.approx(100 * m.std(ddof=1) / m.mean())
    assert r["u2_year"] == 2021 and r["u2"] == pytest.approx(0.4 + 0.05 + 0.0001 * np.mean([42 + k for k in range(10)]))
    assert r["u3"] == pytest.approx((1.0 + 0.0001 * np.mean([42 + k for k in range(10)])) / m.mean())
    assert r["u4"] == pytest.approx(np.mean(np.abs((m + 0.01) / m - 1)) * 100)


def test_shift_mutation_u4_is_zero_when_shift_not_applied(monkeypatch):
    """Мутант «сдвиг переоценки не передан»: u4 обнуляется — известный ответ его ловит (u4 > 0 при честном пути)."""
    stub(monkeypatch)
    assert ustoj.indicators(None, S.BASE_CFG, "KL0")["u4"] > 0.5
    real = ustoj.replace
    monkeypatch.setattr(ustoj, "replace", lambda cfg, **kw: real(cfg, **{k: 0 for k in kw}))
    assert ustoj.indicators(None, S.BASE_CFG, "KL0")["u4"] == 0.0


def test_versions_are_current_recommended_plus_accepted(C):
    assert set(ustoj.versions()) == {"REC"}
    accept(C, "M50")
    accept(C, "Z10")
    v = ustoj.versions()
    assert set(v) == {"REC", "M50", "Z10"} and v["REC"][0] == S.BASE_CFG and v["Z10"][0].seeds == S.SEEDS10 and v["M50"][1] == "KL0"


def test_params_sha_covers_set_of_versions_and_shift(C, monkeypatch):
    k0 = ustoj.params_sha()
    accept(C, "M50")
    k1 = ustoj.params_sha()
    monkeypatch.setattr(ustoj, "SHIFT", 2)
    assert len({k0, k1, ustoj.params_sha()}) == 3


def test_compute_refuses_without_registration_and_writes_once(tmpreg, C, monkeypatch):
    stub(monkeypatch)
    monkeypatch.setattr(calc, "make_ctx", lambda h: None)
    with pytest.raises(SystemExit):
        ustoj.compute()
    assert not ustoj.PATH.exists()
    assert ustoj.register() == 1 and ustoj.register() == 0
    assert ustoj.check() == 1  # таблицы ещё нет
    ustoj.compute()
    t = ustoj.table()
    assert list(t.index) == ["REC"] and set(ustoj.COLS) - {"id"} <= set(t.columns) and ustoj.check() == 0
    with pytest.raises(SystemExit):
        ustoj.compute()  # повторная запись запрещена
    assert ustoj.main(["--check"]) == 0 and ustoj.main(["--help"]) == 2 and ustoj.main([]) == 2


def test_check_catches_changed_set_of_versions_after_registration(tmpreg, C, monkeypatch):
    stub(monkeypatch)
    monkeypatch.setattr(calc, "make_ctx", lambda h: None)
    ustoj.register()
    ustoj.compute()
    accept(C, "M50")  # принята после записи таблицы: версий стало больше
    assert ustoj.check() == 1


def test_code_sha_covers_ustoj_and_engine_files(monkeypatch):
    seen = []
    real = reg.sha_files
    monkeypatch.setattr(reg, "sha_files", lambda fs: seen.append(sorted(p.name for p in fs)) or real(fs))
    k0 = ustoj.code_sha()
    assert seen == [["cal.py", "calc.py", "mem.py", "ustoj.py"]]
    monkeypatch.setattr(S, "C", replace(S.C, engine_sha=lambda: "other"))
    assert ustoj.code_sha() != k0  # ядро XGBoost — в замыкании
