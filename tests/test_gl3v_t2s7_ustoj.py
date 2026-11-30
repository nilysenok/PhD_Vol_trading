"""T2S7: показатели устойчивости — справка, не критерий: состав версий (рекомендованная, база, решённые кандидаты), бутстрап только для базы и принятых, запись один раз, регистрация после решений, ключ реестра."""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s6 import calc, dx
from models_v2.gl3v.t2s7 import dec, spec as S, ustoj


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
    monkeypatch.setattr(ustoj, "BOOT", tmp_path / "BOOT.csv")
    return c


def put(C, k, accepted):
    reg.save_decision(C.decisions, {"id": k, "accepted": accepted, "pick": "KL0", "cfg": asdict(C.cfg_of(k))})


def stub(monkeypatch):
    monkeypatch.setattr(calc, "make_ctx", lambda h: None)
    monkeypatch.setattr(ustoj.u6, "indicators", lambda cx, cfg, kl: {"n_seeds": len(cfg.seeds), "kl": kl, "m17_dev": 0.5, "u1": 0.1 * len(cfg.seeds), "u2": 0.9, "u2_year": 2020, "u3": 2.0, "u4": 0.2})
    monkeypatch.setattr(ustoj, "boot_row", lambda k: {"id": k, "m17_full": 1.05, "p_ge_goal": 0.38, "p5": 0.5, "p50": 1.0, "p95": 1.8})


def test_versions_before_decisions_are_recommended_and_base_and_grow_with_decisions(C):
    assert set(ustoj.versions()) == {"Kc1", "Kc3"} and ustoj.versions()["Kc1"][0].seeds == (42,) and ustoj.versions()["Kc3"][0].seeds == S.SEEDS
    put(C, "E80", False)
    put(C, "E120", True)
    v = ustoj.versions()
    assert set(v) == {"Kc1", "Kc3", "E80", "E120"} and v["E80"][0].cap == 80 and v["E120"][1] == "KL0"


def test_bootstrap_only_for_base_and_accepted_candidates_full_only_for_accepted(C):
    assert ustoj.boot_ids() == ["Kc3"]
    put(C, "E80", False)
    put(C, "E120", True)
    assert ustoj.boot_ids() == ["Kc3", "E120"]


def test_params_sha_covers_decisions_boot_set_goal_and_shift(C, monkeypatch):
    put(C, "E80", False)
    put(C, "E120", False)
    k0 = ustoj.params_sha()
    C2 = replace(C, decisions=C.decisions.with_name("d2.json"))
    monkeypatch.setattr(S, "C", C2)
    put(C2, "E80", True)
    put(C2, "E120", False)
    k1 = ustoj.params_sha()
    monkeypatch.setattr(ustoj.u6, "SHIFT", 2)
    k2 = ustoj.params_sha()
    monkeypatch.setattr(S, "GOAL", 1.2)
    assert len({k0, k1, k2, ustoj.params_sha()}) == 4


def test_register_refused_before_all_candidates_decided_then_once(tmpreg, C):
    with pytest.raises(SystemExit):
        ustoj.register()
    put(C, "E80", False)
    with pytest.raises(SystemExit):
        ustoj.register()
    put(C, "E120", False)
    assert ustoj.register() == 1 and ustoj.register() == 0
    r = [x for x in reestr.read() if x["id"] == "T2S7.U"][0]
    assert r["scope"] == "full" and r["h"] == "22" and r["cycle"] == "S7"


def test_compute_refuses_without_registration_and_writes_once(tmpreg, C, monkeypatch):
    stub(monkeypatch)
    put(C, "E80", False)
    put(C, "E120", True)
    with pytest.raises(SystemExit):
        ustoj.compute()
    assert not ustoj.PATH.exists() and not ustoj.BOOT.exists()
    assert ustoj.register() == 1 and ustoj.check() == 1  # таблиц ещё нет
    ustoj.compute()
    t, b = ustoj.table(), ustoj.boot_table()
    assert list(t.index) == ["Kc1", "Kc3", "E80", "E120"] and set(ustoj.COLS) - {"id"} <= set(t.columns) and list(b.index) == ["Kc3", "E120"] and ustoj.check() == 0
    with pytest.raises(SystemExit):
        ustoj.compute()  # повторная запись запрещена
    assert ustoj.main(["--check"]) == 0 and ustoj.main(["--help"]) == 2 and ustoj.main([]) == 2


def test_check_catches_changed_decision_after_registration(tmpreg, C, monkeypatch):
    stub(monkeypatch)
    put(C, "E80", False)
    put(C, "E120", False)
    ustoj.register()
    ustoj.compute()
    C2 = replace(C, decisions=C.decisions.with_name("other.json"))
    monkeypatch.setattr(S, "C", C2)
    put(C2, "E80", True)  # другое решение: другой состав бутстрапа и ключ
    put(C2, "E120", False)
    assert ustoj.check() == 1


def test_boot_row_known_answer_and_goal_from_spec(monkeypatch):
    """Доля выборок с М17 full ≥ цели и процентили — из массива бутстрапа; цель — из спецификации."""
    L = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "ticker": ["A"], "rv": [1.0], "year": [2020], "a": [0.5], "b": [0.5]})
    monkeypatch.setattr(ustoj.lad, "base_raw", lambda C, w="dev": [None])
    monkeypatch.setattr(ustoj.lad, "base_fin", lambda C, w="dev": [None])
    monkeypatch.setattr(ustoj.evalu, "pair_L", lambda raw, fin: L)
    monkeypatch.setattr(ustoj.mem, "m17_of", lambda L, w: 1.0)
    monkeypatch.setattr(dx, "boot_m17", lambda L: np.array([0.9, 1.0, 1.2, 1.3]))
    r = ustoj.boot_row("Kc3")
    assert r["p_ge_goal"] == 0.5 and r["p50"] == pytest.approx(1.1) and r["m17_full"] == 1.0
    monkeypatch.setattr(S, "GOAL", 1.25)
    assert ustoj.boot_row("Kc3")["p_ge_goal"] == 0.25


def test_code_sha_covers_ustoj_and_engine_files(monkeypatch):
    seen = []
    real = reg.sha_files
    monkeypatch.setattr(reg, "sha_files", lambda fs: seen.append(sorted(p.name for p in fs)) or real(fs))
    k0 = ustoj.code_sha()
    assert seen == [["cal.py", "calc.py", "dx.py", "mem.py", "ustoj.py", "ustoj.py"]]
    monkeypatch.setattr(S, "C", replace(S.C, engine_sha=lambda: "other"))
    assert ustoj.code_sha() != k0


def test_ustoj_is_a_reference_decision_does_not_import_it():
    """Справка не критерий: модуль решения не импортирует показатели устойчивости."""
    import inspect
    assert "ustoj" not in inspect.getsource(dec)
