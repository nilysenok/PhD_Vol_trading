"""T3C10: регистрация до расчёта, ключи (Д5), отказы, порядок ступеней (50), решение один раз. Боевой реестр и боевые решения тест не пишет (№ 222 (г))."""
from __future__ import annotations

import functools

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c10 import chain, fit, run, spec as S
from tests.gl3v_t3c10_helpers import caught, mutant


@pytest.fixture(autouse=True)
def tmp_reg(tmp_path, monkeypatch):
    p = tmp_path / "REESTR.csv"
    orig_read, orig_reg, orig_rec = reestr.read, reestr.register, reestr.record
    monkeypatch.setattr(reestr, "read", lambda *a, **k: orig_read(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: orig_reg(*a, path=p, **k))
    monkeypatch.setattr(reestr, "record", lambda *a, **k: orig_rec(*a, path=p, **k))
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "C10_DECISIONS.json")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(chain.S, "DECISIONS", tmp_path / "C10_DECISIONS.json")
    return p


def rows(p):
    return [r for r in reestr.read(p) if r["kind"] == "reg"]


def test_register_tr_writes_card_series_and_seven_calibrations_once(tmp_reg):
    cfg = S.cfg_of("TR")
    assert S.register("TR", cfg) == 9 and S.register("TR", cfg) == 0
    got = sorted(r["id"] for r in rows(tmp_reg))
    assert got == sorted(["T3c10.CARD", "T3c10.TR"] + [f"T3c10.TR.{v}" for v in S.CALS])
    assert all(r["h"] == "1" and r["scope"] == "dev" for r in rows(tmp_reg))
    assert len({r["params_sha"] for r in rows(tmp_reg)}) == 9
    assert [r for r in rows(tmp_reg) if r["id"] == "T3c10.CARD"][0]["params_sha"] == reg.sha_files([S.CARD])
    assert S.register_full("TR", cfg) == 1 and [r for r in rows(tmp_reg) if r["id"] == "T3c10.TR.full"][0]["scope"] == "full"


def test_key_covers_cfg_scope_and_card_and_data(monkeypatch):
    base = S.params_sha("TR", S.cfg_of("TR"))
    assert len({base, S.params_sha("S1", S.cfg_of("S1", {"TR"})), S.params_sha("S2", S.cfg_of("S2", {"TR", "S1"})), S.params_sha("S3", S.cfg_of("S3", {"TR", "S1", "S2"})),
                S.params_sha("TR", S.cfg_of("TR"), "full")}) == 5
    monkeypatch.setattr(keys, "data_sha", lambda: "другие данные")
    assert S.params_sha("TR", S.cfg_of("TR")) != base


def test_mutation_key_without_cfg_caught():
    m = mutant("spec", ('"cfg": asdict(cfg), ', ""), tag="key")

    def check(mod):
        assert mod.params_sha("S1", mod.cfg_of("S1")) != mod.params_sha("S1", mod.cfg_of("S3"))

    assert not caught(check, S) and caught(check, m)


def test_registered_refuses_missing_wrong_key_and_wrong_code():
    cfg = S.cfg_of("TR")
    with pytest.raises(SystemExit):
        S.registered("TR", cfg)
    S.register("TR", cfg)
    S.registered("TR", cfg)
    with pytest.raises(SystemExit):
        S.registered("TR", S.cfg_of("S1"))
    with pytest.raises(SystemExit):
        S.registered("TR", cfg, "full")


def test_run_series_refuses_without_registration_and_writes_nothing(tmp_path):
    with pytest.raises(SystemExit):
        fit.run_series("TR", S.cfg_of("TR"), 42, "dev")
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_run_series_refuses_overwrite(tmp_path):
    (tmp_path / "out").mkdir()
    p = S.files("TR", "dev", (42,))[0]
    p.write_bytes(b"x")
    S.register("TR", S.cfg_of("TR"))
    with pytest.raises(FileExistsError):
        fit.run_series("TR", S.cfg_of("TR"), 42, "dev")
    assert p.read_bytes() == b"x"


def test_unknown_command_refuses_before_any_write(tmp_reg, tmp_path):
    assert run.main(["bogus"]) == 2 and run.main(["--help"]) == 2 and run.main(["register", "XX"]) == 2 and run.main([]) == 2
    assert not tmp_reg.exists()


def dec(k, ok):
    return {"id": k, "accepted": ok, "dev": {"M17": 0.28}, "pick": "K1p"}


def test_ladder_stops_at_first_failed_step_50():
    st = lambda: {r["id"]: r["status"] for r in chain.status()}
    assert st() == {"TR": "к счёту", "S1": "ждёт решения предыдущего", "S2": "ждёт решения предыдущего", "S3": "ждёт решения предыдущего"}
    reg.save_decision(S.DECISIONS, dec("TR", False))
    assert st()["S1"] == "к счёту" and chain.next_ids() == ["S1"] and not chain.cfg_of("S1").refit
    reg.save_decision(S.DECISIONS, dec("S1", True))
    assert st()["S2"] == "к счёту" and chain.cfg_of("S2").hp == "const" and chain.cfg_of("S2").feats == 23
    reg.save_decision(S.DECISIONS, dec("S2", False))
    assert st()["S3"] == "после остановки (50)" and chain.next_ids() == []


def test_vertex_after_tr_accepted_and_s3_single_seed():
    reg.save_decision(S.DECISIONS, dec("TR", True))
    assert chain.cfg_of("S1").refit and chain.cfg_of("S1").hp == "const"
    reg.save_decision(S.DECISIONS, dec("S1", True))
    reg.save_decision(S.DECISIONS, dec("S2", True))
    c = chain.cfg_of("S3")
    assert c.seeds == (42,) and c.feats == 23 and c.hp == "const" and c.refit


def test_decision_written_once_and_decide_refuses_out_of_order():
    reg.save_decision(S.DECISIONS, dec("TR", True))
    with pytest.raises(SystemExit):
        reg.save_decision(S.DECISIONS, dec("TR", False))
    with pytest.raises(SystemExit):
        chain.decide("S2")  # S1 не решена
    with pytest.raises(SystemExit):
        chain.decide("S1")  # нет регистрации и ряда


def test_check_card_states(tmp_reg, capsys):
    assert run.check_card() == 0
    S.register("TR", S.cfg_of("TR"))
    assert run.check_card() == 0
    reestr.register("T3c10.X", "T3", "C10", "dev", "c", "p", "n", h=1)
    assert run.check_card() == 0


def test_order_violation_detected_when_series_older_than_registration(tmp_reg):
    S.register("TR", S.cfg_of("TR"))
    assert reg.order_violations(S.PREFIX, S.H, {"T3c10.TR": 1.0}, reg.sha_files([S.CARD]))
    assert not reg.order_violations(S.PREFIX, S.H, {"T3c10.TR": 4e9}, reg.sha_files([S.CARD]))
    assert reg.order_violations(S.PREFIX, S.H, {}, "другой sha")
