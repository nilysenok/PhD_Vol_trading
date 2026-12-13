"""T3C10H22: регистрация до расчёта, ключи (Д5), отказы, решение один раз. Боевой реестр и боевые решения тест не пишет (№ 222 (г))."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3c10h22 import chain, fit, run, spec as S
from tests.gl3v_t3c10h22_helpers import caught, mutant


@pytest.fixture(autouse=True)
def tmp_reg(tmp_path, monkeypatch):
    p = tmp_path / "REESTR.csv"
    orig_read, orig_reg, orig_rec = reestr.read, reestr.register, reestr.record
    monkeypatch.setattr(reestr, "read", lambda *a, **k: orig_read(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: orig_reg(*a, path=p, **k))
    monkeypatch.setattr(reestr, "record", lambda *a, **k: orig_rec(*a, path=p, **k))
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "C10H22_DECISIONS.json")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    return p


def rows(p):
    return [r for r in reestr.read(p) if r["kind"] == "reg"]


def test_register_writes_card_series_and_six_calibrations_once(tmp_reg):
    cfg = S.cfg_y1()
    assert S.register(cfg) == 8 and S.register(cfg) == 0
    got = sorted(r["id"] for r in rows(tmp_reg))
    assert got == sorted(["T3c10H22.CARD", "T3c10H22.Y1"] + [f"T3c10H22.Y1.{v}" for v in S.CALS])
    assert all(r["h"] == "22" and r["scope"] == "dev" for r in rows(tmp_reg))
    assert len({r["params_sha"] for r in rows(tmp_reg)}) == 8
    assert [r for r in rows(tmp_reg) if r["id"] == "T3c10H22.CARD"][0]["params_sha"] == reg.sha_files([S.CARD])
    assert S.register_full(cfg) == 1 and [r for r in rows(tmp_reg) if r["id"] == "T3c10H22.Y1.full"][0]["scope"] == "full"


def test_key_covers_cfg_scope_card_and_data(monkeypatch):
    base = S.params_sha(S.cfg_y1())
    assert len({base, S.params_sha(S.cfg_nest()), S.params_sha(S.cfg_y1(), "full")}) == 3
    monkeypatch.setattr(keys, "data_sha", lambda: "другие данные")
    assert S.params_sha(S.cfg_y1()) != base


def test_mutation_key_without_cfg_caught():
    m = mutant("spec", ('"cfg": asdict(cfg), ', ""), tag="key")

    def check(mod):
        assert mod.params_sha(mod.cfg_y1()) != mod.params_sha(mod.cfg_nest())

    assert not caught(check, S) and caught(check, m)


def test_registered_refuses_missing_wrong_key_and_wrong_code():
    cfg = S.cfg_y1()
    with pytest.raises(SystemExit):
        S.registered(cfg)
    S.register(cfg)
    S.registered(cfg)
    with pytest.raises(SystemExit):
        S.registered(S.cfg_nest())
    with pytest.raises(SystemExit):
        S.registered(cfg, "full")


def test_run_series_refuses_without_registration_and_writes_nothing(tmp_path):
    with pytest.raises(SystemExit):
        fit.run_series(S.cfg_y1(), 42, "dev")
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_run_series_refuses_overwrite(tmp_path):
    (tmp_path / "out").mkdir()
    p = S.files("dev", (42,))[0]
    p.write_bytes(b"x")
    S.register(S.cfg_y1())
    with pytest.raises(FileExistsError):
        fit.run_series(S.cfg_y1(), 42, "dev")
    assert p.read_bytes() == b"x"


def test_unknown_command_refuses_before_any_write(tmp_reg, tmp_path):
    assert run.main(["bogus"]) == 2 and run.main(["--help"]) == 2 and run.main(["register", "XX"]) == 2 and run.main([]) == 2 and run.main(["compute", "dev"]) == 2
    assert not tmp_reg.exists()


def dec(ok):
    return {"id": S.ID, "accepted": ok, "dev": {"M17": 0.5}, "pick": "KL0"}


def test_status_and_decision_written_once_and_decide_refuses():
    assert chain.status() == "к счёту" and not chain.accepted()
    with pytest.raises(SystemExit):
        chain.decide()  # нет регистрации и ряда
    reg.save_decision(S.DECISIONS, dec(False))
    assert chain.status() == "не принята" and not chain.accepted()
    with pytest.raises(SystemExit):
        reg.save_decision(S.DECISIONS, dec(True))
    with pytest.raises(SystemExit):
        chain.decide()  # решение уже записано


def test_full_refused_without_acceptance_and_writes_nothing(tmp_reg):
    S.register(S.cfg_y1())
    n = len(rows(tmp_reg))
    with pytest.raises(SystemExit):
        run.full(False)
    with pytest.raises(SystemExit):
        run.full(True)
    reg.save_decision(S.DECISIONS, dec(False))
    with pytest.raises(SystemExit):
        run.full(False)
    assert len(rows(tmp_reg)) == n
    assert run.check_order() == 0


def test_full_registration_allowed_after_acceptance(tmp_reg):
    S.register(S.cfg_y1())
    reg.save_decision(S.DECISIONS, dec(True))
    run.full(False)
    assert [r["id"] for r in rows(tmp_reg)].count("T3c10H22.Y1.full") == 1


def test_check_full_without_acceptance_is_reported(tmp_reg):
    """Строка `.full` в реестре без принятия — нарушение (--check-order: rc 1)."""
    S.register(S.cfg_y1())
    S.register_full(S.cfg_y1())
    reg.save_decision(S.DECISIONS, dec(False))
    assert run.check_order() == 1


def test_check_card_states(tmp_reg, capsys):
    assert run.check_card() == 0
    S.register(S.cfg_y1())
    assert run.check_card() == 0
    reestr.register("T3c10H22.X", "T3", "C10", "dev", "c", "p", "n", h=22)
    assert run.check_card() == 0


def test_order_violation_detected_when_series_older_than_registration(tmp_reg):
    S.register(S.cfg_y1())
    assert reg.order_violations(S.PREFIX, S.H, {"T3c10H22.Y1": 1.0}, reg.sha_files([S.CARD]))
    assert not reg.order_violations(S.PREFIX, S.H, {"T3c10H22.Y1": 4e9}, reg.sha_files([S.CARD]))
    assert reg.order_violations(S.PREFIX, S.H, {}, "другой sha")
