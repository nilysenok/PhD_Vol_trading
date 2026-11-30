"""T3C14: регистрация до счёта, ключи (Д5), отказы, правило состава ступеней (G522, единственный родитель TR), решение один раз, КЛ только по dev, проверки не пишут.
Боевой реестр и боевые решения не пишутся (№ 222 (г)): реестр подменён записью в памяти, решения — во временный файл."""
from __future__ import annotations

import inspect
from dataclasses import replace

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3c14 import cal, chain, fit, run, spec as S
from tests.gl3v_t3c14_helpers import caught, mutant


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    rows: list = []

    def register(i, team, cycle, scope, code, params, note, h=None, **kw):
        assert "path" not in kw and h == S.H
        rows.append({"id": i, "kind": "reg", "scope": scope, "code_sha": code, "params_sha": params, "h": str(h), "time": "2026-11-30T18:00:00"})

    card = tmp_path / "CARD.md"
    card.write_text("карточка")
    monkeypatch.setattr(S, "CARD", card)
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "DEC.json")
    monkeypatch.setattr(S, "DOC", tmp_path)
    monkeypatch.setattr(reestr, "register", register)
    monkeypatch.setattr(reestr, "read", lambda *a, **k: list(rows))
    monkeypatch.setattr(reestr, "record", lambda *a, **k: (_ for _ in ()).throw(AssertionError("запись результата в реестр из теста")))
    return rows


def dec(k, gain, accepted=False):
    return {"id": k, "h": 1, "r2": {"gain_pct": gain}, "accepted": accepted}


def save(*ds):
    for d in ds:
        reg.save_decision(S.DECISIONS, d)


def test_registration_before_calculation_idempotent_and_ids(isolated):
    assert S.register("G5", S.cfg_of("G5")) == 1 + 1 + len(S.CALS) and S.register("G5", S.cfg_of("G5")) == 0
    assert S.register("F23", S.cfg_of("F23")) == 1 + len(S.CALS), "карточка регистрируется один раз"
    ids = {r["id"] for r in isolated}
    assert ids == {"T3c14.CARD", "T3c14.G5", "T3c14.F23"} | {f"T3c14.{k}.{v}" for k in ("G5", "F23") for v in S.CALS}
    assert all(r["h"] == "1" and r["scope"] == "dev" for r in isolated)
    assert S.register_full("G5", S.cfg_of("G5")) == 1 and [r for r in isolated if r["id"] == "T3c14.G5.full"][0]["scope"] == "full"
    assert S.register_control("G5", S.cfg_of("G5")) == 1
    S.registered("G5", S.cfg_of("G5"))
    S.registered("G5", S.cfg_of("G5"), "full")
    S.registered("G5", S.cfg_of("G5"), "dev", ".perm")


def test_calculation_refused_without_registration_or_after_code_or_card_change(isolated, monkeypatch):
    with pytest.raises(SystemExit):
        S.registered("G5", S.cfg_of("G5"))
    S.register("G5", S.cfg_of("G5"))
    with pytest.raises(SystemExit):
        S.registered("G5", S.cfg_of("F23"))
    with pytest.raises(SystemExit):
        S.registered("G5", S.cfg_of("G5"), "full")
    monkeypatch.setattr(S, "code_sha", lambda: "изменён")
    with pytest.raises(SystemExit):
        S.registered("G5", S.cfg_of("G5"))


def test_run_series_refuses_unregistered_and_broken_pit_before_any_write(isolated, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit):
        fit.run_series("G5", S.cfg_of("G5"), 42, "dev")
    S.register("G5", S.cfg_of("G5"))
    monkeypatch.setattr(fit, "check_pit", lambda scope, extra=(): ["h5: шаг 2019: n_fit больше закрытых"])
    with pytest.raises(SystemExit, match="PIT"):
        fit.run_series("G5", S.cfg_of("G5"), 42, "dev")
    assert not (tmp_path / "out").exists()


def test_params_key_tracks_every_stage_card_and_g_series(isolated, monkeypatch):
    keys_ = {S.params_sha(k, S.cfg_of(k)) for k in S.ORDER}
    assert len(keys_) == len(S.ORDER)
    a = S.params_sha("G5", S.cfg_of("G5"))
    assert a != S.params_sha("G5", S.cfg_of("G5"), "full")
    with monkeypatch.context() as mc:
        mc.setattr(S, "g_sha", lambda extra, scope: {"h5": "другой ряд"})
        assert S.params_sha("G5", S.cfg_of("G5")) != a, "подмена ряда g при том же id меняет ключ (Д5)"
    assert S.CARD.parent != S.ROOT / "docs/otchety/gl3v/T3/C14", "тест пишет только во временную карточку (№ 222 (г))"
    S.CARD.write_text("карточка изменена")
    assert S.params_sha("G5", S.cfg_of("G5")) != a


def test_mutations_key_without_cfg_or_without_g_series_caught(isolated):
    cfg, other = S.cfg_of("G5"), replace(S.cfg_of("G5"), seeds=(42,))  # отличие только в конфигурации: id, ряды g и родитель те же

    def key_cfg(mod):
        assert mod.params_sha("G5", cfg) != mod.params_sha("G5", other)

    def key_g(mod):
        orig = mod.g_sha
        try:
            a = mod.params_sha("G5", cfg)
            mod.g_sha = lambda extra, scope: {"x": "подмена"}
            assert mod.params_sha("G5", cfg) != a
        finally:
            mod.g_sha = orig

    m1 = mutant("spec", ('"cfg": asdict(cfg), ', ""), tag="key_cfg")
    m2 = mutant("spec", ('"g": g_sha(cfg.extra, scope), ', ""), tag="key_g")
    assert not caught(key_cfg, S) and caught(key_cfg, m1) and not caught(key_g, S) and caught(key_g, m2)


def test_status_initial_first_four_to_count_rest_wait(isolated):
    assert [chain.status(k) for k in S.FIRST] == ["к счёту"] * 4
    assert chain.status("G522") == "ждёт решения G5, G22" and all(chain.status(k).startswith("ждёт решения") for k in S.ORDER[5:])


def test_g522_runs_only_if_both_effects_positive_regardless_of_acceptance(isolated):
    save(dec("G5", 0.5, True), dec("G22", 0.2))
    assert chain.status("G522") == "к счёту"
    S.DECISIONS.unlink()
    save(dec("G5", 0.5), dec("G22", 0.0))
    assert chain.status("G522") == chain.NOT_RUN, "эффект ровно 0 — не положительный"


def test_mutation_g522_by_either_effect_caught(isolated):
    m = mutant("chain", ("(a > 0 and b > 0)", "(a > 0 or b > 0)"), tag="g522_or")

    def chk(mod):
        save(dec("G5", 0.5), dec("G22", -0.1))
        assert mod.g522_runs() is False

    assert caught(chk, m)


def _all(g: dict, g522=None):
    save(*[dec(k, v) for k, v in g.items()])
    if g522 is not None:
        save(dec("G522", g522))


def test_single_parent_of_tr_is_best_positive_source_and_others_not_run(isolated):
    _all({"F23": -1.0, "F15": 0.3, "G5": 0.8, "G22": 0.1})
    assert chain.status("G522") == "к счёту" and chain.status("TRG5").startswith("ждёт"), "TR ждёт решения G522"
    save(dec("G522", 0.4))
    assert chain.parent() == "G5"
    assert [chain.status(k) for k in S.ORDER[5:]] == [chain.NOT_RUN, chain.NOT_RUN, "к счёту", chain.NOT_RUN, chain.NOT_RUN]


def test_tr_not_run_when_no_positive_effect_and_tie_goes_to_first_in_order(isolated):
    _all({"F23": -1.0, "F15": 0.0, "G5": -0.1, "G22": 0.0})
    assert chain.g522_runs() is False and chain.parent() is None and all(chain.status(k) == chain.NOT_RUN for k in S.ORDER[4:])
    S.DECISIONS.unlink()
    _all({"F23": 0.5, "F15": 0.5, "G5": -0.1, "G22": 0.2})
    assert chain.parent() == "F23" and chain.status("TRF23") == "к счёту" and chain.status("TRF15") == chain.NOT_RUN


def test_mutation_parent_without_positive_gain_caught(isolated):
    m = mutant("chain", ("return best if g[best] > 0 else None", "return best"), tag="parent_any")

    def chk(mod):
        _all({"F23": -1.0, "F15": -0.5, "G5": -0.1, "G22": -0.2})
        assert mod.parent() is None

    assert caught(chk, m)


def test_decision_written_once_and_unregistered_stage_refused(isolated):
    with pytest.raises(SystemExit):
        chain.decide("G5")
    assert not S.DECISIONS.exists()
    save(dec("F23", 0.2))
    with pytest.raises(SystemExit):
        reg.save_decision(S.DECISIONS, dec("F23", 0.3))
    with pytest.raises(SystemExit):
        chain.decide("F23")
    with pytest.raises(SystemExit):
        chain.decide("TRG5")


def test_choice_of_calibration_refuses_frames_after_dev():
    late = [pd.DataFrame({"tp": pd.to_datetime(["2021-12-30", "2022-01-03"])})]
    with pytest.raises(AssertionError):
        cal.rows_dev(late, [None], "T3c14.G5")
    assert "assert_dev(raw)" in inspect.getsource(cal.rows_dev)  # мутант «КЛ по full»: вызов проверки удалён


def test_full_only_for_accepted_and_order_check_flags_full_without_acceptance(isolated, capsys):
    for k in ("full", "fullcalc", "recordfull"):
        with pytest.raises(SystemExit):
            run.main([k, "G5"])
    assert not [r for r in isolated if r["id"].endswith(".full")]
    S.register("G5", S.cfg_of("G5"))
    S.register_full("G5", S.cfg_of("G5"))
    assert run.check_order() == 1 and "full без принятия: ['T3c14.G5.full']" in capsys.readouterr().out


def test_checks_write_nothing_and_unknown_flags_refused(isolated, tmp_path, capsys):
    S.register("G5", S.cfg_of("G5"))
    snap = sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir())
    assert run.check_card() == 0 and run.check_order() == 0
    assert sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir()) == snap
    S.CARD.write_text("карточка изменена")
    assert run.check_card() == 1
    for bad in (["--help"], [], ["compute"], ["compute", "G3"], ["decide", "G5", "x"], ["control", "x"], ["full", "G5", "7"]):
        assert run.main(bad) == 2
    assert not S.DECISIONS.exists()
