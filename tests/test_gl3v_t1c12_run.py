"""T1 цикл 12: правило ступени (б), коэффициент возврата (известный ответ), правило принятия A1/A2 с контролями, регистрация до счёта и изоляция боевого реестра. Синтетика."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c12 import crit12 as R, eng as E, ret0, run, spec as S, tables as TB
from tests.gl3v_t1c10_helpers import mutant


@pytest.fixture(autouse=True)
def battle_registry_untouched(monkeypatch, tmp_path):
    """№ 222 (г): тесты пишут только во временный реестр; любая запись в боевой — отказ теста."""
    real_append = reestr._append

    def guarded(row, path):
        assert path != reestr.REESTR, "запись в боевой реестр из теста"
        return real_append(row, path)

    monkeypatch.setattr(reestr, "_append", guarded)
    monkeypatch.setattr(run, "REG_PATH", tmp_path / "reg.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    yield


def _d0(j1b: float, fact: float = 0.478657) -> pd.DataFrame:
    return pd.DataFrame({"series": ["факт ln y22", "HAR-J J1b КЛ0"], "return_coef": [fact, j1b]})


def test_step_b_rule_threshold_and_direction():
    assert TB.step_b_runs(_d0(0.5105))[0] is False  # быстрее факта нет: J1b возвращается медленнее
    assert TB.step_b_runs(_d0(0.40))[0] is True
    assert TB.step_b_runs(_d0(0.43))[0] is False  # разрыв 0,049 < 0,05
    bad = mutant(TB.step_b_runs, "fact - c > S.FACT_COEF_GAP", "c - fact > S.FACT_COEF_GAP")
    assert bad(_d0(0.60))[0] is True and bad(_d0(0.40))[0] is False and TB.step_b_runs(_d0(0.60))[0] is False  # знак перевёрнут — пойман расхождением с известным ответом


def test_return_coef_known_answer_and_within_ticker():
    rng = np.random.default_rng(3)
    n = 400
    tk = np.repeat(np.array(["A", "B"]), n // 2)
    lf = pd.DataFrame({"lrvy": np.where(tk == "A", -5.0, -6.0) + 0.0 * rng.normal(size=n), "lrvm": rng.normal(size=n) - 5.5})
    lnf = lf["lrvy"].to_numpy() + 0.37 * (lf["lrvm"].to_numpy() - lf["lrvy"].to_numpy()) + np.where(tk == "A", 0.2, -0.3)
    assert ret0.return_coef(lnf, lf, tk) == pytest.approx(0.37, abs=1e-9)


def test_rows_for_refuses_frame_with_target_after_dev():
    key = pd.DataFrame({"date": pd.to_datetime(["2021-12-30"]), "ticker": ["A"], "rv": [1e-3], "tp": pd.to_datetime(["2022-01-31"])})
    with pytest.raises(ValueError):
        ret0.rows_for({"x": np.array([0.0])}, key)


def test_assert_dev_and_select22_calls_it():
    ok = pd.DataFrame({"tp": pd.to_datetime(["2021-12-30"])})
    E.assert_dev(ok)
    with pytest.raises(ValueError):
        E.assert_dev(pd.DataFrame({"tp": pd.to_datetime(["2021-12-30", "2022-01-03"])}))
    assert "E.assert_dev(s)" in inspect.getsource(TB.select22)  # мутант «КЛ по full»: вызов проверки удалён


def _rows(m17_a2, m17_a1, cl=0.53, cm=0.53, rel=0.8, yrs=4, p=0.05):
    mk = lambda v, m, **kw: {"variant": v, "M17": m, "rel_pct": rel, "years_better": yrs, "dm_p1": p} | kw  # noqa: E731
    return [mk("A2", m17_a2), mk("A1", m17_a1), mk("CL", cl), mk("CM-A2", cm), mk("CM-A1", cm)]


def _dr(vals):
    return pd.DataFrame([{"variant": v, "draw": i, "lag": i, "M17": x} for v, xs in vals.items() for i, x in enumerate(xs)])


def test_decide_rows_known_answer_and_simplest_pick():
    rows = R.decide_rows(_rows(0.520, 0.519), _dr({"A2": [0.54] * 20, "A1": [0.54] * 20}))
    by = {r["variant"]: r for r in rows}
    assert by["A2"]["accepted"] and by["A1"]["accepted"] and by["A2"]["selected"] and not by["A1"]["selected"]  # A1 лучше на 0,2 %, в пределах TIE: берётся простейший A2
    assert by["A2"]["p_perm"] == pytest.approx(1 / 21)


@pytest.mark.parametrize("kw,flag", [({"cl": 0.50}, "beats_CL"), ({"cm": 0.50}, "beats_CM"), ({"rel": 0.3}, "ok24"), ({"yrs": 2}, "ok24"), ({"p": 0.2}, "ok24")])
def test_each_condition_blocks_acceptance(kw, flag):
    rows = R.decide_rows(_rows(0.52, 0.52, **kw), _dr({"A2": [0.54] * 20, "A1": [0.54] * 20}))
    r = {x["variant"]: x for x in rows}["A2"]
    assert not r[flag] and not r["accepted"]


def test_permutation_control_blocks_when_shifted_input_is_as_good():
    rows = R.decide_rows(_rows(0.52, 0.52), _dr({"A2": [0.51] * 20, "A1": [0.51] * 20}))
    r = {x["variant"]: x for x in rows}["A2"]
    assert not r["perm_ok"] and not r["accepted"] and r["p_perm"] == 1.0
    bad = mutant(R.decide_rows, 'r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["beats_CM"] and r["perm_ok"])', 'r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["beats_CM"])')
    assert {x["variant"]: x for x in bad(_rows(0.52, 0.52), _dr({"A2": [0.51] * 20, "A1": [0.51] * 20}))}["A2"]["accepted"]  # мутант принял — известный ответ его выдаёт


def _tmp(monkeypatch, tmp_path):
    card, d0 = tmp_path / "CARD.md", tmp_path / "D0.csv"
    card.write_text("карточка")
    d0.write_text("x")
    monkeypatch.setattr(S, "CARD", card)
    monkeypatch.setattr(S, "D0", d0)
    return card


def test_registration_before_calculation_and_idempotent(monkeypatch, tmp_path):
    _tmp(monkeypatch, tmp_path)
    n = run.register_dev()
    assert n == len(S.dev_items()) == 2 * (1 + len(S.KLS)) + len(S.CTRL) and run.register_dev() == 0
    run.need_registered([i for i, _ in S.dev_items()], "dev")
    monkeypatch.setattr(S, "code_sha", lambda: "changed")
    with pytest.raises(SystemExit):
        run.need_registered([S.dev_items()[0][0]], "dev")  # код изменён после регистрации — расчёт не начат


def test_registration_refused_without_card_or_d0(monkeypatch, tmp_path):
    _tmp(monkeypatch, tmp_path)
    S.D0.unlink()
    with pytest.raises(SystemExit):
        run.register_dev()


def test_checks_do_not_write(monkeypatch, tmp_path, capsys):
    _tmp(monkeypatch, tmp_path)
    run.register_dev()
    snap = sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir())
    assert run.check_card() == 0 and run.check_order() == 0
    assert sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir()) == snap
    S.CARD.write_text("карточка изменена")
    assert run.check_card() == 1  # sha карточки не совпал


def test_unknown_flag_refuses_without_write(tmp_path):
    assert run.main(["--help"]) == 2 and run.main([]) == 2 and run.main(["dev", "x"]) == 2
