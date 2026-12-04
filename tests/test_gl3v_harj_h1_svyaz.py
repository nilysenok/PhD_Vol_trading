"""HARJ H1, связь «карточка → расчёт» (независимый тестировщик). Для КАЖДОЙ ступени h = 1 (1а, 1б, 1в, 2, 3, 4, 5; ступень 6 — готовый ряд): (1) поля ступеней кода = приложение карточки
`LESTNICA_SNIZU.md` (разбор своим кодом), таблица раздела 2.1 = приложение; (2) то, что `calc.series_of` реально подал в МНК (столбцы, цель, число параметров и якорей), = строка карточки;
(3) ряд ступени = независимый эталон (`s_harj_svyaz_helpers.ref_forecast`: свои признаки и lstsq) до 1e-9; (4) формы λ = 1, ½, 0, σ̂²/2, свободные члены, КЛ1, k = 1 и подложенные двойники
(w + m, КЛ1 с лишним днём, двойная поправка) на синтетике различимы; (5) регистрация раньше расчёта: до регистрации `--dev` не загружает панель и не считает ничего. Реальных данных и сети нет."""
from __future__ import annotations

import pytest

import s_harj_svyaz_helpers as H
from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_h1 import calc, reg, run as RUN, spec as S

CARD = H.card_appendix("h1")
CALC = [c for c in CARD if c.n != "6"]  # 1в и 2 код тоже считает (контроль воспроизведения), 6 — готовый ряд
MARGIN = 1e-4  # на деле различия ≥ 1e-3 (см. `test_neighbours_and_doubles_are_distinguishable`)


@pytest.fixture(scope="module")
def panel():
    return H.make_panel(spike=(1, "2019-03-11", 300.0))


@pytest.fixture(scope="module")
def run_all(panel):
    """Ряд ступени `calc.series_of` и вызовы МНК на синтетической панели (окно dev)."""
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        spy = H.FitSpy(mp)
        for c in CALC:
            spy.calls.clear()
            out[c.n] = H.guarded(lambda: (calc.series_of(panel, S.BY_N[c.n], "dev")[0], list(spy.calls)))
    return out


@pytest.fixture(scope="module")
def refs(panel):
    return {c.n: H.ref_of(panel, 1, c) for c in CALC}


# ---- карточка = код ----------------------------------------------------------------------------------------------------------------------------------------------
def test_card_appendix_is_the_h1_ladder_of_eight_steps():
    assert [c.n for c in CARD] == ["1a", "1b", "1v", "2", "3", "4", "5", "6"]
    assert [c.forma for c in CARD[:3]] == ["lvl", "sqrt", "ln"] and all(c.wm == 0 for c in CARD), "у h1 общего наклона w + m нет ни на одной ступени"


def test_code_steps_equal_card_appendix_field_by_field():
    assert [s.n for s in S.STEPS] == [c.n for c in CARD]
    for c, s in zip(CARD, S.STEPS):
        assert (s.form, s.kal, s.svob, s.k, s.skachki, s.wm, s.param, not s.mine) == (c.forma, c.kal, c.svob, c.k, c.skachki, c.wm, c.param, c.ready), c.n
    assert [s.n for s in S.MINE] == ["1a", "1b", "3", "4", "5"] == [c.n for c in CARD if not c.ready]  # пять пар в реестр = «считать» в карточке


def test_card_prose_table_equals_card_appendix():
    assert H.card_prose("2.1") == {c.n: (c.param, c.k) for c in CARD}


# ---- спецификация карточки → то, что подано в МНК ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("c", CALC, ids=lambda c: c.n)
def test_regressors_target_and_parameter_count_of_the_step_equal_card(run_all, refs, c):
    H.check_design(c, H.got(run_all[c.n])[1], refs[c.n][1])


# ---- спецификация карточки → ряд ступени ------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("c", CALC, ids=lambda c: c.n)
def test_step_series_equals_independent_reference_of_card_spec(run_all, refs, c):
    H.check_series(H.got(run_all[c.n])[0], refs[c.n][0], c.n)


def test_levels_and_sqrt_filter_is_active_on_the_synthetic_and_counted(run_all, refs):
    for n in ("1a", "1b"):
        assert refs[n][0]["repl"].sum() > 0 and H.got(run_all[n])[0]["repl"].sum() == refs[n][0]["repl"].sum(), n
    assert not any(H.got(run_all[n])[0]["repl"].any() for n in ("1v", "2", "3", "4", "5"))


def test_neighbours_and_doubles_are_distinguishable(panel):
    """Подложенные правки заметны только там, где меняют прогноз: соседние ступени и двойники (w + m, КЛ1 с лишним днём, КЛ1 + σ̂²/2, другое k, пул вместо бумаг, другая калибровка)."""
    g = H.gaps(panel, 1, CALC)
    assert {"1a|1b", "1b|1v", "1v|2", "2|3", "3|4", "4|5", "4:КЛ1 t⁺ ≤ d+1", "4:КЛ1 + σ̂²/2", "5:k=2", "2:wm=1", "3:svob=pool"} <= set(g)
    assert min(g.values()) > MARGIN, sorted(g.items(), key=lambda kv: kv[1])[:3]


# ---- регистрация раньше расчёта: до регистрации `--dev` не считает ничего ----------------------------------------------------------------------------------------------
@pytest.fixture
def env(tmp_path, monkeypatch):
    """Реестр, пути и расчётные точки входа заменены: любой вызов расчёта (панель, ряд ступени, готовый ряд, метрика) — AssertionError."""
    def boom(name):
        def f(*a, **k):
            raise AssertionError(f"расчёт до регистрации: {name}")
        return f
    monkeypatch.setattr(reestr, "REESTR", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "inputs_sha", lambda: "0" * 64)
    for name in ("DEV", "WALK_JSON", "VYBOR", "BEFORE"):
        monkeypatch.setattr(RUN, name, tmp_path / f"{name}.x")
    monkeypatch.setattr(RUN.engine, "panel", boom("engine.panel"))
    monkeypatch.setattr(RUN.calc, "series_of", boom("calc.series_of"))
    monkeypatch.setattr(RUN.ctl, "saved", boom("ctl.saved"))
    monkeypatch.setattr(RUN.metr, "m17_of", boom("metr.m17_of"))
    return tmp_path / "REESTR.csv"


def prepare(state: str, path) -> None:
    if state == "partial":  # три пары из пяти
        for s in S.MINE[:3]:
            reestr.register(s.id, S.TEAM, S.CYCLE, "dev", S.code_sha(), S.params_sha(s), f"HARJ H1 {s.name}; карточка {S.card_sha()[:16]}", path=path, h=S.H)
    elif state == "full":
        reg.register_all(path)


@pytest.mark.parametrize("entry", ["cmd_dev", "main"])
@pytest.mark.parametrize("state", ["none", "partial"])
def test_dev_before_registration_refuses_without_any_calculation(env, state, entry):
    """Расчёт до регистрации «без записи» (загрузка панели, ряд ступени, метрика) — нарушение порядка: отказ наступает раньше любого вызова расчёта."""
    prepare(state, env)
    with pytest.raises(SystemExit):
        RUN.cmd_dev() if entry == "cmd_dev" else RUN.main(["--dev"])
    assert not RUN.DEV.exists()


@pytest.mark.parametrize("entry", ["cmd_dev", "main"])
def test_positive_control_registered_dev_reaches_the_calculation(env, entry):
    """Шпионы подключены верно: при полной регистрации `--dev` доходит до загрузки панели (первое расчётное обращение)."""
    prepare("full", env)
    with pytest.raises(AssertionError, match="engine.panel"):
        RUN.cmd_dev() if entry == "cmd_dev" else RUN.main(["--dev"])
    assert reg.is_registered(S.BY_N["1a"], env) and len(reestr.read(env)) == 5
