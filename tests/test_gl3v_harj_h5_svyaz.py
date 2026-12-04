"""HARJ H5, связь «карточка → расчёт» (независимый тестировщик). Для КАЖДОЙ ступени 1а…5 карточки `LESTNICA_SNIZU.md`: (1) состав и поля ступеней кода = приложение карточки (разбор своим кодом),
таблица раздела 2.2 = приложение; (2) то, что расчёт реально подал в МНК (столбцы, цель, число параметров, число якорей), = строка карточки; (3) ряд `Ladder.final` = независимый эталон
(`s_harj_svyaz_helpers.ref_forecast`: свои признаки и lstsq) до 1e-9; (4) соседние спецификации и подложенные двойники (общий наклон w + m, КЛ1 с лишним днём, двойная поправка, другое k / свободный член)
на этой синтетике различимы; (5) регистрация раньше расчёта: до регистрации расчёт не вызывается вовсе (шпион на лестнице и контролях), а не только «ничего не записано». Реальных данных нет, сети нет."""
from __future__ import annotations

import pytest

import s_harj_svyaz_helpers as H
from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_h5 import ctrl, ladder as LD, reg, run as RUN, spec as S

CARD = H.card_appendix("h5")
CALC = [c for c in CARD if c.n != "6"]  # ступень 6 готова (ряд точной версии), не считается
MARGIN = 1e-4  # соседние спецификации и двойники обязаны различаться не меньше (на деле ≥ 1e-3, см. `test_neighbours_and_doubles_are_distinguishable`)


@pytest.fixture(scope="module")
def panel():
    return H.make_panel(spike=(1, "2019-03-11", 300.0))


@pytest.fixture(scope="module")
def run_all(panel):
    """Ряд и вызовы МНК каждой ступени `Ladder.final` на синтетической панели (свежая лестница на ступень, чтобы кэш МНК соседей не скрывал вызовы)."""
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        spy = H.FitSpy(mp)
        for c in CALC:
            spy.calls.clear()
            lad = LD.Ladder()
            lad.panels["dev"] = panel
            out[c.n] = H.guarded(lambda: (lad.final(S.BY_N[c.n], "dev"), list(spy.calls)))
    return out


@pytest.fixture(scope="module")
def refs(panel):
    return {c.n: H.ref_of(panel, 5, c) for c in CALC}


# ---- карточка = код ----------------------------------------------------------------------------------------------------------------------------------------------
def test_card_appendix_is_the_h5_ladder_of_eight_steps():
    assert [c.n for c in CARD] == ["1a", "1b", "1v", "2", "3", "4", "5", "6"]
    assert [(c.forma, c.kal, c.svob, c.k, c.skachki, c.wm, c.param) for c in CARD][:3] == [("lvl", "none", "pool", 2, 1, 0, 5), ("sqrt", "none", "pool", 2, 1, 0, 5), ("ln", "none", "pool", 2, 1, 0, 5)]


def test_code_steps_equal_card_appendix_field_by_field():
    assert [s.n for s in S.LADDER] == [c.n for c in CARD]
    for c, s in zip(CARD, S.LADDER):
        assert (s.forma, s.kal, s.svob, s.k, s.skachki, s.wm, s.param, s.ready) == (c.forma, c.kal, c.svob, c.k, c.skachki, c.wm, c.param, c.ready), c.n
    assert [s.n for s in S.TO_COUNT] == [c.n for c in CARD if not c.ready]  # «считать» в карточке = в реестр


def test_card_prose_table_equals_card_appendix():
    """Раздел 2.2 карточки (столбцы «Пар.» и «k») и приложение — один и тот же состав: приложение не разошлось с таблицей."""
    prose = H.card_prose("2.2")
    assert prose == {c.n: (c.param, c.k) for c in CARD}


# ---- спецификация карточки → то, что подано в МНК ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("c", CALC, ids=lambda c: c.n)
def test_regressors_target_and_parameter_count_of_the_step_equal_card(run_all, refs, c):
    H.check_design(c, H.got(run_all[c.n])[1], refs[c.n][1])


# ---- спецификация карточки → ряд ступени ------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("c", CALC, ids=lambda c: c.n)
def test_step_series_equals_independent_reference_of_card_spec(run_all, refs, c):
    H.check_series(H.got(run_all[c.n])[0], refs[c.n][0], c.n)


def test_levels_and_sqrt_filter_is_active_on_the_synthetic_and_counted(run_all, refs):
    """Фильтр 1а / 1б срабатывает на всплеске (иначе тест «ряд = эталон» не отличил бы подложенный фильтр); число замен кода = числу замен эталона."""
    for n in ("1a", "1b"):
        assert refs[n][0]["repl"].sum() > 0 and H.got(run_all[n])[0]["repl"].sum() == refs[n][0]["repl"].sum(), n
    assert not any(H.got(run_all[n])[0]["repl"].any() for n in ("1v", "2", "3", "4", "5"))


def test_neighbours_and_doubles_are_distinguishable(panel):
    """Тест устойчив к подложенным правкам только если на синтетике они меняют прогноз: соседние ступени и двойники (w + m вместо раздельных, КЛ1 с лишним днём, КЛ1 + σ̂²/2,
    другое k, пул вместо бумаг, другая калибровка) отличаются не меньше MARGIN."""
    g = H.gaps(panel, 5, CALC)
    assert {"1b|1v", "2|3", "4|5", "2:wm=1", "5:КЛ1 t⁺ ≤ d+1", "5:КЛ1 + σ̂²/2", "5:k=1", "3:svob=pool", "1a:k=1"} <= set(g)
    assert min(g.values()) > MARGIN, sorted(g.items(), key=lambda kv: kv[1])[:3]


# ---- регистрация раньше расчёта: расчёт до регистрации не вызывается ----------------------------------------------------------------------------------------------
class SpyLadder(LD.Ladder):
    """Любое обращение к расчёту лестницы (панель, МНК, итоговый кадр) — отказ и запись вызова."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = []

    def panel(self, scope):
        self.calls.append(("panel", scope))
        raise AssertionError("расчёт до регистрации: panel")

    def mnk(self, st, scope):
        self.calls.append(("mnk", st.n))
        raise AssertionError("расчёт до регистрации: mnk")

    def final(self, st, window):
        self.calls.append(("final", st.n, window))
        raise AssertionError("расчёт до регистрации: final")


class Control:
    """Контроль-шпион (`pre_ctrl` / `post_ctrl`): считает вызовы."""

    def __init__(self, ans=None) -> None:
        self.n, self.ans = 0, ans or {"К": "ok: подложено"}

    def __call__(self, *a):
        self.n += 1
        return self.ans


@pytest.fixture
def env(tmp_path, monkeypatch):
    sha = {"code": S.code_sha(), "card": S.card_sha(), "inputs": "0" * 64}
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "data")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(S, "sha_all", lambda: dict(sha))
    S.DOCS.mkdir(parents=True), S.OUT.mkdir(parents=True)
    return sha


def prepare(state: str, sha: dict) -> None:
    if state == "partial":  # три пары из семи; REGISTRATION.json есть — отказ обязан дать сама неполнота пар
        for st in S.TO_COUNT[:3]:
            reestr.register(st.rid, S.TEAM, S.CYCLE, "dev", sha["code"], reg.params_sha(st), f"HARJ H5 {st.n}; карточка {sha['card'][:16]}", path=S.REGISTRY, h=S.H)
        (S.OUT / "REGISTRATION.json").write_text("{}")
    elif state != "none":
        reg.register()
        if state == "no_registration_json":
            (S.OUT / "REGISTRATION.json").unlink()
        elif state == "card_changed":
            sha["card"] = "e" * 64
        elif state == "code_changed":
            sha["code"] = "f" * 64


STATES = ["none", "partial", "no_registration_json", "card_changed", "code_changed"]


@pytest.mark.parametrize("state", STATES)
def test_refusal_before_registration_runs_no_calculation_at_all(env, state):
    """Отказ `run_with` — до любого расчёта: ни одного обращения к лестнице, ни контроля до счёта, ни контроля после; ничего не записано. Расчёт «без записи» (контроли, прогнозы dev)
    до регистрации — тоже нарушение порядка карточки (разд. 5, Т10)."""
    prepare(state, env)
    lad, pre, post = SpyLadder(), Control(), Control()
    with pytest.raises(SystemExit):
        RUN.run_with(lad, pre, post)
    assert lad.calls == [] and pre.n == 0 and post.n == 0
    assert not list(S.OUT.glob("*.parquet")) and not list(S.DOCS.rglob("*"))


@pytest.mark.parametrize("state", STATES)
def test_cli_run_before_registration_calls_no_controls_and_no_ladder(env, monkeypatch, state):
    """Тот же порядок через командную строку `--run`: настоящие контроли `ctrl` и лестница заменены шпионами, которые падают при вызове."""
    def boom(*a, **k):
        raise AssertionError("расчёт до регистрации: контроль")
    for name in ("metric", "_same", "exact_kl1", "mine"):
        monkeypatch.setattr(ctrl, name, boom)
    monkeypatch.setattr(LD, "Ladder", SpyLadder)
    prepare(state, env)
    with pytest.raises(SystemExit):
        RUN.main(["--run"])


def test_positive_control_registered_run_reaches_the_controls_first_and_stops_on_their_failure(env):
    """Шпион подключён верно: при полной регистрации `run_with` доходит до контролей (ровно один вызов), а при их провале лестницу не трогает."""
    reg.register()
    lad, pre, post = SpyLadder(), Control({"К1": "РАСХОЖДЕНИЕ: подложено"}), Control()
    with pytest.raises(SystemExit, match="контроль воспроизведения не пройден"):
        RUN.run_with(lad, pre, post)
    assert pre.n == 1 and post.n == 0 and lad.calls == []


def test_check_before_registration_reports_and_touches_no_series(env):
    assert RUN.check() == ["не все пары зарегистрированы"]
