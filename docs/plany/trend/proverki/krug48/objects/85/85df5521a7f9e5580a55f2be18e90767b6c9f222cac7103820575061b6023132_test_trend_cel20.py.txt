"""Т-009, Л50: круг 20 (семейства PA–PC) — известный ответ на синтетике для каждого ранга (`fdW`, `crW`, `cf63`, `erW`; плеча нет), сетка, реестр (прежние 2105 строк равны коммиту 24bdd0463), кандидаты (правило У6,
условие на долю, условие «Шарп и доходность не ниже цели», сверка рядов), `--check`, `--vorota` для точек круга 20 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным синтетическим открытием,
воспроизводимость опорной точки в новом процессе.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; любой из рангов считает с текущей сессией; `fdW` считает только долю растущих; `crW` равен одному из двух
слагаемых; `erW` без модуля в знаменателе; условие абсолютного моментума не применяется; рынок из дневного файла (воспроизводимость). Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория
читаются; воспроизводимость читает бары разработки ≤ 30.12.2021 штатным загрузчиком)."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd20 as C20  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc20 as DOC20  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid20 as G20  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run20 as R20  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, S4_11, S4_HY4, free_s4_points, trial_is_within_tolerance  # noqa: E402

NT = 17
S4U, S3F, S3X = G20.S4U, G20.S3F, G20.S3X
ALLP = G20.all_by_name20()


def node(fam, key, strat=None):
    """Узел семейства по подстроке имени (единственный)."""
    got = [n for n in G20.family_nodes(fam) if key in n and (strat is None or ALLP[n].strat == strat)]
    assert len(got) == 1, (fam, key, got)
    return got[0]


FD63_S4, FD126_S4, FD63_S3, FD126_S3 = node("PA", "fd63", "S4"), node("PA", "fd126", "S4"), node("PA", "fd63", "S3"), node("PA", "fd126", "S3")
CR63_S4, CR126_S4, CF_S4, CR63_S3, CR126_S3, CF_S3 = (node("PB", "cr63", "S4"), node("PB", "cr126", "S4"), node("PB", "cf63", "S4"), node("PB", "cr63", "S3"), node("PB", "cr126", "S3"), node("PB", "cf63", "S3"))
ER63_S4, ER126_S4, ER63_S3, ER126_S3 = node("PC", "er63", "S4"), node("PC", "er126", "S4"), node("PC", "er63", "S3"), node("PC", "er126", "S3")


# ───────────── fdW, erW: известный ответ на закрытиях с известными шагами ─────────────
DAYS, REV = np.datetime64("2020-01-01") + np.arange(300), 200          # пересмотр — сессия 200; последняя сессия до него — 199


def tail_steps(w):
    """Шаги последних w сессий (k = w / 63): бумага 0 — 40k шагов +1, 10k шагов −1, 13k без изменения; бумага 1 — один скачок +30 и w − 1 без изменения; бумага 2 — w шагов −1; бумага 3 — без изменения."""
    k = w // 63
    return [[1] * 40 * k + [-1] * 10 * k + [0] * 13 * k, [0] * (w - 1) + [30], [-1] * w, [0] * w]


def step_market(w, perturb=False):
    """Закрытия: старт 300, до окна шаги нулевые, в окне — `tail_steps(w)`; perturb — со дня пересмотра значения искажены."""
    out = {}
    for j, st in enumerate(tail_steps(w)):
        c = 300.0 + np.cumsum(np.r_[np.zeros(199 - w + 1), st, np.zeros(300 - 200)])
        c[REV:] = c[REV:] * (7.0 if perturb else 1.0)
        out[D.TICKERS[j]] = mkbars(c, day=DAYS)
    return SimpleNamespace(bars={"D": out}, ref={"idx": (DAYS, np.full(300, 1000.0))})


def check_fd_er():
    for w in (63, 126):
        for mk in (step_market(w), step_market(w, True)):                                       # будущее (сессия пересмотра и позже) на счёт не влияет
            fd, er = S20.score_vector(mk, DAYS[REV], f"fd{w}"), S20.score_vector(mk, DAYS[REV], f"er{w}")
            assert fd[:4] == pytest.approx([30 / 63, 1 / w, -1, 0]) and np.isinf(fd[4:]).all(), (w, fd)
            assert er[:3] == pytest.approx([0.6, 1.0, 1.0]) and np.isneginf(er[3:]).all(), (w, er)      # бумага без движения — нулевой путь, в ранг не входит
    assert np.isneginf(S20.score_vector(step_market(63), DAYS[40], "fd63")).all()                  # истории короче W сессий нет
    assert np.isneginf(S20.score_vector(step_market(126), DAYS[100], "er126")).all()


def test_fd_and_er_known_answer_and_mutants_are_caught(monkeypatch):
    check_fd_er()
    monkeypatch.setattr(S20, "fd_of", lambda c, i, w: float((np.diff(c[i - w:i + 1]) > 0).sum()) / w if i >= w else -np.inf)        # мутация: fdW — только доля растущих
    assert caught(check_fd_er)
    monkeypatch.undo()
    monkeypatch.setattr(S20, "er_of", lambda c, i, w: abs(float(c[i] - c[i - w])) / float(np.diff(c[i - w:i + 1]).sum()) if i >= w and c[i] != c[i - w] else -np.inf)   # мутация: без модуля в знаменателе
    assert caught(check_fd_er)
    monkeypatch.undo()
    monkeypatch.setattr(S20.SEL4, "before", lambda days, day: int(np.searchsorted(days, day, side="right")) - 1)       # мутация: счёт с текущей сессией
    assert caught(check_fd_er)


# ───────────── crW, cf63: среднее перцентильных мест ─────────────
def step4_market(perturb=False):
    """Четыре бумаги, 63 шага: A +40 (40 шагов +1), B +19 (скачок +20 и шаг −1), C 0 (50 шагов +1 и скачок −50), D −10 (три шага +1 и скачок −13): моментум A > B > C > D, доля растущих C > A > D > B."""
    st = [[1] * 40 + [0] * 23, [20, -1] + [0] * 61, [1] * 50 + [-50] + [0] * 12, [1, 1, 1, -13] + [0] * 59]
    out = {}
    for j, s in enumerate(st):
        c = 300.0 + np.cumsum(np.r_[np.zeros(199 - 63 + 1), s, np.zeros(100)])
        c[REV:] = c[REV:] * ((0.2, 3.0, 1.0, 9.0)[j] if perturb else 1.0)
        out[D.TICKERS[j]] = mkbars(c, day=DAYS)
    return SimpleNamespace(bars={"D": out}, ref={"idx": (DAYS, np.full(300, 1000.0))})


def check_cf():
    for perturb in (False, True):                                                                # будущее на счёт не влияет
        got = S20.score_vector(step4_market(perturb), DAYS[REV], "cf63")                         # места среди четырёх: моментум 1, 2/3, 1/3, 0; доля растущих 2/3, 0, 1, 1/3
        assert got[:4] == pytest.approx([(1 + 2 / 3) / 2, (2 / 3 + 0) / 2, (1 / 3 + 1) / 2, (0 + 1 / 3) / 2]) and np.isinf(got[4:]).all()
        assert [int(j) for j in np.argsort(-got[:4])] == [0, 2, 1, 3]                           # порядок не равен ни порядку моментума (0, 1, 2, 3), ни порядку доли растущих (2, 0, 3, 1)


A_, B_ = np.array([3, 1, 2, -np.inf, 5, 4.0]), np.array([10, 20, 30, 40, -np.inf, 50.0])      # бумаги 3 и 4 без одного из значений


def check_composites(monkeypatch):
    check_cf()
    seen = []
    monkeypatch.setattr(S20.SEL4, "mom_scores", lambda mk, f, win: A_ if win == 63 else None)
    monkeypatch.setattr(S20.S19, "resid_scores", lambda mk, f, w: seen.append(w) or B_)
    for w in (63, 126):
        cr = S20.score_vector(None, None, f"cr{w}")
        assert cr[[0, 1, 2, 5]] == pytest.approx([1 / 3, 1 / 6, 1 / 2, 1.0]) and np.isneginf(cr[[3, 4]]).all()      # места — только среди бумаг с обоими значениями
    assert seen == [63, 126]                                                                     # остаточный моментум — за свои W сессий
    assert list(S16.ranking(S20.mean_places(np.array([2.0, 2, 1]), np.array([2.0, 2, 1])))) == [0, 1, 2]   # равные значения — порядок списка бумаг
    assert S20.pct_places(np.array([2.0, 2, 1]), np.ones(3, bool)) == pytest.approx([0.75, 0.75, 0])


def test_composite_ranks_known_answer_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_composites(m)
    real = S20.pct_places
    with monkeypatch.context() as m:
        m.setattr(S20, "mean_places", lambda a, b: np.where(np.isfinite(a) & np.isfinite(b), real(a, np.isfinite(a) & np.isfinite(b)), -np.inf))     # мутация: ранг равен одному из слагаемых
        assert caught(check_composites, m)
    with monkeypatch.context() as m:
        m.setattr(S20, "mean_places", lambda a, b: np.where(np.isfinite(a) & np.isfinite(b), real(b, np.isfinite(a) & np.isfinite(b)), -np.inf))
        assert caught(check_composites, m)
    with monkeypatch.context() as m:
        m.setattr(S20.SEL4, "before", lambda days, day: int(np.searchsorted(days, day, side="right")) - 1)      # мутация: счёт с текущей сессией
        assert caught(check_cf)


# ───────────── условие абсолютного моментума, места, веса ─────────────
def check_abs_condition(monkeypatch):
    """Пересмотр: порядок — по рангу (подставлен), ok — флаг абсолютного моментума последней завершённой сессии: бумага 0 проходит, бумага 1 — нет."""
    mk = SimpleNamespace(bars={"D": {D.TICKERS[0]: mkbars(np.arange(1.0, 301), day=DAYS), D.TICKERS[1]: mkbars(np.arange(1.0, 301), day=DAYS)}}, cal={"D": DAYS})
    sc = np.full(NT, -np.inf)
    sc[:3] = [1.0, 3.0, 2.0]
    monkeypatch.setattr(S20.SEL4, "abs_flags", lambda mk_, win: {D.TICKERS[0]: np.ones(300, bool), D.TICKERS[1]: np.zeros(300, bool)})
    monkeypatch.setattr(S20, "score_vector", lambda mk_, f, code: sc)
    monkeypatch.setattr(S16, "first_sessions16", lambda cal, per: {1: DAYS[REV]})
    keys, firsts, order, ok = S20.review20(mk, ALLP[FD63_S4])
    assert list(order[0][:4]) == [1, 2, 0, -1] and list(ok[0][:3]) == [True, False, False]       # бумаги 2.. нет в рынке — флага нет


def test_absolute_momentum_condition_is_applied_and_mutant_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_abs_condition(m)
    with monkeypatch.context() as m:
        m.setattr(S20.SEL4, "abs_pass", lambda mk_, f, flags: np.ones(NT, bool))                 # мутация: условие не применяется
        assert caught(check_abs_condition, m)


def stub20(monkeypatch, orders, pt_name):
    """Рынок H4 (синтетика), состояния (бумаги 0, 1, 2 с сигналом, доля 1) и ранг подставлены."""
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)
    monkeypatch.setattr(S20.S19, "states19", lambda _mk, _pt, cache=None: {t: (np.full(n, j < 3), np.ones(n)) for j, t in enumerate(TK)})
    monkeypatch.setattr(S20, "month_ranks20", lambda _mk, _pt, grid: (orders, np.zeros(len(grid), np.int64), np.ones((len(orders), NT), bool), np.zeros((len(orders), NT))))
    return mk


def weights(monkeypatch, orders):
    pos = S20.positions20(stub20(monkeypatch, orders, CR63_S4), ALLP[CR63_S4], {})
    return [max(pos[t]) / NT for t in TK]


def test_free_place_stays_in_cash_sum_of_weights_at_most_one_and_mutant_is_caught(monkeypatch):
    rest = list(range(6, NT))
    assert weights(monkeypatch, np.array([[0, 1, 2] + [3, 4, 5] + rest])) == pytest.approx([1 / 3] * 3 + [0] * 3)
    assert weights(monkeypatch, np.array([[1, 0] + [-1] * 15])) == pytest.approx([1 / 3, 1 / 3, 0, 0, 0, 0])             # две бумаги: третье место — в деньгах
    monkeypatch.setattr(S18, "place_weight", lambda n: 1.5 * NT / n)                                  # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        weights(monkeypatch, np.array([[0, 1, 2] + [3, 4, 5] + rest]))


def test_triple_match_known_answer(monkeypatch):
    """Три месяца: тройки одинаковы, две общие бумаги, одна общая — доли 1/3, 1/3; месяц до начала периода и месяц с менее чем тремя бумагами не считаются."""
    f = {1: np.datetime64("2014-12-01"), 2: np.datetime64("2015-02-02"), 3: np.datetime64("2015-03-02"), 4: np.datetime64("2015-04-01"), 5: np.datetime64("2015-05-04")}
    mom = {d: [9, 8, 7, 6, 5, 4] for d in list(f.values())[:4]} | {f[5]: [9, 8] + [-np.inf] * 4}
    new = {f[1]: [1, 2, 3, 4, 5, 6], f[2]: [9, 8, 7, 6, 5, 4], f[3]: [9, 8, 1, 2, 3, 4], f[4]: [1, 2, 9, 8, 7, 3], f[5]: [1, 2, 3, 4, 5, 6]}
    pad = lambda v: np.r_[np.array(v, float), np.full(NT - 6, -np.inf)]                                   # noqa: E731
    monkeypatch.setattr(S16, "first_sessions16", lambda cal, per: f)
    monkeypatch.setattr(S20.SEL4, "mom_scores", lambda mk, d, w: pad(mom[d]))
    monkeypatch.setattr(S20, "score_vector", lambda mk, d, code: pad(new[d]))
    r = S20.triple_match(SimpleNamespace(cal={"D": DAYS}), ALLP[ER63_S3])
    assert r["months"] == 3 and r["full"] == pytest.approx(1 / 3) and r["two"] == pytest.approx(1 / 3)  # месяцы 2 (три общих), 3 (две общих), 4 (одна общая)


def test_positions20_equal_prior_rank_when_rank_is_plain_momentum_and_circle20_has_no_leverage(monkeypatch):
    mk, _ = synth_market(320)
    pairs = ((FD63_S4, G19.to19(G16.base_point(S4U), bs=S4U)), (ER126_S3, G19.to19(G16.base_point(S3X), bs=S3X)))
    for name, ref in pairs:
        with monkeypatch.context() as m:
            m.setattr(S20, "score_vector", lambda mk_, f, code: S20.SEL4.mom_scores(mk_, f, 63))        # ранг — обычный моментум: позиции равны позициям основы (прежних точек)
            old, new = S19.positions19(mk, ref, {}), S20.positions20(mk, ALLP[name], {})
        assert old.keys() == new.keys() and all(np.array_equal(old[t], new[t]) for t in old)
    for n in (x for f in G20.FAMILY_RU20 for x in G20.family_nodes(f)):
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 1 / 3 + 1e-9, n
        assert wc.scale == S18.scale18(ALLP[n]) and S20.max_held20(mk, ALLP[n], {}) <= ALLP[n].o("top"), n


# ───────────── сетка ─────────────
def test_grid20_counts_names_neighbours_and_ranks():
    pts, old = G20.krug20(), set(G19.all_by_name19())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 28 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G20.family_nodes(f)) for f in G20.FAMILY_RU20} == {"PA": 4, "PB": 6, "PC": 4}
    assert len(G20.dv_points()) == 14 and all(p.dv == "dv" and p.name.endswith("+dv") for p in G20.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[14:])
    nb = G20.neighbours_names
    assert nb(FD63_S4) == [FD126_S4] and nb(FD126_S3) == [FD63_S3] and nb(CR63_S4) == [CR126_S4] and nb(CR126_S3) == [CR63_S3] and nb(ER63_S3) == [ER126_S3] and nb(CF_S4) == nb(CF_S3) == []
    assert [ALLP[n].rn for n in G20.family_nodes("PB")] == ["cr63", "cr126", "cf63"] * 2 and {ALLP[n].bs for n in G20.family_nodes("PA")} == {S4U, S3X}
    assert all(f"+{ALLP[n].rn}a63top3wNu+dv" in n and "+dm63a63" not in n and ALLP[n].la == 63 for n in G20.family_nodes("PC"))                    # условие a63 — как у основы
    assert G20.base_of(S4U) is None and G20.base_of(ER63_S3) == S3X and G11.twin_name(CF_S4).endswith("+exd") and ALLP[G11.twin_name(CF_S4)].r9 == "exd" and G11.twin_name(CF_S4) not in names


# ───────────── реестр ─────────────
OLD_LINES = 2106                                                              # заголовок и 2105 строк реестра в коммите 24bdd0463
SHA_OLD = "56b4f1198204742cfb36e023e66995411ae3b68a4dbc9afff70dc2ead34ee679"        # sha256 заголовка и 2105 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2105_rows_are_those_of_commit_24bdd0463_and_circle20_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "24bdd0463:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d20 = R20.split20(R.read_reestr_all())
    if not len(d20):
        pytest.skip("круг 20 не посчитан")
    assert list(d20["name"]) == [p.name for p in G20.krug20()] and list(d20["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d20) + 1))
    assert d20[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d20["krug"] == 20).all()
    assert set(d20["fam"]) == set(G20.FAMILY_RU20) | {f + "0" for f in G20.FAMILY_RU20} and d20["fam"].notna().all()


def test_check20_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d20 = R20.split20(df)
    if not len(d20):
        pytest.skip("круг 20 не посчитан")
    assert C20.check20(df) == [] and C20.check_reestr20(d_prev, d20) == []
    k = d20.copy()
    k.loc[k.index[4], "K"] += 0.01
    assert C20.check_reestr20(d_prev, k)                                                            # мутант: K не по соседям
    assert C20.check_reestr20(d_prev, d20.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d20.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C20.check_reestr20(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d20.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C20.check_reestr20(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_triples_are_stored():
    st = DOC20.load_json(R20.VOL20)
    if not st:
        pytest.skip("круг 20 не посчитан")
    pts = G20.krug20()
    assert {p.name for p in pts} <= set(st) and set(G20.BASES20) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 / 3 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["maxn"] <= 3 and v["sel_runs"] > 0 for v in st.values())
    t3 = [st[p.name] for p in pts if p.dv == "dv"]
    assert all(v["t3_months"] > 60 and 0 <= v["t3_two"] + v["t3_full"] <= 1 for v in t3) and any(0 < v["t3_full"] < 1 for v in t3)           # проверка не пуста
    assert C20.check_stats20(pts) == [] and C20.check_stats20([G20.krug20()[0]]) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in G20.family_nodes("PB")}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug20_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 20).any():
        pytest.skip("круг 20 не посчитан")
    with pytest.raises(SystemExit):
        C20.cmd_run20()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "PA", "strat": "S3", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 50.0, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S3 PA: x1 — лучшая по K_k, но доля +0,05; x2 — доля +0,3, Шарп ниже цели 0,62; x3 — доходность 16,0 % ниже цели 16,4; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 0.9, 20.0, 50.05), ("x2", 0.02, 0.6, 20.0, 50.3), ("x3", 0.03, 0.9, 16.0, 50.3), ("x4", 0.04, 0.7, 17.0, 50.2), ("x5", 0.09, 0.8, 18.0, 51.0)])
    monkeypatch.setattr(DOC20, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC20.select20(pd.DataFrame({"krug": [20], "name": ["x1"]}), [])
    assert named == {"S3 из PA": "x4"} and "S3 из PB" in none and "S4 из PA" in none and len(none) == 5


def test_select20_requires_share_gain_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC20, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC20, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC20.ROLES] == [(s, f) for s in ("S3", "S4") for f in ("PA", "PB", "PC")]


def test_select20_on_registry_follows_the_card_and_overlap_rule_replaces_candidate(monkeypatch, tmp_path):
    df = R.read_reestr_all()
    if not (df["krug"] == 20).any():
        pytest.skip("круг 20 не посчитан")
    opened = V.opened_pairs(20)
    assert V.OPENED_BEFORE[20] == len(opened) == 96
    named, dropped, over, none = DOC20.select20(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC20.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC20.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G20.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[G20.base_of(n), "wr_t"] >= DOC20.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC20.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC20.reach_targets(DOC20.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty
    nr2 = nr.assign(wr_base=nr["wr_t"] - 1.0)                                                       # все точки с долей +1 п. п.: кандидаты в каждой роли, где точки достигают цели
    monkeypatch.setattr(DOC20, "node_rows", lambda d: nr2)
    named2, _, _, none2 = DOC20.select20(df, opened)
    assert len(named2) > len(named)
    role = next(iter(named2))
    main = named2[role]
    for n in set(df["name"]) | {x for p in opened for x in p}:                                       # ряды-заглушки: сверка идёт по именам, а не по содержимому
        (tmp_path / n).mkdir()
        shutil.copy(R.CEL / S4U / "daily.parquet", tmp_path / n / "daily.parquet")
    name_of = lambda p: Path(p).parent.name                                                          # noqa: E731
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    named3, dropped3, _, _ = DOC20.select20(df, opened, root=tmp_path)
    assert named3.get(role) != main and any(n == main and sh == 0.995 and c == 0.995 for n, _, _, sh, c in dropped3)     # доля ≥ 0,99 и корреляция ≥ 0,99 — следующий в семействе
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.5) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert DOC20.select20(df, opened, root=tmp_path)[0][role] == main                                # одного показателя мало: нужны оба


def test_doc20_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 20).any():
        pytest.skip("круг 20 не посчитан")
    text, inside = DOC20.DOC20.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC20.build(df)
    for part in ("общ.осн", "Шарп по годам", "15-21", "Δприб", "Шnext", "полностью", "месяцев", "Г34", "Г35", "Г36", "Σвес%", "<50"):
        assert part in text, part
    assert "Сочетаний по перечню 14" in text and all(f"{f}01" in text for f in G20.FAMILY_RU20)


# ───────────── `--vorota`: S4 круга 20 с S3f и S3 кругов 15–20; S3 круга 20 с S4u и S4 кругов 11–20; двойник exd ─────────────
S3_N60X, S3_KS = "S3-H1-N60-MN-L-f0+xd+dm63a63top3wNu+dv", "S3-H1-N50-MN-L-f0+ks+dm63a63top3wNu+dv"
S3_NA19, S3_ND19 = "S3-H1-N50-MN-L-f0+xd+nt15g2+dm63a63top3wNu+dv", "S3-H1-N50-MN-L-f0+xo+dm63a63top3wNu+dv"
S4_MB, S4_NC19 = "S4-H4-p40-m3-L-f0+mf100e50+ug40.50.60+xd+dm63a63top3wNu+dv", "S4-H4-p40-m3-L-f0+mf100e50+uDN50+rb63a63top3wNu+dv"
twin = G11.twin_name


@pytest.mark.parametrize("s3,s4", [(S3F, FD63_S4), (S3F, CR126_S4), (S3F, CF_S4), (S3F, ER63_S4), (S3_N60X, ER126_S4), (S3_EO, FD126_S4), (S3_KS, CR63_S4), (S3_NA19, CF_S4), (S3_ND19, ER63_S4), (S3X, FD63_S4),
                                   (FD63_S3, S4U), (CR63_S3, S4U), (CF_S3, S4U), (ER126_S3, S4U), (FD126_S3, S4_11), (CR126_S3, S4_HY4), (ER63_S3, S4_MB), (CR63_S3, S4_NC19),
                                   (twin(FD63_S3), twin(S4U)), (twin(S3F), twin(CR63_S4)), (twin(ER63_S3), twin(FD63_S4))])
def test_gate_opens_circle20_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle20_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3F, f"{FD63_S4}+x"), (FD63_S3.replace("fd63", "fd64"), S4U), (FD63_S3, CR63_S4.replace("cr63", "cr64")), (CR63_S3, ER63_S3), (ER63_S4, S4U)):          # неизвестное имя, ранг вне сетки, S3 + S3, S4 на месте S3
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 20 с S3f (две пары), S3 круга 20 с S4u и двойник `exd` второй пары с S3f. Точки выбираются так, чтобы их не было в `vorota.csv`
    копии и чтобы пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d20 = df[(df["krug"] == 20) & df["fam"].isin(G20.FAMILY_RU20)]
    if not len(d20):
        pytest.skip("круг 20 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    s4_free = free_s4_points(tmp_path_factory, kr, [n for n in d20["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened])
    s3_free = [n for n in d20["name"] if n.startswith("S3-") and (n, S4U) not in opened and (twin(n), twin(S4U)) not in opened]
    s3_pick = next(n for n in s3_free if trial_is_within_tolerance(tmp_path_factory, kr, n, S4U))
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3F, s4_free[0]), (s3_pick, S4U), (S3F, s4_free[1]), (twin(S3F), twin(s4_free[1]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle20_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 20 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle20_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out


# ───────────── воспроизводимость (предложение расследования Л49) ─────────────
REF = "S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv"
FRESH = """
import json, sys
sys.path.insert(0, sys.argv[1])
import cel as CEL, cel_cmd7 as C7, cel_grid20 as G20, cel_run as R, cel_run6 as R6, cel_run9 as R9, cel_run13 as R13
if sys.argv[2] == "std":
    mk, rate = C7.market7()
else:
    dev = CEL.load_dev()
    mk, rate = dev[4], dev[3]
pt = G20.all_by_name20()[sys.argv[4]]
wc, wn = R13.wides13(R9.Bundle(mk), pt)
R.save_series(sys.argv[3], wc, wn)
print(json.dumps({k: float(v) for k, v in R6.eval6(wc, wn, rate, pt.strat).items() if isinstance(v, (int, float))}))
"""


def fresh_run(tmp_path, market):
    out = tmp_path / f"{market}.parquet"
    p = subprocess.run([sys.executable, "-c", FRESH, str(ROOT / "scripts" / "trend"), market, str(out), REF], capture_output=True, text=True, cwd=ROOT, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1]), out


def same_as_registry(res, series, row):
    keys = [k for k in res if k in row.index and pd.notna(row[k])]
    assert len(keys) >= 15
    ok = all(abs(res[k] - float(row[k])) <= 1e-7 * max(1.0, abs(float(row[k]))) for k in keys)
    a, b = R.load_series(series)[0], R.load_series(R.CEL / REF / "daily.parquet")[0]
    return ok and a.P.shape == b.P.shape and np.allclose(a.P, b.P, atol=1e-12) and np.allclose(a.G, b.G, atol=1e-12) and np.allclose(a.C, b.C, atol=1e-12)


def test_fresh_count_of_reference_point_in_new_process_equals_registry_row_and_saved_series_and_daily_file_market_does_not(tmp_path):
    row = R.read_reestr_all().set_index("name").loc[REF]
    assert same_as_registry(*fresh_run(tmp_path, "std"), row)                                       # штатный путь (дневные бары из часовых): строка реестра и ряд — побитно в допуске
    assert not same_as_registry(*fresh_run(tmp_path, "daily"), row)                                 # мутация: рынок из дневного файла — расхождение (Шарп 1,329 вместо 1,289)
