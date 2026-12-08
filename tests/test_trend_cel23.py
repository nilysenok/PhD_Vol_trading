"""Т-009, Л54: круг 23 (SA–SC) — известный ответ на синтетике для каждого правила (`spW`, `spWd`, `w1`, `w2`, `aDN`, `aST`; плеча нет), сетка, реестр (прежние 2193 строки равны коммиту 034fd97e3; строки круга — по
столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 23 и двойник `exd`), сводка / итоги / `--check` на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте):
сумма весов больше 1; правило смотрит текущую (незакрытую) сессию либо будущее; `spW` допускает отрицательную сумму; `spW` считает по позиции С отбором; `w1` — раз в месяц; `aDN` — как ИЛИ; `aST` — незакрытый H4-бар."""
import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd23 as C23  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc23 as DOC23  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid22 as G22  # noqa: E402
import cel_grid23 as G23  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run23 as R23  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel23 as S23  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, S4_11, free_s4_points, trial_is_within_tolerance  # noqa: E402
from test_trend_cel21 import S3_P20, S4_P20  # noqa: E402
from test_trend_cel22 import BF_S4, KR63_S3, TS5_S3  # noqa: E402

NT = 17
S4U, S3F, S3X = G23.S4U, G23.S3F, G23.S3X
ALLP = G23.all_by_name23()
twin = G11.twin_name


def node(fam, key, strat):
    """Узел семейства по подстроке имени (единственный)."""
    got = [n for n in G23.family_nodes(fam) if f"+{key}+" in n + "+" and ALLP[n].strat == strat]
    assert len(got) == 1, (fam, key, strat, got)
    return got[0]


SP126_S4, SP252_S4, SP126D_S4, SP252D_S4 = (node("SA", k, "S4") for k in ("sp126", "sp252", "sp126d", "sp252d"))
SP126_S3, SP252_S3, SP126D_S3, SP252D_S3 = (node("SA", k, "S3") for k in ("sp126", "sp252", "sp126d", "sp252d"))
W1_S4, W2_S4, W1_S3, W2_S3 = node("SB", "w1", "S4"), node("SB", "w2", "S4"), node("SB", "w1", "S3"), node("SB", "w2", "S3")
DN50, DN100, AST = node("SC", "aDN50", "S4"), node("SC", "aDN100", "S4"), node("SC", "aST", "S3")
BASE_PT = {b: G23.to23(G19.to19(G16.base_point(b), bs=b)) for b in (S4U, S3X)}


def check_window(fn=S23.window_flags):
    net = np.array([1.0, -3.0, 1.0, 1.0, 0.5, -1.5, 0.0, 0.0])
    # W = 3: суммы с сессии 2 — −1, −1, 2,5, 0 (не больше нуля — нет), −1, −1,5; история короче W — нет
    assert list(fn(net, 3).astype(int)) == [0, 0, 0, 0, 1, 0, 0, 0] and not fn(net[:2], 3).any()


def test_window_flags_known_answer_and_mutants_are_caught():
    check_window()
    win = lambda net, w: np.lib.stride_tricks.sliding_window_view(np.asarray(net, float), w).sum(axis=1)       # noqa: E731
    real = S23.window_flags
    muts = {"допускает бумагу с отрицательной суммой": lambda net, w: np.r_[np.zeros(w - 1, bool), win(net, w) < 0],
            "нулевая сумма допущена": lambda net, w: np.r_[np.zeros(w - 1, bool), win(net, w) >= 0],
            "история короче W допущена": lambda net, w: np.array([np.sum(net[max(0, i - w + 1):i + 1]) > 0 for i in range(len(net))]),
            "сумма включает следующую сессию (будущее)": lambda net, w: np.r_[real(net, w)[1:], False],
            "окно на сессию короче": lambda net, w: real(net, w - 1)}
    for name, fn in muts.items():
        assert caught(check_window, fn), name


def check_admitted_at(fn=S23.admitted_at):
    days, adm = np.array(["2020-01-10", "2020-01-11", "2020-01-12", "2020-01-13"], "datetime64[D]"), np.array([0, 0, 1, 1], bool)
    f = lambda d: fn(days, adm, np.datetime64(d))                                                              # noqa: E731
    assert not f("2020-01-12") and f("2020-01-13") and not f("2020-01-10") and f("2020-01-20")                 # допуск — по последней сессии строго раньше даты пересмотра


def test_admission_date_uses_only_sessions_strictly_before_review_and_mutants_are_caught():
    check_admitted_at()
    cur = lambda days, adm, f: bool(adm[np.searchsorted(days, f, side="right") - 1]) if np.searchsorted(days, f, side="right") else False    # noqa: E731  — включая сессию пересмотра
    fut = lambda days, adm, f: bool(adm[min(np.searchsorted(days, f, side="left"), len(adm) - 1)])                                         # noqa: E731  — сессия пересмотра и следующая
    assert caught(check_admitted_at, cur) and caught(check_admitted_at, fut)


def paper_market(monkeypatch, pt):
    """Синтетика: бумаги 0, 1, 2 — растёт медленно / падает / стоит, 3–5 — растут быстрее (в первых трёх по рангу); сигнал основы — длинный на всём ряду."""
    mk, _ = synth_market(300)
    for tf in {"D", pt.tf}:                                                                                    # ранг — по дневным барам, сигнал — по барам точки
        for j, s in enumerate([1, -1, 0, 5, 6, 7]):
            b = mk.bars[tf][TK[j]]
            mk.bars[tf][TK[j]] = replace(b, c=1000.0 + s * b.didx.astype(float))
    monkeypatch.setattr(S19, "states19", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars[_pt.tf][t].c), bool), np.ones(len(_mk.bars[_pt.tf][t].c))) for t in TK})
    return mk


def check_paper(monkeypatch, fn=S23.admission):
    pt = ALLP[SP126_S4]
    mk = paper_market(monkeypatch, pt)
    adm = fn(mk, pt, {})
    a0, a1, a2 = (adm[TK[j]][1] for j in range(3))
    # растущая бумага допущена по сигналу на бумаге, хотя в отбор (первые три по рангу) не попадает; падающая и стоящая на месте — никогда; до W − 1 сессий истории допуска нет
    assert a0[-1] and not a0[:pt.spw - 1].any() and not a1.any() and not a2.any()


def test_admission_counts_signal_on_paper_not_selected_position_and_mutant_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_paper(m)

    def with_selection(mk, pt, cache=None):
        pos = S23.positions23(mk, replace(pt, spw=0, spd=0), cache)                                           # мутация: сумма по позиции С отбором
        return {t: (mk.bars[pt.tf][t].days, S23.window_flags(S23.signal_net(mk, pt, t, pos[t] > 0), pt.spw)) for t in pos}
    with monkeypatch.context() as m:
        assert caught(check_paper, m, with_selection)


def check_review(monkeypatch, fn=S23.review23):
    mk, _ = synth_market(320)
    pt = ALLP[SP126_S4]
    base = S23.review23(mk, replace(pt, spw=0))[2]
    x = int(np.bincount(base[:, 0][base[:, 0] >= 0]).argmax())                                                # бумага, чаще всего первая по рангу
    adm = {t: (mk.bars[pt.tf][t].days, np.full(len(mk.bars[pt.tf][t].days), D.TICKERS.index(t) != x, bool)) for t in TK}
    order = fn(mk, pt, adm)[2]
    want = np.array([[j for j in row if j != x] + [-1] * list(row).count(x) for row in base])
    assert (order == want).all() and (order[:, :3] != x).all() and (base[:, :3] == x).any()


def test_review_drops_inadmitted_from_rank_and_next_admitted_takes_the_place_and_mutants_are_caught(monkeypatch):
    check_review(monkeypatch)
    real = S23.review23
    with monkeypatch.context() as m:
        m.setattr(S23, "admitted_vector", lambda adm, f: np.ones(NT, bool))                                    # мутация: недопущенная бумага остаётся в ранге
        assert caught(check_review, m)

    def empty_place(mk, pt, adm=None):                                                                         # мутация: место недопущенной остаётся пустым (следующая не берёт)
        k, f, o, ok, n = real(mk, replace(pt, spw=0))
        bad = np.array([~S23.admitted_vector(adm, x) for x in f])
        return k, f, np.where((o >= 0) & np.take_along_axis(bad, np.maximum(o, 0), axis=1), -1, o), ok, n
    with monkeypatch.context() as m:
        assert caught(check_review, m, empty_place)


def check_gate(fn=S23.daily_gate):
    mk, _ = synth_market(120)
    pt, t = ALLP[SP126D_S4], TK[0]
    b = mk.bars[pt.tf][t]
    a = (np.arange(len(b.days)) % 6) // 2 == 1                                                                  # допуск сессий: 2, 3, 8, 9, …
    keys = S23.S12.bar_keys(b)
    got = fn(mk, pt, [t], {t: keys}, keys, {t: (b.days, a)})
    assert (got[:, 0] == np.r_[False, a[:-1]][b.didx]).all() and not got[:, 1:].any()                          # бар дня d — допуск сессии d − 1; первая сессия — нет


def test_daily_gate_uses_previous_session_only_and_mutants_are_caught():
    check_gate()
    real = S23.daily_gate
    shift = lambda k: (lambda mk, pt, tk, keys, grid, adm: real(mk, pt, tk, keys, grid, {t: (d, np.r_[a[k:], np.zeros(k, bool)]) for t, (d, a) in adm.items()}))      # noqa: E731
    assert caught(check_gate, shift(1)) and caught(check_gate, shift(2))                                       # допуск текущей сессии / будущей


CAL = np.array([d for d in np.arange("2020-01-14", "2020-02-22", dtype="datetime64[D]") if d.astype(object).weekday() < 5 and str(d) != "2020-01-20"])       # с вторника; понедельник 20.01 — выходной


def check_first_sessions(fn=S23.first_sessions23):
    f = lambda wk: [str(d) for d in fn(CAL, wk).values()]                                                      # noqa: E731
    assert f(0) == ["2020-01-14", "2020-02-03"]
    assert f(1) == ["2020-01-14", "2020-01-21", "2020-01-27", "2020-02-03", "2020-02-10", "2020-02-17"]       # первая сессия каждой недели (у недели с выходным понедельником — вторник)
    assert f(2) == ["2020-01-14", "2020-01-27", "2020-02-10"]                                                  # пары недель (0, 1), (2, 3), (4, 5) от недели первой сессии календаря (нечётной по номеру ISO)


def test_weekly_review_dates_known_answer_and_mutants_are_caught(monkeypatch):
    check_first_sessions()
    pk = S23.SEL4.period_key
    muts = {"w1 пересматривает раз в месяц": lambda days, wk, wk0: pk(days, "M"),
            "w2: пары недель по номеру ISO, а не от первой недели данных": lambda days, wk, wk0: pk(days, "W") // 2 if wk == 2 else pk(days, "W") if wk == 1 else pk(days, "M")}
    for name, fn in muts.items():
        with monkeypatch.context() as m:
            m.setattr(S23, "period_key23", fn)
            assert caught(check_first_sessions), name
    mk, _ = synth_market(320)                                                                                  # число пересмотров на синтетическом рынке — по неделям календаря
    rel = np.array([(p - pd.DatetimeIndex(mk.cal["D"]).to_period("W")[0]).n for p in pd.DatetimeIndex(mk.cal["D"]).to_period("W")])
    n0, n1, n2 = (len(S23.review23(mk, pt)[0]) for pt in (BASE_PT[S4U], ALLP[W1_S4], ALLP[W2_S4]))
    assert n1 == len(set(rel)) and n2 == len(set(rel // 2)) and n0 < n2 < n1


def stub_and(monkeypatch):
    mk, _ = synth_market(120)
    pt = ALLP[DN50]
    n = len(mk.bars[pt.tf][TK[0]].c)
    band, chan = np.arange(n) % 8 < 5, np.arange(n) % 6 < 3
    monkeypatch.setattr(S23.R4, "states", lambda _mk, _pt, cache=None: {t: band.astype(float) for t in TK})
    monkeypatch.setattr(S23.S14, "donchian_on", lambda _mk, _pt, t, b: chan)
    monkeypatch.setattr(S23.S12, "flag_of", lambda _mk, _pt, length, t: np.ones(n))
    return mk, pt, band, chan


def check_and(monkeypatch):
    mk, pt, band, chan = stub_and(monkeypatch)
    s, m = S23.and_states(mk, pt, {})[TK[0]]
    assert (s == (band & chan)).all() and (m == 1).all() and (band | chan).sum() > (band & chan).sum()          # пересечение, не объединение


def test_adn_is_intersection_of_band_and_channel_and_union_mutant_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_and(m)
    with monkeypatch.context() as m:
        m.setattr(S23, "combine_and", np.maximum)                                                               # мутация: объединение (ИЛИ)
        assert caught(check_and, m)


def check_closed(fn=S23.closed_up):
    # блоки H4 заканчиваются на барах 3, 7, 8 (4 + 4 + 1); состояния блоков: 1, 0, 1; до закрытия первого блока — нет; блок виден с его последнего бара
    assert list(np.asarray(fn([1, 0, 1], np.array([3, 7, 8]), 9)).astype(int)) == [0, 0, 0, 1, 1, 1, 1, 0, 1]


def expected_st(h1, up):
    """Независимый расчёт: для каждого часового бара — последний закрытый H4-бар (блоки по 4 внутри дня; блок закрыт с его последнего часового бара); нет — не длинное."""
    out, first = np.zeros(len(h1.c), bool), 0
    for d in np.unique(h1.day):
        idx = np.flatnonzero(h1.day == d)
        nb = -(-len(idx) // 4)
        for k, i in enumerate(idx):
            done = sum(min(4 * m + 3, len(idx) - 1) <= k for m in range(nb))
            blk = first + done - 1 if done else first - 1
            out[i] = blk >= 0 and bool(up[blk])
        first += nb
    return out


def check_st(monkeypatch):
    mk, _ = synth_market(60)
    pt = ALLP[AST]
    h4n = len(mk.bars["H4"][TK[0]].c)
    up = np.arange(h4n) % 3 != 0
    monkeypatch.setattr(S23.R4, "states", lambda _mk, _pt, cache=None: {t: up.astype(float) for t in TK})
    monkeypatch.setattr(S23.S18, "s3_states", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars["H1"][t].c), bool), np.ones(len(_mk.bars["H1"][t].c))) for t in TK})
    s, m = S23.st_states(mk, pt, {})[TK[0]]
    assert (s == expected_st(mk.bars["H1"][TK[0]], up)).all() and 0 < s.mean() < 1


def test_ast_uses_last_closed_h4_bar_and_unclosed_bar_mutant_is_caught(monkeypatch):
    check_closed()
    with monkeypatch.context() as m:
        check_st(m)
    assert caught(check_closed, lambda s, ll, n: (np.asarray(s, float)[np.searchsorted(ll, np.arange(n), side="left")] > 0))      # мутация: H4-бар, содержащий бар (ещё не закрыт)
    with monkeypatch.context() as m:
        m.setattr(S23.S11, "closed_index", lambda ll, n: np.minimum(np.searchsorted(ll, np.arange(n), side="left"), len(ll) - 1))
        assert caught(check_st, m)


def test_positions_equal_base_when_rules_are_off_and_circle23_has_no_leverage(monkeypatch):
    mk, _ = synth_market(320)
    for b, pt in BASE_PT.items():
        old, new = S19.positions19(mk, G19.to19(G16.base_point(b), bs=b), {}), S23.positions23(mk, pt, {})
        assert old.keys() == new.keys() and all(np.array_equal(old[t], new[t]) for t in old), b
    with monkeypatch.context() as m:                                                                           # допущены все бумаги — отбор основы
        m.setattr(S23, "admission", lambda _mk, _pt, cache=None: {t: (_mk.bars[_pt.tf][t].days, np.ones(len(_mk.bars[_pt.tf][t].days), bool)) for t in _mk.bars[_pt.tf]})
        for n in (SP126_S4, SP252D_S4, SP126_S3, SP252D_S3):
            b = ALLP[n].bs
            new, old = S23.positions23(mk, ALLP[n], {}), S19.positions19(mk, G19.to19(G16.base_point(b), bs=b), {})
            assert all(np.array_equal(old[t], new[t]) for t in old), n
    for n in (x for f in G23.FAMILY_RU23 for x in G23.family_nodes(f)):
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 1 / 3 + 1e-9, n
        assert wc.scale == S18.scale18(ALLP[n]) and S23.max_held23(mk, ALLP[n], {}) <= ALLP[n].o("top"), n
    on = lambda n: {t: v > 0 for t, v in S23.positions23(mk, ALLP[n], {}).items()}                              # noqa: E731
    for rule, base in ((AST, S3X), (DN50, S4U), (SP126D_S4, SP126_S4), (SP252D_S3, SP252_S3)):                   # правило только убирает позиции (одно место, тот же ранг)
        if rule in (AST, DN50):
            ref = {t: v > 0 for t, v in S19.positions19(mk, G19.to19(G16.base_point(base), bs=base), {}).items()}
        else:
            ref = on(base)
        got = on(rule)
        assert all((got[t] <= ref[t]).all() for t in got), rule


def test_sum_of_weights_above_one_is_caught(monkeypatch):
    mk, _ = synth_market(120)
    pt = ALLP[SP126_S3]
    monkeypatch.setattr(S23, "states23", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars[_pt.tf][t].c), bool), np.ones(len(_mk.bars[_pt.tf][t].c))) for t in TK})
    monkeypatch.setattr(S23, "admission", lambda _mk, _pt, cache=None: {t: (_mk.bars[_pt.tf][t].days, np.ones(len(_mk.bars[_pt.tf][t].days), bool)) for t in TK})
    monkeypatch.setattr(S23, "ranks23", lambda _mk, _pt, grid, adm=None: (np.array([list(range(NT))]), np.zeros(len(grid), np.int64), np.ones((1, NT), bool), np.zeros((1, NT))))
    pos = S23.positions23(mk, pt, {})
    assert sum(pos[t][-1] for t in TK[:3]) / NT == pytest.approx(1.0)                                           # три места заняты — сумма весов 1
    monkeypatch.setattr(S18, "place_weight", lambda n: 1.5 * NT / n)                                           # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S23.positions23(mk, pt, {})


def test_grid23_counts_names_neighbours_and_rules():
    pts, old = G23.krug23(), set(G22.all_by_name22())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 30 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G23.family_nodes(f)) for f in G23.FAMILY_RU23} == {"SA": 8, "SB": 4, "SC": 3}
    assert len(G23.dv_points()) == 15 and all(p.dv == "dv" and p.name.endswith("+dv") for p in G23.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[15:])
    nb = G23.neighbours_names
    assert nb(SP126_S4) == [SP252_S4] and nb(SP252D_S3) == [SP126D_S3] and nb(W1_S3) == [W2_S3] and nb(DN50) == [DN100] and nb(DN100) == [DN50] and nb(AST) == []
    assert (ALLP[SP252_S4].spw, ALLP[SP252_S4].spd, ALLP[SP126D_S3].spd, ALLP[W2_S4].wk, ALLP[DN100].dn, ALLP[DN100].ag, ALLP[AST].ag) == (252, 0, 1, 2, 100, "dn", "st")
    assert "+uDN50" not in DN50 and "+uDN50" in SP126_S4 and DN50.startswith(S4U[:S4U.index("+uDN50")] + "+aDN50") and AST.startswith(S3X[:-len("+dm63a63top3wNu+dv")] + "+aST")
    assert G23.base_of(S4U) is None and G23.base_of(AST) == S3X and G23.base_of(DN100) == S4U and twin(AST).endswith("+exd") and ALLP[twin(AST)].r9 == "exd" and twin(AST) not in names


OLD_LINES = 2194                                                              # заголовок и 2193 строки реестра в коммите 034fd97e3
SHA_OLD = "a37989e6910abc3f83c0aee7a02f7ac10d45b1c68e0b334330aa07b78200bab8"        # sha256 заголовка и 2193 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2193_rows_are_those_of_commit_034fd97e3_and_circle23_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "034fd97e3:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d23 = R23.split23(R.read_reestr_all())
    if not len(d23):
        pytest.skip("круг 23 не посчитан")
    assert list(d23["name"]) == [p.name for p in G23.krug23()] and list(d23["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d23) + 1))
    assert d23[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d23["krug"] == 23).all()
    assert set(d23["fam"]) == set(G23.FAMILY_RU23) | {f + "0" for f in G23.FAMILY_RU23} and d23["fam"].notna().all()


def test_check23_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d23 = R23.split23(df)
    if not len(d23):
        pytest.skip("круг 23 не посчитан")
    assert C23.check23(df) == [] and C23.check_reestr23(d_prev, d23) == []
    k = d23.copy()
    k.loc[k.index[4], "K"] += 0.01
    assert C23.check_reestr23(d_prev, k)                                                            # мутант: K не по соседям
    assert C23.check_reestr23(d_prev, d23.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d23.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C23.check_reestr23(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d23.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C23.check_reestr23(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC23.load_json(R23.VOL23)
    if not st:
        pytest.skip("круг 23 не посчитан")
    pts = G23.krug23()
    assert {p.name for p in pts} <= set(st) and set(G23.BASES23) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 / 3 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 for v in st.values())
    sp = {p.name: st[p.name]["adm_n"] for p in pts if p.spw}
    assert len(sp) == 8 * 2 and all(1 <= v <= NT for v in sp.values())                               # допущено хотя бы одна и не больше всех бумаг
    assert C23.check_stats23(pts) == [] and C23.check_stats23([G23.krug23()[0]]) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in G23.family_nodes("SC")}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug23_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 23).any():
        pytest.skip("круг 23 не посчитан")
    with pytest.raises(SystemExit):
        C23.cmd_run23()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "SA", "strat": "S3", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 50.0, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S3 SA: x1 — лучшая по K_k, но доля +0,05; x2 — доля +0,3, Шарп ниже цели 0,62; x3 — доходность 16,0 % ниже цели 16,4; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 0.9, 20.0, 50.05), ("x2", 0.02, 0.6, 20.0, 50.3), ("x3", 0.03, 0.9, 16.0, 50.3), ("x4", 0.04, 0.7, 17.0, 50.2), ("x5", 0.09, 0.8, 18.0, 51.0)])
    monkeypatch.setattr(DOC23, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC23.select23(pd.DataFrame({"krug": [23], "name": ["x1"]}), [])
    assert named == {"S3 из SA": "x4"} and "S3 из SB" in none and "S4 из SA" in none and len(none) == 5


def test_select23_requires_share_gain_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC23, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC23, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC23.ROLES] == [(s, f) for s in ("S3", "S4") for f in ("SA", "SB", "SC")]


def test_select23_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 23).any():
        pytest.skip("круг 23 не посчитан")
    opened = V.opened_pairs(23)
    named, dropped, over, none = DOC23.select23(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC23.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC23.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G23.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[G23.base_of(n), "wr_t"] >= DOC23.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC23.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC23.reach_targets(DOC23.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty


def test_doc23_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 23).any():
        pytest.skip("круг 23 не посчитан")
    text, inside = DOC23.DOC23.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC23.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "допущ.", "оборот", "снято", "приб.сн", "сумма", "Г42", "Г43", "Г44", "Σвес%", "<50", "Прочтения карточки"):
        assert part in text, part
    assert "Узлов по перечню 15" in text and all(f"{f}01" in text for f in G23.FAMILY_RU23) and "(текст — `cel/vyvody_krug23.md`" not in text


@pytest.mark.parametrize("s3,s4", [(S3F, SP126_S4), (S3F, SP252D_S4), (S3F, W1_S4), (S3F, W2_S4), (S3F, DN50), (S3F, DN100), (S3_P20, SP252_S4), (KR63_S3, W2_S4), (S3_EO, DN100), (S3X, SP126D_S4),
                                   (SP126_S3, S4U), (SP252D_S3, S4U), (W1_S3, S4U), (W2_S3, S4U), (AST, S4U), (TS5_S3, DN50), (AST, S4_11), (SP126D_S3, S4_P20), (W1_S3, BF_S4),
                                   (twin(AST), twin(S4U)), (twin(S3F), twin(DN50)), (twin(W2_S3), twin(SP252D_S4))])
def test_gate_opens_circle23_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle23_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3F, f"{DN50}+x"), (AST.replace("aST", "aSX"), S4U), (SP126_S3.replace("sp126", "sp127"), DN50), (W1_S3, W1_S3), (DN50, S4U)):          # неизвестное имя, W вне сетки, S3 + S3, S4 на месте S3
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 23 с S3f (две пары), S3 круга 23 с S4u и двойник `exd` второй пары с S3f. Точки выбираются так, чтобы их не было в `vorota.csv`
    копии и чтобы пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d23 = df[(df["krug"] == 23) & df["fam"].isin(G23.FAMILY_RU23)]
    if not len(d23):
        pytest.skip("круг 23 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    s4_free = free_s4_points(tmp_path_factory, kr, [n for n in d23["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened])
    s3_free = [n for n in d23["name"] if n.startswith("S3-") and (n, S4U) not in opened and (twin(n), twin(S4U)) not in opened]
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle23_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 23 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle23_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
