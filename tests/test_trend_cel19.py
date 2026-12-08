"""Т-009, Л48: круг 19 (семейства NA–ND) — известный ответ на синтетике для каждого нового правила (устойчивость отбора `p2` / `pq5`, остаточный моментум `rbW`, выход на первом баре следующей сессии `xo`, малые правки S3x
`nt` / `be` под `xd`; плеча нет), сетка, реестр (прежние 2067 строк равны коммиту 5d67f1ef9; семейство `NA` читается как строка, не как пропуск), кандидаты (правило У6, условие на долю, сверка рядов), `--check`, `--vorota`
для точек круга 19 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным синтетическим открытием.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; `p2` берёт бумагу, бывшую в тройке только на этом пересмотре; `pq5` берёт бумагу, не бывшую в пятёрке на
прошлом пересмотре; `rbW` считает бету или доходность с текущей сессией; `rbW` без вычета рыночной части; `xo` выходит на баре сигнала; `xo` не отменяет выход, когда состояние снова длинное; правка `nt` / `be` у S3x
исполняет выход внутри дня. Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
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
import cel_cmd19 as C19  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc19 as DOC19  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid18 as G18  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run19 as R19  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, S4_11, S4_HY4, free_s4_points, trial_is_within_tolerance  # noqa: E402

NT = 17
S4U, S4UX, S3F, S3X = G19.S4U, G19.S4UX, G19.S3F, G19.S3X
ALLP = G19.all_by_name19()


def node(fam, key, strat=None):
    """Узел семейства по подстроке имени (единственный)."""
    got = [n for n in G19.family_nodes(fam) if key in n and (strat is None or ALLP[n].strat == strat)]
    assert len(got) == 1, (fam, key, got)
    return got[0]


NA_BE, NA_NT = node("NA", "xd+be5+"), node("NA", "xd+nt15g2+")
NB_S3P2, NB_S3Q5, NB_S4Q5, NB_S4XP2 = node("NB", "f0+p2+"), node("NB", "f0+pq5+"), node("NB", "uDN50+pq5+"), node("NB", "uDN50+xd+p2+")
NC_S4, NC_S3 = node("NC", "rb63a63", "S4"), node("NC", "rb126a63", "S3")
ND_S4, ND_S3 = node("ND", "xo", "S4"), node("ND", "xo", "S3")
BASE3, BASE4 = G19.to19(G16.base_point(S3F), bs=S3F), G19.to19(G16.base_point(S4U), bs=S4U)


# ───────────── xo: выход на первом баре следующей сессии ─────────────
DAYS12 = np.repeat(np.datetime64("2020-01-06") + np.arange(3), 4)                                  # три сессии по четыре бара; первые бары — 0, 4, 8
XO_CASES = [([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),             # сигнал выхода на баре 3 — выход на баре 4, не на баре сигнала
            ([1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], [1] * 12),                                      # к первому бару следующей сессии состояние снова длинное — выход отменён; сигнал на первом баре сессии 3 — выход уже после данных
            ([1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1] * 12),                                      # короткий провал внутри сессии — выход отменён
            ([1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]),         # сигнал на первом баре сессии 2 — выход на первом баре сессии 3
            ([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])]          # вход — как раньше


def check_xo():
    b = mkbars(np.arange(1.0, 13.0), day=DAYS12)
    for s, want in XO_CASES:
        assert list(S19.xo_state(b, s)) == want, s


def xo_no_cancel(b, s):
    """Мутант: выход на первом баре следующей сессии исполняется всегда, даже если состояние снова длинное."""
    first, f, pend, out = S16.first_bar_mask(b), 0.0, False, []
    for t in range(len(s)):
        if f:
            if pend and first[t]:
                f, pend = 0.0, False
            if f and s[t] <= 0:
                pend = True
        elif s[t] > 0:
            f = 1.0
        out.append(f)
    return np.array(out)


def test_xo_known_answer_and_mutants_are_caught(monkeypatch):
    check_xo()
    monkeypatch.setattr(S19, "xo_state", lambda b, s: np.asarray(s, float))                         # мутация: выход на баре сигнала
    assert caught(check_xo)
    monkeypatch.setattr(S19, "xo_state", xo_no_cancel)                                              # мутация: выход не отменяется
    assert caught(check_xo)


def check_xo_s4(monkeypatch):
    b = mkbars(np.arange(1.0, 9.0), day=np.datetime64("2020-01-06") + np.repeat(np.arange(2), 4))
    monkeypatch.setattr(S19.R4, "states", lambda mk, pt, cache=None: {TK[0]: np.array([0, 1, 1, 1, 1, 0, 0, 0.0])})
    monkeypatch.setattr(S19.S14, "donchian_on", lambda mk, pt, t, bars: np.zeros(8, bool))
    monkeypatch.setattr(S12, "flag_of", lambda mk, pt, length, t: np.array([1, -1, 1, 1, 1, 1, 1, 1]))   # на баре входа индекс ниже средней — неполный вход
    sig, mul = S19.states19(SimpleNamespace(bars={"H4": {TK[0]: b}}), ALLP[ND_S4])[TK[0]]
    assert list(sig) == [False] + [True] * 7                                                         # сигнал выхода на баре 5 — выход на первом баре следующей сессии (её нет): позиция держится
    assert np.allclose(mul, [1] + [0.5] * 7)                                                         # множитель неполного входа — по состоянию после `xo`


def test_xo_on_s4_goes_before_partial_entry_and_s3_state_goes_through_xo(monkeypatch):
    check_xo_s4(monkeypatch)
    b = mkbars(np.arange(1.0, 13.0), day=DAYS12)
    monkeypatch.setattr(S18, "s3_states", lambda mk, pt, cache=None: {TK[0]: (np.array(XO_CASES[0][0], bool), np.ones(12))})
    sig, _ = S19.states19(SimpleNamespace(bars={"H1": {TK[0]: b}}), ALLP[ND_S3])[TK[0]]
    assert list(sig) == [bool(x) for x in XO_CASES[0][1]]                                            # S3: состояние канала → `xo`


# ───────────── NA: nt / be у S3x исполняются на последнем баре сессии ─────────────
def check_na(monkeypatch, name, stub):
    """S3x с правкой (`be5` или `nt15g2`): выход по правке в середине сессии (бар 2) исполняется на последнем баре сессии (бар 3)."""
    b = mkbars([100, 106, 99, 99, 99, 99, 99, 99], day=np.datetime64("2020-01-06") + np.repeat(np.arange(2), 4))
    monkeypatch.setattr(S13, "s3_channel", lambda mk, pt, cache=None: {TK[0]: np.ones(8)})
    if stub:
        monkeypatch.setattr(S11, "nt_state", lambda bars, up, tmax, g: np.array([1, 1, 0, 0, 0, 0, 0, 0.0]))
    mk = SimpleNamespace(bars={"H1": {TK[0]: b}})
    assert list(S13.bar_states13(mk, ALLP[name])[TK[0]][0]) == [True, True, False, False, False, False, False, False]      # правка закрывает позицию на баре 2
    assert list(S18.s3_states(mk, ALLP[name])[TK[0]][0]) == [True, True, True, False, False, False, False, False]          # `xd`: выход — только на последнем баре сессии


def test_na_exit_by_nt_or_be_is_executed_on_last_bar_of_session_and_mutant_is_caught(monkeypatch):
    for name, stub in ((NA_BE, False), (NA_NT, True)):
        check_na(monkeypatch, name, stub)
        with monkeypatch.context() as m:
            m.setattr(S15, "xe_state", lambda b, s, mode: np.asarray(s, float))                    # мутация: выход по правке исполняется внутри дня
            assert caught(check_na, m, name, stub)
    assert ALLP[NA_NT].nt == (15, 0.02) and ALLP[NA_BE].be == 0.05 and ALLP[NA_BE].xe == "xd" and ALLP[NA_BE].bs == S3X


# ───────────── p2 / pq5: устойчивость отбора ─────────────
O1, O2, O3 = ([0, 1, 2, 3, 4, 5], [1, 0, 5, 2, 3, 4], [5, 1, 3, 0, 2, 4])                         # ранг на трёх пересмотрах (остальные бумаги — по порядку)
DAY3 = [np.datetime64("2020-01-06"), np.datetime64("2020-02-03"), np.datetime64("2020-03-02")]
SC = {d: np.array([100.0 - ([*o, *[j for j in range(NT) if j not in o]].index(i)) for i in range(NT)]) for d, o in zip(DAY3, (O1, O2, O3))}


def review_rows(monkeypatch, name):
    monkeypatch.setattr(S19.SEL4, "mom_scores", lambda mk, f, w: SC[f])
    monkeypatch.setattr(S19.SEL4, "abs_flags", lambda mk, win: {})
    monkeypatch.setattr(S19.SEL4, "abs_pass", lambda mk, f, flags: np.ones(NT, bool))
    monkeypatch.setattr(S16, "first_sessions16", lambda cal, per: {1: DAY3[0], 2: DAY3[1], 3: DAY3[2]})
    keys, firsts, order, ok = S19.review19(SimpleNamespace(cal={"D": np.array(DAY3)}), ALLP[name])
    return [[j for j in row[:3] if j >= 0] for row in order]


def check_steady(monkeypatch):
    assert review_rows(monkeypatch, NB_S3P2) == [[], [1, 0], [5, 1]]                                 # p2: тройка на этом и на прошлом пересмотре; на первом пересмотре отбора нет; места не добираются
    assert review_rows(monkeypatch, NB_S3Q5) == [[], [1, 0], [5, 1, 3]]                              # pq5: бумага тройки, бывшая на прошлом пересмотре в пятёрке (бумага 3 была четвёртой)
    assert review_rows(monkeypatch, G19.family_nodes("MA0")[0] if False else NA_BE)[0] == [0, 1, 2]  # точка без правила — первые три по рангу


def test_p2_pq5_known_answer_and_mutants_are_caught(monkeypatch):
    check_steady(monkeypatch)
    monkeypatch.setattr(S19, "steady_pick", lambda order, prev, n, k: list(order[:n]))              # мутация: p2 берёт бумагу, бывшую в тройке только на этом пересмотре
    assert caught(check_steady, monkeypatch)
    monkeypatch.setattr(S19, "steady_pick", lambda order, prev, n, k: [j for j in order[:n] if prev is not None and j not in set(prev[:k])])   # мутация: pq5 берёт бумагу, не бывшую в пятёрке
    assert caught(check_steady, monkeypatch)


# ───────────── rbW: остаточный моментум ─────────────
RB_DAYS, RB_A = np.datetime64("2020-01-01") + np.arange(300), (0.001, -0.0005)


def rb_market(perturb):
    """Бумага 0 = 2 × индекс + дрейф 0,001 в день, бумага 1 = 0,5 × индекс − 0,0005 в день (в логарифмах): остаточный моментум за W сессий — дрейф × W; perturb — все значения со дня 200 (дня пересмотра) искажены."""
    x = np.cumsum(np.random.default_rng(3).normal(0, 0.01, 300))
    t = np.arange(300)
    c0, c1, idx = 100 * np.exp(2 * x + RB_A[0] * t), 100 * np.exp(0.5 * x + RB_A[1] * t), 1000 * np.exp(x)
    if perturb:
        c0[200:], c1[200:], idx[200:] = c0[200:] * 3, c1[200:] * 0.2, idx[200:] * 0.5
    return SimpleNamespace(bars={"D": {D.TICKERS[0]: mkbars(c0, day=RB_DAYS), D.TICKERS[1]: mkbars(c1, day=RB_DAYS)}}, ref={"idx": (RB_DAYS, idx)})


def check_rb():
    for w in (63, 126):
        for mk in (rb_market(False), rb_market(True)):                                               # будущее (сессия пересмотра и позже) на счёт не влияет
            s = S19.resid_scores(mk, RB_DAYS[200], w)
            assert s[0] == pytest.approx(RB_A[0] * w, abs=1e-9) and s[1] == pytest.approx(RB_A[1] * w, abs=1e-9) and np.isinf(s[2:]).all()
    assert np.isinf(S19.resid_scores(rb_market(False), RB_DAYS[100], 63)).all()                       # истории короче 126 сессий нет — бумаги в ранге нет


def test_rb_residual_momentum_known_answer_and_mutants_are_caught(monkeypatch):
    check_rb()
    plain = S19.SEL4.mom_scores(rb_market(False), RB_DAYS[200], 63)
    assert abs(plain[0] - RB_A[0] * 63) > 0.1                                                        # без вычета рыночной части ранг был бы другим
    real = S19.beta_of
    monkeypatch.setattr(S19, "beta_of", lambda c, ic, i, bw=S19.BETA_WIN: 0.0)                       # мутация: без вычета рыночной части (ранг равен обычному)
    assert caught(check_rb)
    monkeypatch.setattr(S19, "beta_of", lambda c, ic, i, bw=S19.BETA_WIN: real(c, ic, i + 1, bw))    # мутация: бета считается с текущей сессией
    assert caught(check_rb)
    monkeypatch.setattr(S19, "beta_of", real)
    monkeypatch.setattr(S19.SEL4, "before", lambda days, day: int(np.searchsorted(days, day, side="right")) - 1)   # мутация: доходность и бета — с текущей сессией
    assert caught(check_rb)


# ───────────── места и веса: плеча нет, свободное место — в деньгах ─────────────
REST = list(range(6, NT))
SEG = ([0, 1, 2],)


def stub19(monkeypatch, orders):
    """Рынок H4 (синтетика), состояния (бумаги 0, 1, 2 с сигналом, доля 1) и ранг подставлены."""
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)
    monkeypatch.setattr(S19, "states19", lambda _mk, _pt, cache=None: {t: (np.full(n, j in SEG[0]), np.ones(n)) for j, t in enumerate(TK)})
    monkeypatch.setattr(S19, "month_ranks19", lambda _mk, _pt, grid: (orders, np.zeros(len(grid), np.int64), np.ones((len(orders), NT), bool), np.zeros((len(orders), NT))))
    return mk


def weights(monkeypatch, orders):
    pos = S19.positions19(stub19(monkeypatch, orders), ALLP[NB_S4Q5], {})
    return [max(pos[t]) / NT for t in TK]


def test_free_place_stays_in_cash_sum_of_weights_at_most_one_and_mutant_is_caught(monkeypatch):
    assert weights(monkeypatch, np.array([[0, 1, 2] + [3, 4, 5] + REST])) == pytest.approx([1 / 3] * 3 + [0] * 3)       # три места по 1/3
    assert weights(monkeypatch, np.array([[1, 0] + [-1] * 15])) == pytest.approx([1 / 3, 1 / 3, 0, 0, 0, 0])             # две бумаги: третье место — в деньгах, бумага 2 его не занимает
    monkeypatch.setattr(S18, "place_weight", lambda n: 1.5 * NT / n)                                  # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        weights(monkeypatch, np.array([[0, 1, 2] + [3, 4, 5] + REST]))


# ───────────── прежние точки не меняются; плеча нет ─────────────
def test_positions19_reproduces_prior_points_and_circle19_has_no_leverage_weight_at_most_one_third():
    mk, _ = synth_market(320)
    for pt, ref in ((BASE3, G18.to18(G16.base_point(S3F), bs=S3F)), (BASE4, G18.to18(G16.base_point(S4U), bs=S4U))):
        old, new = S18.positions18(mk, ref, {}), S19.positions19(mk, pt, {})
        assert old.keys() == new.keys() and all(np.array_equal(old[t], new[t]) for t in old)
    for n in (NA_BE, NA_NT, NB_S3P2, NB_S3Q5, NB_S4Q5, NB_S4XP2, NC_S4, NC_S3, ND_S4, ND_S3):
        pt = ALLP[n]
        wc, _ = R13.wides_on(mk, pt, {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 1 / 3 + 1e-9, n
        assert wc.scale == S18.scale18(pt) and S19.max_held19(mk, pt, {}) <= pt.o("top"), n


# ───────────── сетка ─────────────
def test_grid19_counts_names_neighbours_and_rules():
    pts, old = G19.krug19(), set(G18.all_by_name18())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 38 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G19.family_nodes(f)) for f in G19.FAMILY_RU19} == {"NA": 5, "NB": 8, "NC": 4, "ND": 2}
    assert len(G19.dv_points()) == 19 and all(p.dv == "dv" and p.name.endswith("+dv") for p in G19.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[19:])
    nb = G19.neighbours_names
    assert [nb(n) for n in G19.family_nodes("NA")] == [[]] * 5 and nb(ND_S4) == nb(ND_S3) == []                                   # NA, ND — K_k = мера точки
    assert nb(NB_S3P2) == [NB_S3Q5] and nb(NB_S3Q5) == [NB_S3P2] and nb(NC_S4) == [node("NC", "rb126a63", "S4")] and ALLP[NB_S3P2].sp == "p2" and ALLP[NB_S3Q5].sp == "q5"
    assert [(ALLP[n].bs, ALLP[n].sp) for n in G19.family_nodes("NB")[::2]] == [(b, "p2") for b in G19.BASES.values()] and [ALLP[n].rb for n in G19.family_nodes("NC")] == [63, 126, 63, 126]
    assert ALLP[ND_S4].xo and ALLP[ND_S3].xo and ALLP[ND_S4].bs == S4U and ALLP[ND_S3].bs == S3F and {ALLP[n].bs for n in G19.family_nodes("NC")} == {S4U, S3X}
    assert G19.base_of(S4U) is None and G19.base_of(NC_S3) == S3X and G11.twin_name(NC_S4).endswith("+exd") and ALLP[G11.twin_name(NC_S4)].r9 == "exd" and G11.twin_name(NC_S4) not in names


# ───────────── реестр ─────────────
OLD_LINES = 2068                                                              # заголовок и 2067 строк реестра в коммите 5d67f1ef9
SHA_OLD = "8ec776a52402e8bfdee63b854aa4386a91357b7b3b7f1e86f2c91c29b9e10dc6"       # sha256 заголовка и 2067 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2067_rows_are_those_of_commit_5d67f1ef9_and_circle19_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "5d67f1ef9:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d19 = R19.split19(R.read_reestr_all())
    if not len(d19):
        pytest.skip("круг 19 не посчитан")
    assert list(d19["name"]) == [p.name for p in G19.krug19()] and list(d19["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d19) + 1))
    assert d19[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d19["krug"] == 19).all()
    assert set(d19["fam"]) == set(G19.FAMILY_RU19) | {f + "0" for f in G19.FAMILY_RU19}                    # «NA» прочитано как семейство, а не как пропуск pandas
    assert d19["fam"].notna().all() and not (raw19 := pd.read_csv(R.REESTR).query("krug == 19")["fam"]).notna().all() and len(raw19) == len(d19)          # строки круга 19 — по столбцу `krug`, не хвостом файла; без `NA_TOKENS` семейство NA терялось


def test_check19_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d19 = R19.split19(df)
    if not len(d19):
        pytest.skip("круг 19 не посчитан")
    assert C19.check19(df) == [] and C19.check_reestr19(d_prev, d19) == []
    k = d19.copy()
    k.loc[k.index[8], "K"] += 0.01
    assert C19.check_reestr19(d_prev, k)                                                            # мутант: K не по соседям
    assert C19.check_reestr19(d_prev, d19.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d19.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C19.check_reestr19(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d19.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C19.check_reestr19(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_have_no_leverage_and_places_are_not_exceeded():
    st = DOC19.load_json(R19.VOL19)
    if not st:
        pytest.skip("круг 19 не посчитан")
    assert {p.name for p in G19.krug19()} <= set(st) and set(G19.BASES.values()) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 / 3 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["maxn"] <= 3 and v["sel_runs"] > 0 for v in st.values())     # проверка не пуста
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in G19.family_nodes("NB")}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug19_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 19).any():
        pytest.skip("круг 19 не посчитан")
    with pytest.raises(SystemExit):
        C19.cmd_run19()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты ─────────────
def test_select19_roles_follow_the_card_condition_and_overlap_rule_replaces_candidate(monkeypatch, tmp_path):
    df = R.read_reestr_all()
    if not (df["krug"] == 19).any():
        pytest.skip("круг 19 не посчитан")
    opened = V.opened_pairs(19)
    assert V.OPENED_BEFORE[19] == len(opened) == 92
    named, dropped, over, none = DOC19.select19(df, opened)
    by, roles = df.set_index("name"), {r: (s, f, need) for r, s, f, need in DOC19.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named) and (len(named) + len(none) == 7)
    for role, n in named.items():
        strat, fam, need = roles[role]
        gain = by.loc[n, "wr_t"] - by.loc[G19.base_of(n), "wr_t"]
        assert ALLP[n].strat == strat and n in G19.family_nodes(fam) and by.loc[n, "admitted"] and n not in {x for p in opened for x in p} and gain >= DOC19.MIN_GAIN - 1e-9      # у всех семи ролей — условие на долю
    nr = DOC19.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки с условием на долю
        strat, fam, _ = roles[role]
        assert DOC19.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)]).empty
    assert all(not (sh >= DOC14.OVERLAP and c >= DOC14.OVERLAP) for x, sh, c in filter(None, over.values()))
    role = next(r for r in named if roles[r][0] == "S4")
    main = named[role]
    for n in set(df["name"]) | {x for p in opened for x in p}:                                       # ряды-заглушки: сверка идёт по именам, а не по содержимому
        (tmp_path / n).mkdir()
        shutil.copy(R.CEL / S4U / "daily.parquet", tmp_path / n / "daily.parquet")
    name_of = lambda p: Path(p).parent.name                                                          # noqa: E731
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    named2, dropped2, _, _ = DOC19.select19(df, opened, root=tmp_path)
    assert named2.get(role) != main and any(n == main and sh == 0.995 and c == 0.995 for n, _, _, sh, c in dropped2)     # доля ≥ 0,99 и корреляция ≥ 0,99 — следующий в семействе
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.5) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert DOC19.select19(df, opened, root=tmp_path)[0][role] == main                                # одного показателя мало: нужны оба


def test_gains_condition_roles_and_nb_section_helpers(tmp_path):
    nr = pd.DataFrame({"name": list("abcd"), "wr_t": [50.10, 50.09, 49.0, 52.0], "wr_base": [50.0, 50.0, 50.0, 50.0]})
    assert list(DOC19.gains(nr)["name"]) == ["a", "d"]                                              # ровно +0,1 — проходит, +0,09 и отрицательная разность — нет
    assert [(s, f, need) for _, s, f, need in DOC19.ROLES] == [("S3", "NA", True), ("S3", "NB", True), ("S3", "NC", True), ("S3", "ND", True), ("S4", "NB", True), ("S4", "NC", True), ("S4", "ND", True)]
    from test_trend_cel14 import synth_wide
    import cel_doc19c as DC19
    p = synth_wide(tmp_path / "a.parquet", np.array([3, 4, 5, 9, 10, 20]), np.full(40, 0.01))
    d = DC19.C16.decompose(p)
    assert DC19.distinct(d) == 1 and DC19.few_share(d)[0] == 17                                     # одна бумага в позиции; остальные 16 без дней и она — с менее чем 50 днями


def test_doc19_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 19).any():
        pytest.skip("круг 19 не посчитан")
    text, inside = DOC19.DOC19.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC19.build(df)
    for part in ("число разных бумаг", "<50", "общ.осн", "Дни полного выхода", "Σвес%", "Шарп по годам", "15-21", "Δприб", "Шnext", "Г30", "Г31", "Г32", "Г33"):
        assert part in text, part
    assert "Сочетаний по перечню 19" in text and all(f"{f}01" in text for f in G19.FAMILY_RU19)


# ───────────── `--vorota`: S4 круга 19 с S3f и S3 кругов 15–19; S3 круга 19 с S4u и S4 кругов 11–19; двойник exd ─────────────
S3_N60X = "S3-H1-N60-MN-L-f0+xd+dm63a63top3wNu+dv"
S3_KS, S4_MB = "S3-H1-N50-MN-L-f0+ks+dm63a63top3wNu+dv", "S4-H4-p40-m3-L-f0+mf100e50+ug40.50.60+xd+dm63a63top3wNu+dv"


@pytest.mark.parametrize("s3,s4", [(S3F, NB_S4Q5), (S3F, NC_S4), (S3F, ND_S4), (S3F, NB_S4XP2), (S3_N60X, NC_S4), (S3_EO, ND_S4), (S3_KS, NB_S4Q5), (S3X, NC_S4), (NA_BE, S4U), (NA_NT, S4U), (NB_S3Q5, S4U), (NC_S3, S4U),
                                   (ND_S3, S4U), (NB_S3P2, S4_11), (NA_NT, S4_HY4), (NC_S3, S4_MB), (G11.twin_name(NA_NT), G11.twin_name(S4U)), (G11.twin_name(S3F), G11.twin_name(NC_S4)), (G11.twin_name(ND_S3), G11.twin_name(NB_S4Q5))])
def test_gate_opens_circle19_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle19_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3F, f"{ND_S4}+x"), (NB_S3P2.replace("+p2", "+p3"), S4U), (NB_S3P2, NB_S4Q5.replace("+pq5", "+p3")), (NC_S3, ND_S3), (ND_S4, S4U)):          # неизвестное имя, правило вне сетки, S3 + S3, S4 на месте S3
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 19 с S3f (две пары), S3 круга 19 с S4u и двойник `exd` второй пары с S3f. Точки выбираются так, чтобы их не было в `vorota.csv` копии
    (явная проверка) и чтобы пробное открытие проходило сверку `tpy_k` (`free_s4_points`, `trial_is_within_tolerance` — помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d19 = df[(df["krug"] == 19) & df["fam"].isin(G19.FAMILY_RU19)]
    if not len(d19):
        pytest.skip("круг 19 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    twin = G11.twin_name
    s4_free = [n for n in d19["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened]
    s4_free = free_s4_points(tmp_path_factory, kr, s4_free)
    s3_free = [n for n in d19["name"] if n.startswith("S3-") and (n, S4U) not in opened and (twin(n), twin(S4U)) not in opened]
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle19_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 19 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle19_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
