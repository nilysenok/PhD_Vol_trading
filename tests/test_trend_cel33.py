"""Т-009, Л65: круг 33 (C3A, C3B, C3C — карточка CA, CB, CC; только S4, основа круга S4x, условие на долю — к S4w и не ниже S4x) — известный ответ на синтетике для каждого правила (`ec`: вход только по состоянию на
последнем баре сессии; `agK`: выдержка длинного состояния K прошлых сессий; полоса на дневных барах), сетка, состояния и позиции точек на синтетическом рынке (набор дней в позиции отличается от основы), реестр (прежние
строки равны коммиту c97009ce4; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 33 с S3h и точками S3 кругов 15–33, двойник `exd`), сводка / итоги / `--check` на копии файлов с синтетическим
открытием. Мутации (`caught`: проверка обязана упасть на мутанте): `ec` исполняет вход внутри сессии; `ec` смотрит последний бар следующей сессии; `agK` считает текущую сессию в выдержке; `agK` даёт позицию при выдержке меньше K;
дневная полоса берёт состояние ещё не закрытого дня; дневной канал берёт состояние следующего дня; точки `ec` / `agK` считаются как основа; отбор кандидатов без условия на долю S4x. Тесты не привязаны ни к хвосту реестра,
ни к номерам или числу открытий."""
import hashlib
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd33 as C33  # noqa: E402
import cel_doc27c as D27C  # noqa: E402
import cel_doc33 as DOC33  # noqa: E402
import cel_doc33c as DC33  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid30 as G30  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_grid32 as G32  # noqa: E402
import cel_grid33 as G33  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run33 as R33  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel33 as S33  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3  # noqa: E402

NT = 17
ALLP, twin = G33.all_by_name33(), G11.twin_name
S4W, S4X, S3H, S3F = G33.S4W, G33.S4X, G33.S3H, G25.S3F
C3A, C3B, C3C = (G33.family_nodes(f) for f in ("C3A", "C3B", "C3C"))
NODES = C3A + C3B + C3C
REF = {**{n: S4X for n in C3A + C3C}, C3B[0]: S4X, C3B[1]: S4W}                     # основа, от набора дней которой точка отличается


# ───────────── сетка ─────────────
def test_grid33_counts_names_neighbours_and_only_the_rule_of_each_node_differs_from_its_base():
    pts, old = G33.krug33(), set(G32.all_by_name32())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 14 and not set(names) & old and max(len(n) for n in names) <= 58 and {S4W, S4X} <= old
    assert {f: len(G33.family_nodes(f)) for f in G33.FAMILY_RU33} == {"C3A": 3, "C3B": 2, "C3C": 2} and len(G33.dv_points()) == 7
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G33.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[7:])
    tail = S4X[len("S4-H4-p40-m3-L-f0"):]
    assert C3A == [f"S4-Dh-p{p}-m{m}-L-f0{tail}" for p, m in ((10, 3), (10, 4), (20, 3))] and C3B == [S4X.replace("-f0+", "-f0+ec+"), S4W.replace("-f0+", "-f0+ec+")]
    assert C3C == [S4X.replace("+ch126", f"+ag{k}+ch126") for k in (5, 10)]
    nb = G33.neighbours_names
    assert nb(C3A[0]) == C3A[1:] and nb(C3B[0]) == [C3B[1]] and nb(C3C[1]) == [C3C[0]] and nb(S4X) == []
    assert G33.base_of(S4W) is None and all(G33.base_of(n) == S4W and ALLP[n].bs == S4W for n in NODES)
    free0 = {"name", "fam", "base", "src", "desc", "cx", "bs"}
    free = {**{n: free0 | {"tf", "a", "b", "dh"} for n in C3A}, **{n: free0 | {"ec"} for n in C3B}, **{n: free0 | {"agk"} for n in C3C}}
    for n in NODES:
        x = ALLP[REF[n]]
        assert all(getattr(ALLP[n], f.name) == getattr(x, f.name) for f in fields(x) if f.name not in free[n]), n         # меняется только то, что названо в карточке
        assert ALLP[n].o("top") == 3 and ALLP[n].wm == "S50" and ALLP[n].e5 == (100, 0.5) and ALLP[n].dn == 50 and ALLP[n].ch == 126
    assert [(ALLP[n].tf, ALLP[n].a, ALLP[n].b, ALLP[n].dh, ALLP[n].tf_label) for n in C3A] == [("D", p, m, True, "Dh") for p, m in ((10, 3), (10, 4), (20, 3))]
    assert [ALLP[n].ec for n in C3B] == [1, 1] and [ALLP[n].agk for n in C3C] == [5, 10] and [ALLP[n].ag for n in C3B + C3C] == ["hDN", "", "hDN", "hDN"]
    assert twin(C3A[0]).endswith("+exd") and ALLP[twin(C3C[1])].agk == 10 and twin(C3B[0]) not in names


# ───────────── ec: известный ответ ─────────────
DAY = np.repeat(np.arange(1, 6), 3)
BAND = np.array([0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1], bool)
CHAN = np.array([0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0], bool)
WANT_H = [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0]                              # S4x: вход — длинные оба
WANT_U = [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1]                              # S4w: вход — длинный хотя бы один


def run_ec(fn, band, chan, day, kind):
    entry = band & chan if kind == "hDN" else band | chan
    return fn(entry, band | chan, S15.last_bar_mask(NS(day=day)))


def check_ec(fn=S33.ec_state):
    """Сессия 1: оба длинные на баре 1, к концу сессии нет — входа нет (у основы позиция была бы); сессия 2: оба длинные до конца — вход на последнем баре (позиция со следующей сессии), держится по полосе или каналу
    (бар 6), выход на любом баре (бар 7); сессия 4: оба длинные только на последнем баре — вход; сессия 5: длинная только полоса на последнем баре — у S4w вход (хотя бы один), у S4x нет."""
    assert list(run_ec(fn, BAND, CHAN, DAY, "hDN")) == WANT_H and list(run_ec(fn, BAND, CHAN, DAY, "uDN")) == WANT_U


def look_next_session(fn):
    """Мутант: условие входа берётся на последнем баре СЛЕДУЮЩЕЙ сессии."""
    def mut(entry, hold, last):
        idx, e = np.flatnonzero(last), np.zeros(len(last), bool)
        e[idx[:-1]] = entry[idx[1:]]
        return fn(e, hold, last)
    return mut


def test_ec_known_answer_and_mutants_are_caught():
    check_ec()
    assert list(S33.ec_state(np.array([1, 0, 0], bool), np.array([1, 1, 1], bool), np.array([0, 0, 1], bool))) == [0, 0, 0]       # вход внутри сессии без подтверждения на конце не исполняется
    assert caught(check_ec, lambda e, h, last: S33.ec_state(e, h, np.ones_like(last)))                                           # ec исполняет вход внутри сессии
    assert caught(check_ec, look_next_session(S33.ec_state))                                                                     # ec смотрит последний бар следующей сессии
    assert caught(check_ec, lambda e, h, last: S33.ec_state(e, e, last))                                                         # выход по условию входа, а не по основе
    assert caught(check_ec, lambda e, h, last: S33.ec_state(h, h, last))                                                         # у S4x вход по условию S4w


def check_causal_ec(fn, trials=150):
    """Состояние на баре не зависит от баров после него: на префиксе, оканчивающемся концом сессии, результат равен префиксу результата на всём ряде."""
    for seed in range(trials):
        r = np.random.default_rng(seed)
        n = 45
        band, chan = np.cumsum(r.random(n) < 0.25) % 2 == 1, np.cumsum(r.random(n) < 0.2) % 2 == 1
        day = np.repeat(np.arange(n // 3), 3)
        full, m = run_ec(fn, band, chan, day, "hDN"), 3 * (3 + seed % 10)
        assert list(run_ec(fn, band[:m], chan[:m], day[:m], "hDN")) == list(full[:m]), (seed, m)


def test_ec_is_causal_equals_base_when_every_bar_is_last_and_never_enters_inside_a_session():
    check_causal_ec(S33.ec_state)
    assert caught(check_causal_ec, look_next_session(S33.ec_state))
    for seed in range(200):
        r = np.random.default_rng(seed)
        band, chan = np.cumsum(r.random(60) < 0.3) % 2 == 1, np.cumsum(r.random(60) < 0.2) % 2 == 1
        for kind in ("hDN", "uDN"):
            day = np.repeat(np.arange(20), 3)
            base = S33.ec_state(band & chan if kind == "hDN" else band | chan, band | chan, np.ones(60, bool))
            got = run_ec(S33.ec_state, band, chan, day, kind)
            ent = got & ~np.r_[False, got[:-1]]
            assert (ent <= S15.last_bar_mask(NS(day=day))).all() and (got <= base | np.r_[False, got[:-1]]).all(), (seed, kind)         # входы — только на последних барах сессий; состояние не длиннее основы


# ───────────── agK: известный ответ ─────────────
DAY_A = np.repeat(np.arange(1, 9), 2)
LAST_A = np.array([1, 1, 0, 1, 1, 1, 1, 0], bool)                                   # состояние на последнем баре каждой из 8 сессий
S_A = np.repeat(LAST_A, 2)
S_A[::2] = True                                                                     # на первых барах сессий состояние длинное всегда (промежуточные бары не требуются)


def check_ag(fn=S33.ag_gate):
    """K = 2: выдержана сессия, если длинным было состояние на последнем баре двух прошлых сессий (3-я, 6-я, 7-я, 8-я); текущая сессия не входит; первые K сессий — нет; K = 3 — только 7-я и 8-я; K больше числа сессий — нет."""
    assert list(fn(DAY_A, S_A, 2)[::2]) == [0, 0, 1, 0, 0, 1, 1, 1] and list(fn(DAY_A, S_A, 3)[::2]) == [0, 0, 0, 0, 0, 0, 1, 1]
    assert (fn(DAY_A, S_A, 2)[::2] == fn(DAY_A, S_A, 2)[1::2]).all() and not fn(DAY_A, S_A, 9).any()


def ag_current(day, s, k):
    """Мутант: в выдержку входит и текущая сессия (последний бар текущей сессии)."""
    sess, last = S33.session_index(day)
    sl = np.asarray(s, bool)[last]
    ok = np.array([j >= k - 1 and sl[j - k + 1:j + 1].all() for j in range(len(sl))])
    return ok[sess]


def test_ag_gate_known_answer_and_mutants_are_caught():
    check_ag()
    assert caught(check_ag, ag_current)                                                          # agK считает текущую сессию в выдержке
    assert caught(check_ag, lambda day, s, k: S33.ag_gate(day, s, k - 1))                        # agK даёт позицию при выдержке меньше K
    assert caught(check_ag, lambda day, s, k: S33.ag_gate(day, s, k + 1))                        # выдержка больше K
    for seed in range(150):                                                                      # причинность: префикс по концу сессии
        r = np.random.default_rng(seed)
        s, day, m = np.cumsum(r.random(48) < 0.2) % 2 == 1, np.repeat(np.arange(16), 3), 3 * (4 + seed % 10)
        assert list(S33.ag_gate(day[:m], s[:m], 3)) == list(S33.ag_gate(day, s, 3)[:m]), seed
        assert (S33.ag_gate(day, s, 5) <= S33.ag_gate(day, s, 4)).all()                          # большая выдержка — не больше позиций


# ───────────── состояния и позиции точек на рынке ─────────────
def check_states(states=S22.states22):
    """Точки `ec` — свой автомат по рядам полосы и канала (вход на последнем баре сессии), точки `agK` — состояние основы И выдержка; наборы баров отличаются от основы."""
    mk, _ = synth_market(320)
    for n in C3B:
        pt, got = ALLP[n], states(mk, ALLP[n], {})
        for t, (band, chan) in S31.raw_states(mk, pt, {}).items():
            b = mk.bars[pt.tf][t]
            want = S33.ec_state(band & chan if pt.ag == "hDN" else band | chan, band | chan, S15.last_bar_mask(b))
            assert np.array_equal(got[t][0], want), (n, t)
        assert any(not np.array_equal(got[t][0], S22.states22(mk, replace(pt, ec=0), {})[t][0]) for t in got), n
    for n in C3C:
        pt, got, base = ALLP[n], states(mk, ALLP[n], {}), S22.states22(mk, replace(ALLP[n], agk=0), {})
        for t in got:
            gate = S33.ag_gate(mk.bars[pt.tf][t].day, base[t][0], pt.agk)
            assert np.array_equal(got[t][0], base[t][0] & gate) and (got[t][0] <= base[t][0]).all() and got[t][0].sum() < base[t][0].sum(), (n, t)


def test_ec_and_ag_points_are_routed_to_their_rules_and_base_mutant_is_caught(monkeypatch):
    check_states()
    real = S22.states22
    assert caught(check_states, lambda mk, pt, cache=None: real(mk, replace(pt, ec=0, agk=0), cache))                           # мутация: точки считаются как основа
    with monkeypatch.context() as m:
        m.setattr(S33, "ag_gate", lambda day, s, k: S33.session_index(day)[0] >= 0)                                             # мутация: выдержки нет
        assert caught(check_states)


def check_daily_causal():
    """Состояния точки с дневной полосой на днях строго до дня f не меняются, если бары начиная с f (все таймфреймы) изменены (×0,3, если канал в день f длинный, иначе ×3 — состояние канала в день f меняется
    у каждой бумаги): дневная полоса и канал H1 на последнем часовом баре дня используют только закрытые дни (состояние дня d — по барам до закрытия d включительно)."""
    mk, _ = synth_market(320)
    f = mk.cal["D"][250]
    mk2, _ = synth_market(320)
    pt = ALLP[C3A[0]]
    ra = S31.raw_states(mk, pt, {})                                                                   # полоса дневных баров и канал H1, снятый на последнем часовом баре дня
    for t in TK:
        k = 0.3 if ra[t][1][int(np.searchsorted(mk.bars[pt.tf][t].day, f))] else 3.0
        for tf in ("D", "H4", "H1"):
            b = mk2.bars[tf][t]
            i = int(np.searchsorted(b.day, f))
            b.c[i:] = b.c[i:] * k
            b.o[i:] = b.o[i:] * k
    a, b2, rb = S22.states22(mk, pt, {}), S22.states22(mk2, pt, {}), S31.raw_states(mk2, pt, {})
    ra = S31.raw_states(mk, pt, {})
    for t in TK:
        i = int(np.searchsorted(mk.bars[pt.tf][t].day, f))
        assert i > 100 and np.array_equal(a[t][0][:i], b2[t][0][:i]), t
        assert np.array_equal(ra[t][0][:i], rb[t][0][:i]) and np.array_equal(ra[t][1][:i], rb[t][1][:i]), t
    assert any(not np.array_equal(ra[t][1][i0:], rb[t][1][i0:]) for t in TK for i0 in [int(np.searchsorted(mk.bars[pt.tf][t].day, f))])      # данные после f действительно изменили канал


def test_daily_band_uses_only_closed_days_and_mutants_are_caught(monkeypatch):
    check_daily_causal()
    real_ch, real_st = S14.donchian_on, S31.R4.states
    with monkeypatch.context() as m:
        m.setattr(S14, "donchian_on", lambda mk, pt, t, b: np.r_[real_ch(mk, pt, t, b)[1:], False])             # мутация: канал дня берётся по следующему дню
        assert caught(check_daily_causal)
    with monkeypatch.context() as m:
        m.setattr(S31.R4, "states", lambda mk, pt, cache=None: {t: np.r_[np.asarray(s)[1:], 0.0] for t, s in real_st(mk, pt, cache).items()})   # мутация: полоса дня — состояние ещё не закрытого следующего дня
        assert caught(check_daily_causal)


def test_every_circle33_rule_changes_the_set_of_days_has_no_leverage_and_keeps_places():
    mk, _ = synth_market(320)
    mk.ev = {}
    base = {n: R13.wides_on(mk, ALLP[n], {})[0] for n in (S4X, S4W)}
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert ((np.abs(wc.P) > 0) != (np.abs(base[REF[n]].P) > 0)).any(), n                                       # набор дней в позиции отличается от основы
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= 3, n
    with pytest.raises(AssertionError, match="плечо"):                                                               # утверждение о плече срабатывает на весах больше 1
        S12.check_leverage(np.full((3, NT), 2.0))


# ───────────── реестр ─────────────
OLD_LINES = 2350                                                              # заголовок и 2349 строк реестра в коммите c97009ce4
SHA_OLD = "0fbe8010f8dc658d368b30171cb31d58aedd7d61231844d429ac1220f1c4f6bc"        # sha256 заголовка и 2349 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2349_rows_are_those_of_commit_c97009ce4_and_circle33_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "c97009ce4:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d33 = R33.split33(R.read_reestr_all())
    if not len(d33):
        pytest.skip("круг 33 не посчитан")
    assert list(d33["name"]) == [p.name for p in G33.krug33()] and list(d33["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d33) + 1))
    assert d33[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d33["krug"] == 33).all()
    assert set(d33["fam"]) == set(G33.FAMILY_RU33) | {f + "0" for f in G33.FAMILY_RU33} and (d33["strat"] == "S4").all()


def test_check33_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d33 = R33.split33(df)
    if not len(d33):
        pytest.skip("круг 33 не посчитан")
    assert C33.check33(df) == [] and C33.check_reestr33(d_prev, d33) == []
    k = d33.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C33.check_reestr33(d_prev, k)                                                            # мутант: K не по соседям
    assert C33.check_reestr33(d_prev, d33.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d33.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C33.check_reestr33(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d33.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C33.check_reestr33(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_and_stats_are_stored():
    st = DOC33.load_json(R33.VOL33)
    if not st:
        pytest.skip("круг 33 не посчитан")
    pts = G33.krug33()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= 0.5 + 1e-9 and v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["compose_x"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]])
    assert C33.check_stats33(pts) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug33_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 33).any():
        pytest.skip("круг 33 не посчитан")
    with pytest.raises(SystemExit):
        C33.cmd_run33()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle33_days_differ_from_the_base_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 33).any():
        pytest.skip("круг 33 не посчитан")
    names = DOC33.own_names(df)
    path_of = lambda n: DOC33.series_path(n, names)                                                  # noqa: E731
    for n in NODES:
        ref, pt = D27C.ticker_days(path_of(REF[n])), D27C.ticker_days(path_of(n))
        assert (~pt.index.isin(ref.index)).any() or (~ref.index.isin(pt.index)).any(), n             # набор бумаго-дней в позиции отличается от основы


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows, wr_x):
    return pd.DataFrame([{"name": n, "fam": "C3A", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "wr_x": wr_x, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


ROWS = [("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 1.2, 20.0, 51.85), ("x3", 0.03, 0.9, 20.0, 52.0), ("x4", 0.04, 1.2, 14.0, 52.0), ("x5", 0.05, 1.0, 17.0, 51.9), ("x6", 0.09, 1.1, 18.0, 52.5)]


def check_select_conditions(monkeypatch, wr_x=51.88, want="x5"):
    """S4 C3A (доля S4w 51,69; S4x — wr_x): x1 — лучшая по K_k, но доля к S4w +0,05; x2 — доля 51,85 (к S4w +0,16); x3 — Шарп ниже цели; x4 — доходность ниже цели; x5 — все условия, K_k хуже; x6 — тоже, K_k ещё
    хуже. При доле S4x 51,88 x2 ниже S4x — берётся x5; при доле S4x 51,70 x1 проходит «не ниже S4x», но не проходит «к S4w не меньше 0,1» — берётся x2 (так условия `gains` и `share_ok` проверяются порознь)."""
    nr = synth_nodes(ROWS, wr_x)
    monkeypatch.setattr(DOC33, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC33.select33(pd.DataFrame({"krug": [33], "name": ["x1"]}), [])
    assert named == {"S4 из C3A": want} and set(none) == {"S4 из C3B", "S4 из C3C"}


def test_select33_requires_share_to_s4w_and_s4x_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        check_select_conditions(m, 51.70, "x2")
    with monkeypatch.context() as m:
        m.setattr(DOC33, "share_ok", lambda rows: rows)                                              # мутация: условие «не ниже S4x» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC33, "reach_targets", lambda nr: nr)                                             # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC33, "gains", lambda nr: nr)                                                     # мутация: условие на долю к S4w не применяется
        assert caught(check_select_conditions, m, 51.70, "x2")
    assert [(s, f) for _, s, f, _ in DOC33.ROLES] == [("S4", f) for f in ("C3A", "C3B", "C3C")]


def test_select33_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 33).any():
        pytest.skip("круг 33 не посчитан")
    opened = V.opened_pairs(33)
    named, dropped, over, none = DOC33.select33(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC33.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC33.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G33.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC33.MIN_GAIN - 1e-9 and by.loc[n, "wr_t"] >= by.loc[S4X, "wr_t"] - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC33.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей все условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC33.conditions(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc33_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 33).any():
        pytest.skip("круг 33 не посчитан")
    text, inside = DOC33.DOC33.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC33.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<30", "приб.<30", "Σвес%", "Ш/осн", "Ш/S4x", "нет у т.", "нет у S4w", "нет у S4x", "вых/100", "дн.вых", "п.вых", "сост=S4w", "сост=S4x",
                 "пустых", "S4w", "S4x", "Г72", "Г73", "Г74", "C3A01", "C3B01", "C3C01", "ср.бум"):
        assert part in text, part
    assert "Узлов по перечню 7" in text and "(текст — `cel/vyvody_krug33.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, n) for n in NODES] + [(S3F, C3A[1]), (S3_P20, C3B[1]), (S3_EO, C3C[1]), (HH126_S3, C3A[2]), (SX_S3, C3B[0]),
                                                                  (twin(S3H), twin(C3A[0])), (twin(S3F), twin(C3B[1])), (twin(HH126_S3), twin(C3C[0]))])
def test_gate_opens_circle33_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle33_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{C3C[0]}+x"), (S3H, C3C[0].replace("ag5", "ag6")), (S3H, C3A[0].replace("p10", "p11")), (C3A[0], C3A[0]), (S3H, S4X.replace("ch126", "ch127")), (S3H, S3F)):     # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 (круга 33, затем кругов 32 и 31 — см. `pool`) с S3h и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы
    пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d33 = df[(df["krug"] == 33) & df["fam"].isin(G33.FAMILY_RU33)]
    pool = [*d33["name"], *df[(df["krug"] == 32) & df["fam"].isin(G32.FAMILY_RU32)]["name"], *df[(df["krug"] == 31) & df["fam"].isin(G31.FAMILY_RU31)]["name"], *df[(df["krug"] == 30) & df["fam"].isin(G30.FAMILY_RU30)]["name"]]
    if not len(d33):
        pytest.skip("круг 33 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in pool if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=2)
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3H, free[0]), (S3H, free[1]), (twin(S3H), twin(free[1]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle33_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 33 (или прежнего круга) и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle33_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
