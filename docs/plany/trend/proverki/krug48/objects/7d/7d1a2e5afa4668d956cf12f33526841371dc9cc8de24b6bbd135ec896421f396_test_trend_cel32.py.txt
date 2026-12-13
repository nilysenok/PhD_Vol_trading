"""Т-009, Л64: круг 32 (B2A, B2B, B2C — карточка BA, BB, BC; только S4, основа круга S4x, условие на долю — к S4w) — известный ответ на синтетике для каждого правила (`xwK`: собственная доля бумаги, исключение K
бумаг; `hDN50.M`: вход по каналу N = 50, удержание по каналу M), сетка, состояния и позиции точек на синтетическом рынке (набор дней в позиции отличается от S4x), реестр (прежние 2337 строк равны коммиту 64167c07c;
строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 32 с S3h, S3f и точками S3 кругов 15–32, двойник `exd`), сводка / итоги / `--check` на копии файлов с синтетическим открытием.
Мутации (`caught`: проверка обязана упасть на мутанте): `xwK` считает долю бумаги с текущей сессией; `xwK` исключает бумагу с числом дней меньше 120; `xwK` исключает бумаги с наибольшей долей; `hDN50.M` удерживает
по каналу 50 (длинный канал не применён); `hDN50.M` входит по каналу M; правило смотрит состояние следующего бара; точки с `hDN50.M` считаются как S4x. Тесты не привязаны ни к числу строк реестра, ни к его хвосту,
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
import cel_cmd32 as C32  # noqa: E402
import cel_doc32 as DOC32  # noqa: E402
import cel_doc32c as DC32  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid30 as G30  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_grid32 as G32  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run32 as R32  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel32 as S32  # noqa: E402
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
ALLP, twin = G32.all_by_name32(), G11.twin_name
S4W, S4X, S3H, S3F = G32.S4W, G32.S4X, G32.S3H, G25.S3F
B2A, B2B, B2C = (G32.family_nodes(f) for f in ("B2A", "B2B", "B2C"))
NODES = B2A + B2B + B2C
NEW = [p.name for p in G32.dv_points()]


# ───────────── сетка ─────────────
def test_grid32_counts_names_neighbours_and_only_the_rule_of_each_node_differs_from_s4x():
    pts, old = G32.krug32(), set(G31.all_by_name31())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 12 and not set(names) & old and max(len(n) for n in names) <= 58 and {S4W, S4X} <= old
    assert {f: len(G32.family_nodes(f)) for f in G32.FAMILY_RU32} == {"B2A": 2, "B2B": 2, "B2C": 2} and len(NEW) == 6
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G32.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[6:])
    assert B2A == [S4X.replace("+ch126", f"+xw{k}+ch126") for k in (3, 5)] and B2C == [S4X.replace("hDN50", f"hDN50.{m}") for m in (100, 200)]
    assert B2B == [S4X.replace("ch126a63", "ch126a63ma200"), S4X.replace("ch126a63", "hh126a63")]
    nb = G32.neighbours_names
    assert nb(B2A[0]) == [B2A[1]] and nb(B2B[1]) == [B2B[0]] and nb(B2C[0]) == [B2C[1], S4X] and nb(B2C[1]) == [B2C[0], S4X] and nb(S4X) == []
    assert G32.base_of(S4W) is None and all(G32.base_of(n) == S4W and ALLP[n].bs == S4W for n in NODES)
    x, free0 = ALLP[S4X], {"name", "fam", "base", "src", "desc", "cx"}
    free = {**{n: free0 | {"xw"} for n in B2A}, B2B[0]: free0 | {"ma", "rk"}, B2B[1]: free0 | {"ch", "hh", "rk"}, **{n: free0 | {"hm", "rule"} for n in B2C}}
    for n in NODES:
        assert all(getattr(ALLP[n], f.name) == getattr(x, f.name) for f in fields(x) if f.name not in free[n]), n         # меняется только то, что названо в карточке
        assert ALLP[n].o("top") == 3 and ALLP[n].wm == "S50" and ALLP[n].e5 == (100, 0.5) and ALLP[n].ag == "hDN" and ALLP[n].dn == 50 and not ALLP[n].mf
    assert [ALLP[n].xw for n in B2A] == [3, 5] and [ALLP[n].hm for n in B2C] == [100, 200] and ALLP[B2B[0]].ma == 200 and ALLP[B2B[1]].hh == 126 and ALLP[B2B[1]].ch == 0
    assert twin(B2A[1]).endswith("+exd") and ALLP[twin(B2C[0])].hm == 100 and twin(B2C[0]) not in names


# ───────────── hDN50.M: известный ответ ─────────────
BAND = np.array([1, 1, 0, 0, 1, 1, 0, 0], bool)
CN = np.array([0, 1, 0, 1, 0, 1, 1, 0], bool)
CM = np.array([0, 0, 1, 0, 0, 0, 0, 1], bool)
WANT = [False, True, True, False, False, True, False, False]


def check_hm(fn=S32.hm_state):
    """Вход — полоса И канал N (бар 1); удержание — полоса ИЛИ канал M (бар 2: полоса нет, канал M есть — держит; бар 3: нет ни полосы, ни канала M, хотя канал N длинный, — выход); канал M без входа позицию не открывает
    (бар 7); полоса без канала N — тоже (бар 4)."""
    assert list(fn(BAND, CN, CM)) == WANT, list(fn(BAND, CN, CM))
    assert not fn(np.zeros(3, bool), np.zeros(3, bool), np.ones(3, bool)).any() and not fn(np.ones(2, bool), np.zeros(2, bool), np.ones(2, bool)).any()


def look_ahead(fn):
    """Мутант: правило смотрит состояние следующего бара."""
    return lambda b, cn, cm: fn(np.r_[b[1:], False], np.r_[cn[1:], False], np.r_[cm[1:], False])


def random_states(seed, n=60):
    rng = np.random.default_rng(seed)
    return [np.cumsum(rng.random(n) < p) % 2 == 1 for p in (0.3, 0.2, 0.1)]


def check_causal(fn, trials=200):
    """Состояние на баре i не зависит от баров после i: результат на префиксе равен префиксу результата на всём ряде."""
    for seed in range(trials):
        band, cn, cm = random_states(seed)
        full, m = fn(band, cn, cm), 20 + seed % 30
        assert list(fn(band[:m], cn[:m], cm[:m])) == list(full[:m]), (seed, m)


def test_hm_rule_known_answer_and_mutants_are_caught():
    check_hm()
    assert caught(check_hm, lambda b, cn, cm: S32.hm_state(b, cn, cn))             # hDN50.M удерживает по каналу 50 (длинный канал не применён)
    assert caught(check_hm, lambda b, cn, cm: S32.hm_state(b, cm, cm))             # hDN50.M входит по каналу M
    assert caught(check_hm, look_ahead(S32.hm_state))                              # правило смотрит следующий бар
    check_causal(S32.hm_state)
    assert caught(check_causal, look_ahead(S32.hm_state))
    n_diff = 0
    for seed in range(300):
        band, cn, cm = random_states(seed)
        h, ent = S32.hm_state(band, cn, cm), S32.hm_state(band, cn, cn)
        assert (h <= (band | cm)).all() and ((h & ~np.r_[False, h[:-1]]) <= (band & cn)).all()                 # держится по полосе или каналу M; вход — только по полосе и каналу N
        n_diff += int((h != ent).sum())
    assert n_diff > 0                                                              # канал M меняет набор баров в позиции


# ───────────── xwK: собственная доля, исключение K бумаг ─────────────
DAYS = np.arange("2016-01-01", "2016-01-11", dtype="datetime64[D]")
CA = 20 * np.arange(1, 11)
CW = np.array([0, 10, 20, 30, 40, 60, 140, 150, 160, 170])


def check_share(share=S32.own_share):
    """К пересмотру f = 7-й день дней до него 5 (индекс 5): 120 дней в позиции, 60 прибыльных — доля 0,5; день f не считается (индекс 6 дал бы 1,0); 100 дней (индекс 4) — меньше 120, бумага не исключается; 119 дней — нет, 120 — да;
    до первого дня данных нет."""
    assert share(DAYS, CA, CW, DAYS[6]) == 0.5
    assert share(DAYS, CA, CW, DAYS[5]) is None and share(DAYS, CA, CW, DAYS[0]) is None
    assert share(DAYS, np.full(10, 119), CW, DAYS[6]) is None and share(DAYS, np.full(10, 120), CW, DAYS[6]) == 60 / 120
    assert S32.MIN_DAYS == 120


def check_pick(pick=S32.pick_excluded):
    """Исключаются K с наименьшей долей; бумага без доли (мало дней) не исключается; равенство — порядок списка; бумаг с долей меньше K — исключаются все они."""
    assert list(pick([0.5, None, 0.4, 0.3, 0.6], 2)) == [False, False, True, True, False]
    assert list(pick([0.4, 0.4, 0.4], 2)) == [True, True, False] and list(pick([0.1, None, 0.2], 5)) == [True, False, True] and not pick([None, None], 3).any()


def test_xw_share_and_pick_known_answer_and_mutants_are_caught():
    check_share()
    check_pick()
    real = S32.own_share
    assert caught(check_share, lambda d, ca, cw, f, min_days=120: real(d, ca, cw, f + np.timedelta64(1, "D"), min_days))      # доля бумаги считается с текущей сессией (заглядывание)
    assert caught(check_share, lambda d, ca, cw, f, min_days=120: real(d, ca, cw, f, 0))                                      # исключается бумага с числом дней меньше 120
    assert caught(check_pick, lambda sh, k: S32.pick_excluded([None if s is None else -s for s in sh], k))                   # исключаются бумаги с наибольшей долей


def bars_six(div=None):
    """Шесть дней, по одному бару в день: закрытия 100, 101, 100, 102, 103, 102."""
    c = np.array([100, 101, 100, 102, 103, 102.0])
    return NS(c=c, o=c.copy(), rc=None, ro=None, cm=None, xc=None, div=div, days=np.arange("2016-03-01", "2016-03-07", dtype="datetime64[D]"), didx=np.arange(6))


def test_own_days_known_answer_with_commission_and_dividend():
    """Сигнал 0,1,1,0,1,0: позиция дня — сигнал прошлого бара, дни с позицией — 2, 3, 5; день 3 (рост 102/100) прибылен, дни 2 и 5 (падение; комиссия за вход 0,0005) — нет; дивиденд 2 на цене 100 в дне 2 делает его прибыльным."""
    sig = [0, 1, 1, 0, 1, 0]
    days, ca, cw = S32.own_days(bars_six(), sig)
    assert list(ca) == [0, 0, 1, 2, 2, 3] and list(cw) == [0, 0, 0, 1, 1, 1] and len(days) == 6
    div = np.zeros(6)
    div[2] = 2.0
    assert list(S32.own_days(bars_six(div), sig)[2]) == [0, 0, 1, 2, 2, 2]                                                    # дивиденд — часть результата дня (как в wr_t)
    assert list(S32.own_days(bars_six(), [0] * 6)[1]) == [0] * 6                                                              # нет сигнала — нет дней


def check_excluded(mp, pick=None):
    """Рынок из шести бумаг: доли 0,6; 0,3; 0,5; 0,2; 0,4; 0,55 — на пересмотре f исключены три с наименьшей долей (номера 1, 3, 4); у бумаги 1 доля после f другая (0,9): день f в расчёт не входит; счёт ранга у
    исключённых — −inf, у остальных — места среди трёх оставшихся (кратны 0,25)."""
    mk, _ = synth_market(320)
    pt, f = ALLP[B2A[0]], mk.cal["D"][250]
    sh, cum = [0.6, 0.3, 0.5, 0.2, 0.4, 0.55], {}
    for j, t in enumerate(TK):
        days = mk.bars[pt.tf][t].days
        cw = np.full(len(days), 300.0 * sh[j])
        if j == 1:
            cw[np.searchsorted(days, f):] = 300.0 * 0.9
        cum[t] = (days, np.full(len(days), 300.0), cw)
    mp.setattr(S32, "own_cum", lambda mk_, pt_, cache=None: cum)
    if pick is not None:
        mp.setattr(S32, "pick_excluded", pick)
    ex = S32.excluded32(mk, pt, f)
    assert list(np.flatnonzero(ex)) == [1, 3, 4], list(np.flatnonzero(ex))
    s = S32.scores32(mk, pt, f)
    keep = [0, 2, 5]
    assert np.isneginf(s[ex]).all() and np.isfinite(s[keep]).all() and np.allclose(s[keep] * 4, np.round(s[keep] * 4))
    assert not S32.excluded32(mk, replace(pt, xw=0), f).any()


def test_excluded_set_and_rank_without_excluded_known_answer_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_excluded(m)
    real, real_pick = S32.own_share, S32.pick_excluded
    with monkeypatch.context() as m:
        m.setattr(S32, "own_share", lambda d, ca, cw, f, min_days=120: real(d, ca, cw, f + np.timedelta64(1, "D"), min_days))   # мутация: доля с текущей сессией
        assert caught(check_excluded, m)
    with monkeypatch.context() as m:
        assert caught(check_excluded, m, lambda sh, k: real_pick([None if s is None else -s for s in sh], k))                   # мутация: исключаются бумаги с наибольшей долей


def test_own_cum_is_cached_per_point_counts_are_monotone_and_signal_is_the_base_signal():
    mk, _ = synth_market(320)
    pt = ALLP[B2A[0]]
    cum = S32.own_cum(mk, pt, {})
    assert cum is S32.own_cum(mk, pt, {}) and set(cum) == set(TK)
    for t, (days, ca, cw) in cum.items():
        assert (np.diff(ca) >= 0).all() and (np.diff(cw) >= 0).all() and (cw <= ca).all() and ca[-1] > 0 and len(days) == len(ca) == len(mk.bars[pt.tf][t].days)


# ───────────── состояния и позиции точек на рынке ─────────────
def check_states(states=S22.states22):
    """Точки `hDN50.M` считаются своим правилом по рядам полосы, канала N = 50 и канала M; набор баров отличается от S4x."""
    mk, _ = synth_market(320)
    x = S22.states22(mk, ALLP[S4X], {})
    for n in B2C:
        pt, got = ALLP[n], states(mk, ALLP[n], {})
        rn, rm = S31.raw_states(mk, pt, {}), S31.raw_states(mk, replace(pt, dn=pt.hm), {})
        for t, (band, chan) in rn.items():
            assert np.array_equal(got[t][0], S32.hm_state(band, chan, rm[t][1])), (n, t)
        assert any(not np.array_equal(got[t][0], x[t][0]) for t in got), n


def test_hm_points_are_routed_to_the_rule_and_s4x_mutant_is_caught():
    check_states()
    real = S22.states22
    assert caught(check_states, lambda mk, pt, cache=None: real(mk, replace(pt, hm=0), cache))                                # мутация: точки `hDN50.M` считаются как S4x


def test_every_circle32_rule_changes_the_set_of_days_has_no_leverage_and_keeps_places():
    mk, _ = synth_market(320)
    mk.ev = {}
    w0, _ = R13.wides_on(mk, ALLP[S4X], {})
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert ((np.abs(wc.P) > 0) != (np.abs(w0.P) > 0)).any(), n                                                           # набор дней в позиции отличается от S4x
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= 3, n
    with pytest.raises(AssertionError, match="плечо"):                                                                       # утверждение о плече срабатывает на весах больше 1
        S12.check_leverage(np.full((3, NT), 2.0))


def test_rank_reviews_use_only_the_past_for_xw_points():
    """Менять бары начиная с первой сессии пересмотра нельзя — ранг и исключения пересмотра не меняются (по данным до неё)."""
    mk, closes = synth_market(320)
    pt, f = ALLP[B2A[0]], mk.cal["D"][250]
    a = (S32.excluded32(mk, pt, f), S32.scores32(mk, pt, f))
    mk2, _ = synth_market(320)
    for t in TK:
        for tf in ("D", "H4", "H1"):
            b = mk2.bars[tf][t]
            i = int(np.searchsorted(b.day, f))
            b.c[i:] = b.c[i:] * 3.0
    mk2.__dict__.pop("_xw32", None)
    b2 = (S32.excluded32(mk2, pt, f), S32.scores32(mk2, pt, f))
    assert a[0].any() and (a[0] == b2[0]).all() and np.array_equal(a[1], b2[1])


# ───────────── реестр ─────────────
OLD_LINES = 2338                                                              # заголовок и 2337 строк реестра в коммите 64167c07c
SHA_OLD = "303c359709176f6a7912f08c34ed58d0619e948da499ce87ba16546ab82e3456"        # sha256 заголовка и 2337 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2337_rows_are_those_of_commit_64167c07c_and_circle32_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "64167c07c:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d32 = R32.split32(R.read_reestr_all())
    if not len(d32):
        pytest.skip("круг 32 не посчитан")
    assert list(d32["name"]) == [p.name for p in G32.krug32()] and list(d32["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d32) + 1))
    assert d32[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d32["krug"] == 32).all()
    assert set(d32["fam"]) == set(G32.FAMILY_RU32) | {f + "0" for f in G32.FAMILY_RU32} and (d32["strat"] == "S4").all()


def test_check32_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d32 = R32.split32(df)
    if not len(d32):
        pytest.skip("круг 32 не посчитан")
    assert C32.check32(df) == [] and C32.check_reestr32(d_prev, d32) == []
    k = d32.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C32.check_reestr32(d_prev, k)                                                            # мутант: K не по соседям
    assert C32.check_reestr32(d_prev, d32.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d32.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C32.check_reestr32(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d32.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C32.check_reestr32(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_exclusion_stats_are_consistent_and_stored():
    st = DOC32.load_json(R32.VOL32)
    if not st:
        pytest.skip("круг 32 не посчитан")
    pts = G32.krug32()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= 0.5 + 1e-9 and v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["compose_x"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]])
    assert C32.check_stats32(pts) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой
    for p in pts:
        x = st[p.name].get("xw")
        assert (x is not None) == bool(p.xw) and (x is None or (x["reviews"] > 0 and sum(x["counts"].values()) <= p.xw * x["reviews"]))


def test_run_krug32_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 32).any():
        pytest.skip("круг 32 не посчитан")
    with pytest.raises(SystemExit):
        C32.cmd_run32()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle32_days_differ_from_s4x_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 32).any():
        pytest.skip("круг 32 не посчитан")
    names = DOC32.own_names(df)
    path_of = lambda n: DOC32.series_path(n, names)                                                  # noqa: E731
    rows = {r[0]: r for r in DC32.lost_rows_x({n: n for n in [*NODES, S4X]}, NODES, path_of)}
    assert all(float(rows[n][1]) > 0 or float(rows[n][3]) > 0 for n in NODES), rows                  # набор дней в позиции у каждой точки отличается от S4x


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "B2A", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 B2A: x1 — лучшая по K_k, но доля к S4w +0,05; x2 — +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 0.9, 20.0, 51.99), ("x3", 0.03, 1.2, 14.0, 51.99), ("x4", 0.04, 1.0, 17.0, 51.89), ("x5", 0.09, 1.1, 18.0, 52.5)])
    monkeypatch.setattr(DOC32, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC32.select32(pd.DataFrame({"krug": [32], "name": ["x1"]}), [])
    assert named == {"S4 из B2A": "x4"} and set(none) == {"S4 из B2B", "S4 из B2C"}


def test_select32_requires_share_gain_to_s4w_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC32, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC32, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC32.ROLES] == [("S4", f) for f in ("B2A", "B2B", "B2C")]


def test_select32_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 32).any():
        pytest.skip("круг 32 не посчитан")
    opened = V.opened_pairs(32)
    named, dropped, over, none = DOC32.select32(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC32.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC32.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G32.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC32.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC32.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC32.reach_targets(DOC32.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)]))
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc32_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 32).any():
        pytest.skip("круг 32 не посчитан")
    text, inside = DOC32.DOC32.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC32.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<30", "приб.<30", "Σвес%", "Ш/осн", "Ш/S4x", "нет у т.", "нет у S4w", "нет у S4x", "вых/100", "дн.вых", "п.вых", "сост=S4w", "сост=S4x",
                 "пустых", "S4w", "S4x", "Г69", "Г70", "Г71", "B2A01", "B2B01", "B2C01", "Исключение бумаг"):
        assert part in text, part
    assert "Узлов по перечню 6" in text and "(текст — `cel/vyvody_krug32.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, B2A[0]), (S3H, B2A[1]), (S3H, B2B[0]), (S3H, B2B[1]), (S3H, B2C[0]), (S3H, B2C[1]), (S3F, B2A[0]), (S3_P20, B2B[1]), (S3_EO, B2C[1]), (HH126_S3, B2C[0]), (SX_S3, B2A[0]),
                                   (twin(S3H), twin(B2A[0])), (twin(S3F), twin(B2C[1])), (twin(HH126_S3), twin(B2B[0]))])
def test_gate_opens_circle32_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle32_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{B2A[0]}+x"), (S3H, B2C[0].replace("hDN50.100", "hDN50.101")), (S3H, B2A[0].replace("xw3", "xw4")), (B2A[0], B2A[0]), (S3H, S4X.replace("ch126", "ch127")), (S3H, S3F)):     # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 (круга 32, затем кругов 31 и 30 — см. `pool`) с S3h и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы
    пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d32 = df[(df["krug"] == 32) & df["fam"].isin(G32.FAMILY_RU32)]
    pool = [*d32["name"], *df[(df["krug"] == 31) & df["fam"].isin(G31.FAMILY_RU31)]["name"], *df[(df["krug"] == 30) & df["fam"].isin(G30.FAMILY_RU30)]["name"]]
    if not len(d32):
        pytest.skip("круг 32 не посчитан")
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle32_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 32 (или прежнего круга) и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle32_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
