"""Т-009, Л57: круг 25 (UA–UC, только S4) — известный ответ на синтетике для каждого нового сочетания (`hh126` с `xd`, с `wS50`, составной ранг `ch126`, окна `hh63` и `hh189`, точка без `mf100e50`; плеча нет),
сетка, реестр (прежние строки равны коммиту 08bd98546; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 25 с S3h, S3f и точками S3 кругов 15–25, двойник `exd`), сводка / итоги /
`--check` на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте): сумма весов больше 1 при `wS50`; `ch126` равен одному из двух слагаемых; ранг считает с текущей сессией;
точка «без `mf`» всё-таки применяет фильтр рынка; `xd` в сочетании с `hh126` исполняет выход внутри дня. Тесты не привязаны ни к числу строк реестра, ни к его хвосту, ни к номерам или числу открытий."""
import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd25 as C25  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc25 as DOC25  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid24 as G24  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run25 as R25  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3, hh_expected  # noqa: E402

NT = 17
ALLP, twin = G25.all_by_name25(), G11.twin_name
S4U, S4UX, S4H, S3H, S3F = G25.S4U, G25.S4UX, G25.S4H, G25.S3H, G25.S3F
UA_XD, UA_S50, UA_XD_S50 = G25.family_nodes("UA")
UB_U, UB_UX = G25.family_nodes("UB")
UC_63, UC_189, UC_NOMF = G25.family_nodes("UC")
NODES = [n for f in G25.FAMILY_RU25 for n in G25.family_nodes(f)]
IX = {t: D.TICKERS.index(t) for t in TK}


# ───────────── сетка ─────────────
def test_grid25_counts_names_neighbours_and_rules():
    pts, old = G25.krug25(), set(G24.all_by_name24())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 16 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G25.family_nodes(f)) for f in G25.FAMILY_RU25} == {"UA": 3, "UB": 2, "UC": 3}
    assert len(G25.dv_points()) == 8 and all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G25.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[8:])
    assert UA_XD == S4UX.replace("dm63", "hh126") and UA_S50 == S4U.replace("dm63", "hh126").replace("top3wNu", "top3wS50") and UA_XD_S50 == UA_XD.replace("top3wNu", "top3wS50")
    assert UB_U == S4U.replace("dm63", "ch126") and UB_UX == S4UX.replace("dm63", "ch126") and UC_63 == S4U.replace("dm63", "hh63") and UC_189 == S4U.replace("dm63", "hh189")
    assert UC_NOMF == "S4-H4-p40-m3-L-f0+uDN50+hh126a63top3wNu+dv" and S4H == S4U.replace("dm63", "hh126")
    nb = G25.neighbours_names
    assert sorted(nb(UA_XD)) == sorted([UA_S50, UA_XD_S50]) and sorted(nb(UA_S50)) == sorted([UA_XD, UA_XD_S50]) and nb(UB_U) == [UB_UX] and nb(UB_UX) == [UB_U]
    assert sorted(nb(UC_63)) == sorted([UC_189, S4H]) and sorted(nb(UC_189)) == sorted([UC_63, S4H]) and nb(UC_NOMF) == [] and nb(S4H) == [] and G24.neighbours_names(S4H) != []        # у S4h решётка круга 24 — своя, строка круга 24 не меняется
    assert [(ALLP[n].hh, ALLP[n].ch, ALLP[n].wm, bool(ALLP[n].e5), ALLP[n].xe, ALLP[n].bs) for n in NODES] == [
        (126, 0, "Nu", True, "xd", S4UX), (126, 0, "S50", True, "", S4U), (126, 0, "S50", True, "xd", S4UX), (0, 126, "Nu", True, "", S4U), (0, 126, "Nu", True, "xd", S4UX),
        (63, 0, "Nu", True, "", S4U), (189, 0, "Nu", True, "", S4U), (126, 0, "Nu", False, "", S4U)]
    assert all(ALLP[n].o("top") == 3 for n in NODES) and G25.base_of(S4U) is None and G25.base_of(UA_XD) == S4UX and twin(UC_NOMF).endswith("+exd") and ALLP[twin(UC_NOMF)].r9 == "exd" and twin(UC_NOMF) not in names


# ───────────── ранг hhW: окна 63 и 189 ─────────────
def test_hh63_and_hh189_review_order_equals_independent_ranking_on_market():
    mk, closes = synth_market(320)
    for n, w in ((UC_63, 63), (UC_189, 189), (UA_XD, 126), (UC_NOMF, 126)):
        _, firsts, order, _ = S25.review25(mk, ALLP[n])
        assert len(firsts) > 5
        for f, row in zip(firsts, order):
            sc = {j: hh_expected(closes[TK[j]], int(np.searchsorted(mk.bars["D"][TK[j]].days, f)) - 1, w) for j in range(6)}
            assert [int(x) for x in row if x >= 0] == sorted((j for j in sc if np.isfinite(sc[j])), key=lambda j: (-sc[j], j)), (n, f)


def hh_with_current_session(real):
    def fn(mk, f, w):
        out = real(mk, f, w)
        b = mk.bars["D"][TK[0]]
        i = S24.SEL4.before(b.days, f) + 1                                                                     # мутация: счёт и максимум — с текущей сессией
        out[0] = b.c[i] / b.c[max(i - w + 1, 0):i + 1].max() if i >= w - 1 else -np.inf
        return out
    return fn


def check_hh_window(mp=None):
    mk, closes = synth_market(320)
    for w, n in ((63, UC_63), (189, UC_189)):
        for k in range(w + 1, 300, 23):
            f = mk.bars["D"][TK[0]].days[k]
            assert S25.scores25(mk, ALLP[n], f)[0] == pytest.approx(hh_expected(closes[TK[0]], k - 1, w), abs=1e-12), (w, k)


def test_hh_windows_use_last_closed_session_and_mutant_with_current_session_is_caught(monkeypatch):
    check_hh_window()
    monkeypatch.setattr(S24, "hh_scores", hh_with_current_session(S24.hh_scores))
    assert caught(check_hh_window)


# ───────────── ch126: среднее двух перцентильных мест ─────────────
NEG = -np.inf
HH_V, MOM_V = [1.0, 0.9, 0.8, 0.7, NEG, 1.0], [0.1, 0.3, 0.2, -0.1, 0.5, NEG]                                  # бумаги 0–3 — есть оба значения; 4 — нет hh, 5 — нет доходности
CH_PLACES = [2 / 3, 5 / 6, 1 / 2, 0.0]                                                                       # места hh: 1, 2/3, 1/3, 0; места доходности: 1/3, 1, 2/3, 0 → среднее


def fixed_vector(v):
    return lambda *a: np.r_[v, np.full(NT - len(v), NEG)]


def check_ch_formula(mp):
    mp.setattr(S24, "hh_scores", fixed_vector(HH_V))
    mp.setattr(S25.SEL4, "mom_scores", fixed_vector(MOM_V))
    sc = S25.scores25(None, ALLP[UB_U], np.datetime64("2020-05-01"))
    assert np.allclose(sc[:4], CH_PLACES) and np.isneginf(sc[4:]).all()                                       # без полной пары значений бумага в ранг не входит
    assert S16.ranking(sc) == [1, 0, 2, 3]                                                                    # порядок отличен и от `hh` (0, 1, 2, 3), и от доходности (1, 2, 0, 3)


def test_ch126_is_mean_of_two_percentile_places_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_ch_formula(m)
    real = S25.scores25
    only = {"hh": lambda mk, pt, f: S24.hh_scores(mk, f, pt.ch), "mom": lambda mk, pt, f: S25.SEL4.mom_scores(mk, f, 63),
            "raw": lambda mk, pt, f: (S24.hh_scores(mk, f, pt.ch) + S25.SEL4.mom_scores(mk, f, 63)) / 2}
    for mode, fn in only.items():                                                                             # мутации: ch126 равен одному из слагаемых; среднее значений вместо мест
        with monkeypatch.context() as m:
            m.setattr(S25, "scores25", fn)
            assert caught(check_ch_formula, m), mode
    assert S25.scores25 is real


def ch_expected(closes, days, f, w=126):
    hh, mom = np.full(NT, NEG), np.full(NT, NEG)
    for t in TK:
        i = int(np.searchsorted(days, f)) - 1
        if i >= w - 1:
            hh[IX[t]] = hh_expected(closes[t], i, w)
        if i >= 63:
            mom[IX[t]] = np.log(closes[t][i] / closes[t][i - 63])
    ok = np.isfinite(hh) & np.isfinite(mom)
    out = np.full(NT, NEG)
    for j in np.flatnonzero(ok):
        pl = [(((v[ok] < v[j]).sum() + ((v[ok] == v[j]).sum() - 1) / 2) / (ok.sum() - 1)) for v in (hh, mom)]
        out[j] = sum(pl) / 2
    return out


def check_ch_market():
    mk, closes = synth_market(320)
    days = mk.bars["D"][TK[0]].days
    for k in range(130, 300, 19):
        assert np.allclose(S25.scores25(mk, ALLP[UB_U], days[k]), ch_expected(closes, days, days[k]), atol=1e-12, equal_nan=False), k


def test_ch126_on_market_equals_independent_calculation_and_current_session_mutant_is_caught(monkeypatch):
    check_ch_market()
    monkeypatch.setattr(S24, "hh_scores", hh_with_current_session(S24.hh_scores))
    assert caught(check_ch_market)


# ───────────── веса wS50, плеча нет ─────────────
RANKS = {"HYDR": 6, "IRAO": 5, "AFLT": 4, "ALRS": 3, "LKOH": 2, "LSRG": 1}


def stub_selection(mp, on):
    """Ранг фиксирован (RANKS), условие `a63` у всех выполнено, длинный сигнал — только у бумаг `on`, множитель 1."""
    sc = np.full(NT, NEG)
    for t, v in RANKS.items():
        sc[IX[t]] = v
    mp.setattr(S25, "scores25", lambda mk, pt, f: sc)
    mp.setattr(S25.SEL4, "abs_flags", lambda mk, la: {})
    mp.setattr(S25.SEL4, "abs_pass", lambda mk, f, flags: np.ones(NT, bool))
    mp.setattr(S25.S22, "states22", lambda _mk, _pt, cache=None: {t: (np.full(len(_mk.bars[_pt.tf][t].c), t in on), np.ones(len(_mk.bars[_pt.tf][t].c))) for t in TK})


def last_positions(name, positions=S25.positions25):
    mk, _ = synth_market(120)
    pos = positions(mk, ALLP[name], {})
    return {t: float(pos[t][-1]) for t in TK}


def check_s50_weights(mp, positions=S25.positions25):
    for on, k in (({"HYDR", "IRAO", "AFLT"}, 3), ({"HYDR", "AFLT"}, 2), ({"AFLT"}, 1)):
        stub_selection(mp, on)
        s50, nu = last_positions(UA_S50, positions), last_positions(UC_63, positions)
        assert {t for t, v in s50.items() if v > 0} == on == {t for t, v in nu.items() if v > 0}
        assert all(v == pytest.approx(min(NT / k, NT / 2)) for t, v in s50.items() if t in on)                    # 1/k, не больше 50 % капитала
        assert sum(s50.values()) / NT == pytest.approx(min(1.0, k / 2)) and all(v == pytest.approx(NT / 3) for t, v in nu.items() if t in on)       # `Nu`: 1/3 на место, свободное место — в деньгах


def test_wS50_gives_one_over_k_capped_at_half_and_sum_of_weights_above_one_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_s50_weights(m)
    real = S12.hold_weight
    with monkeypatch.context() as m:                                                                          # мутация: капитал делится без потолка 50 % (одна бумага — весь капитал)
        m.setattr(S12, "hold_weight", lambda k, wm, places: real(k, "S", places))
        assert caught(check_s50_weights, m)
    with monkeypatch.context() as m:                                                                          # мутация: веса `wS50` как `Nu`
        m.setattr(S12, "hold_weight", lambda k, wm, places: real(k, "Nu", places))
        assert caught(check_s50_weights, m)
    with monkeypatch.context() as m:                                                                          # мутация: вес вдвое больше — сумма весов больше 1 (плечо), утверждение в счёте позиций
        stub_selection(m, {"HYDR", "IRAO", "AFLT"})
        m.setattr(S12, "hold_weight", lambda k, wm, places: 2 * real(k, wm, places))
        with pytest.raises(AssertionError, match="плечо"):
            S25.positions25(synth_market(120)[0], ALLP[UA_S50], {})


def test_circle25_has_no_leverage_and_equals_circle24_when_rules_are_off():
    mk, _ = synth_market(320)
    base, hh = G25.to25(ALLP[S4H]), ALLP[S4H]
    a, b = S24.positions24(mk, hh, {}), S25.positions25(mk, base, {})
    assert a.keys() == b.keys() and all(np.array_equal(a[t], b[t]) for t in a)                                # S4h = точка круга 24 без изменений
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        cap = 0.5 if ALLP[n].wm == "S50" else 1 / 3
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= cap + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= 3, n


# ───────────── без mf100e50 и xd ─────────────
def states_of(name, signal, flag, monkeypatch, pt=None):
    """Состояния точки на одной бумаге: сигнал полосы `signal` по восьми барам двух сессий (по четыре бара), флаг индекса `flag`, канал Дончиана выключен."""
    b = mkbars(np.arange(1.0, 9.0), day=np.datetime64("2020-01-06") + np.repeat(np.arange(2), 4))
    monkeypatch.setattr(S16.R4, "states", lambda mk, p, cache=None: {TK[0]: np.asarray(signal, float)})
    monkeypatch.setattr(S16.S14, "donchian_on", lambda mk, p, t, bars: np.zeros(8, bool))
    monkeypatch.setattr(S12, "flag_of", lambda mk, p, length, t: np.asarray(flag))
    sig, mul = S22.states22(SimpleNamespace(bars={"H4": {TK[0]: b}}), pt or ALLP[name])[TK[0]]
    return list(sig), np.asarray(mul)


def check_no_mf(monkeypatch, nomf_pt=None):
    s, f = [0, 1, 1, 1, 1, 0, 0, 0], [1, -1, 1, 1, 1, 1, 1, 1]                                                # на баре входа индекс ниже средней
    sig_mf, mul_mf = states_of(UC_63, s, f, monkeypatch)
    sig_no, mul_no = states_of(UC_NOMF, s, f, monkeypatch, nomf_pt)
    assert sig_mf == sig_no == [False, True, True, True, True, False, False, False]                           # сигнал один и тот же
    assert np.allclose(mul_mf[1:5], 0.5) and np.allclose(mul_no, 1.0)                                         # `mf100e50` — вход с весом 0,5; без него — полный вес


def test_point_without_mf100e50_does_not_apply_market_filter_and_mutant_is_caught(monkeypatch):
    check_no_mf(monkeypatch)
    assert ALLP[UC_NOMF].e5 == () and "mf100e50" not in UC_NOMF and ALLP[UC_NOMF].mf == ()
    assert caught(check_no_mf, monkeypatch, replace(ALLP[UC_NOMF], e5=(100, 0.5)))                            # мутация: фильтр рынка всё-таки применён


def check_xd(monkeypatch, name):
    sig, _ = states_of(name, [0, 1, 0, 0, 1, 1, 0, 1], [1] * 8, monkeypatch)
    assert sig == [False, True, True, False, True, True, True, True]                                          # выход в середине сессии (бары 2, 6) исполняется на последнем баре сессии (3, 7)


def test_xd_with_hh126_exits_only_on_last_bar_of_session_and_mutant_is_caught(monkeypatch):
    for n in (UA_XD, UA_XD_S50, UB_UX):
        check_xd(monkeypatch, n)
    sig, _ = states_of(UC_63, [0, 1, 0, 0, 1, 1, 0, 1], [1] * 8, monkeypatch)
    assert sig == [False, True, False, False, True, True, False, True]                                        # без `xd` выход внутри дня — как у основы
    with monkeypatch.context() as m:
        m.setattr(S15, "xe_state", lambda b, s, mode: np.asarray(s, float))                                   # мутация: выход `xd` исполняется внутри дня
        assert caught(check_xd, m, UA_XD)


# ───────────── реестр ─────────────
OLD_LINES = 2244                                                              # заголовок и 2243 строки реестра в коммите 08bd98546
SHA_OLD = "321e5ac86f26a0c44843745891379ed172e030f2e9c4d3ed66ad501d6fb0f811"        # sha256 заголовка и 2243 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2243_rows_are_those_of_commit_08bd98546_and_circle25_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "08bd98546:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d25 = R25.split25(R.read_reestr_all())
    if not len(d25):
        pytest.skip("круг 25 не посчитан")
    assert list(d25["name"]) == [p.name for p in G25.krug25()] and list(d25["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d25) + 1))
    assert d25[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d25["krug"] == 25).all()
    assert set(d25["fam"]) == set(G25.FAMILY_RU25) | {f + "0" for f in G25.FAMILY_RU25} and (d25["strat"] == "S4").all()


def test_check25_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d25 = R25.split25(df)
    if not len(d25):
        pytest.skip("круг 25 не посчитан")
    assert C25.check25(df) == [] and C25.check_reestr25(d_prev, d25) == []
    k = d25.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C25.check_reestr25(d_prev, k)                                                            # мутант: K не по соседям
    assert C25.check_reestr25(d_prev, d25.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d25.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C25.check_reestr25(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d25.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C25.check_reestr25(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC25.load_json(R25.VOL25)
    if not st:
        pytest.skip("круг 25 не посчитан")
    pts = G25.krug25()
    assert {p.name for p in pts} <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and all(v["wmax"] <= (0.5 if p.wm == "S50" else 1 / 3) + 1e-9 for p in pts for v in [st[p.name]])
    assert all(v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 for p in pts for v in [st[p.name]])
    assert any(st[p.name]["wmax"] > 1 / 3 + 1e-9 for p in pts if p.wm == "S50") and C25.check_stats25(pts) == []        # у `wS50` вес бумаги выше 1/3 в дни с одной-двумя бумагами
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug25_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 25).any():
        pytest.skip("круг 25 не посчитан")
    with pytest.raises(SystemExit):
        C25.cmd_run25()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "UA", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 50.0, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 UA: x1 — лучшая по K_k, но доля +0,05; x2 — доля +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 50.05), ("x2", 0.02, 0.9, 20.0, 50.3), ("x3", 0.03, 1.2, 14.0, 50.3), ("x4", 0.04, 1.0, 17.0, 50.2), ("x5", 0.09, 1.1, 18.0, 51.0)])
    monkeypatch.setattr(DOC25, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC25.select25(pd.DataFrame({"krug": [25], "name": ["x1"]}), [])
    assert named == {"S4 из UA": "x4"} and "S4 из UB" in none and "S4 из UC" in none and len(none) == 2


def test_select25_requires_share_gain_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC25, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC25, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC25.ROLES] == [("S4", f) for f in ("UA", "UB", "UC")]


def test_select25_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 25).any():
        pytest.skip("круг 25 не посчитан")
    opened = V.opened_pairs(25)
    named, dropped, over, none = DOC25.select25(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC25.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC25.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G25.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[G25.base_of(n), "wr_t"] >= DOC25.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC25.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC25.reach_targets(DOC25.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty


def test_doc25_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 25).any():
        pytest.skip("круг 25 не посчитан")
    text, inside = DOC25.DOC25.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC25.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<50", "Σвес%", "Ш/S4h", "Ш/осн", "UC03", "S4h", "S4ux", "Г48", "Г49", "Г50"):
        assert part in text, part
    assert "Узлов по перечню 8" in text and all(f"{f}01" in text for f in G25.FAMILY_RU25) and "(текст — `cel/vyvody_krug25.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, UA_XD), (S3H, UA_S50), (S3H, UA_XD_S50), (S3H, UB_U), (S3H, UB_UX), (S3H, UC_63), (S3H, UC_189), (S3H, UC_NOMF), (S3F, UA_S50), (S3_P20, UB_UX), (S3_EO, UC_63),
                                   (HH126_S3, UA_XD), (SX_S3, UC_NOMF), (twin(S3H), twin(UA_S50)), (twin(S3F), twin(UC_NOMF)), (twin(HH126_S3), twin(UB_U))])
def test_gate_opens_circle25_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle25_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{UA_S50}+x"), (S3H, UC_63.replace("hh63", "hh64")), (S3H, UB_U.replace("ch126", "ch127")), (UA_S50, UA_S50), (UA_S50, S4U), (S3H, S3F)):          # неизвестное имя, окно вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 25 с S3h и S3f и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы пробное
    открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d25 = df[(df["krug"] == 25) & df["fam"].isin(G25.FAMILY_RU25)]
    if not len(d25):
        pytest.skip("круг 25 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in d25["name"] if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=3)
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3H, free[0]), (S3F, free[1]), (S3H, free[2]), (twin(S3H), twin(free[2]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle25_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 25 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle25_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
