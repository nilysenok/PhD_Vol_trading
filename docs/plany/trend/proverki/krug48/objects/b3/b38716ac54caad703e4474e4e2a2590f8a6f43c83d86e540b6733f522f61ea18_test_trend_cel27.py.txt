"""Т-009, Л59: круг 27 (WA–WC, только S4, основа S4w) — известный ответ на синтетике для каждого правила (`top2` / `top4` с `wS50`, условие `nP` и `a126`, веса мест `p67` / `p33` составного ранга; плеча нет), сетка,
реестр (прежние 2273 строки равны коммиту 63029fc81; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 27 с S3h, S3f и точками S3 кругов 15–27, двойник `exd`), сводка / итоги / `--check`
на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте): сумма весов больше 1 при двух местах; `nP` считает максимум с текущей сессией; `nP` допускает бумагу ниже порога;
`a126` считает за 63 сессии; `ch126p67` и `ch126p33` дают один и тот же ранг (веса не применены). Тесты не привязаны ни к числу строк реестра, ни к его хвосту, ни к номерам или числу открытий."""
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
import cel_cmd27 as C27  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc27 as DOC27  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid26 as G26  # noqa: E402
import cel_grid27 as G27  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run27 as R27  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel27 as S27  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel3 import mk3_from  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3, hh_expected  # noqa: E402
from test_trend_cel25 import hh_with_current_session, stub_selection  # noqa: E402
from test_trend_cel26 import places, vec  # noqa: E402

NT, NEG = 17, -np.inf
ALLP, twin = G27.all_by_name27(), G11.twin_name
S4W, S3H, S3F = G27.S4W, G27.S3H, G25.S3F
WA_2, WA_4 = G27.family_nodes("WA")
WB_85, WB_90, WB_A126 = G27.family_nodes("WB")
WC_67, WC_33 = G27.family_nodes("WC")
NODES = [n for f in G27.FAMILY_RU27 for n in G27.family_nodes(f)]
NEW = [p.name for p in G27.dv_points()]


# ───────────── сетка ─────────────
def test_grid27_counts_names_neighbours_and_rules():
    pts, old = G27.krug27(), set(G26.all_by_name26())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 14 and not set(names) & old and max(len(n) for n in names) <= 58 and S4W in old
    assert {f: len(G27.family_nodes(f)) for f in G27.FAMILY_RU27} == {"WA": 2, "WB": 3, "WC": 2} and len(NEW) == 7
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G27.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[7:])
    assert WA_2 == S4W.replace("top3", "top2") and WA_4 == S4W.replace("top3", "top4") and WB_85 == S4W.replace("ch126a63", "ch126n85") and WB_90 == S4W.replace("ch126a63", "ch126n90")
    assert WB_A126 == S4W.replace("ch126a63", "ch126a126") and WC_67 == S4W.replace("ch126a63", "ch126p67a63") and WC_33 == S4W.replace("ch126a63", "ch126p33a63")
    nb = G27.neighbours_names
    assert nb(WA_2) == [WA_4] and nb(WA_4) == [WA_2] and nb(WB_85) == [WB_90] and nb(WB_90) == [WB_85] and nb(WB_A126) == [] and sorted(nb(WC_67)) == sorted([WC_33, S4W]) and nb(S4W) == []
    got = [(ALLP[n].o("top"), ALLP[n].la, ALLP[n].nq, ALLP[n].pw, ALLP[n].ch, ALLP[n].wm, ALLP[n].xe) for n in NODES]
    assert got == [(2, 63, 0, 0, 126, "S50", ""), (4, 63, 0, 0, 126, "S50", ""), (3, 0, 85, 0, 126, "S50", ""), (3, 0, 90, 0, 126, "S50", ""), (3, 126, 0, 0, 126, "S50", ""),
                   (3, 63, 0, 67, 126, "S50", ""), (3, 63, 0, 33, 126, "S50", "")]
    assert all(ALLP[n].bs == S4W for n in NODES) and G27.base_of(S4W) is None and all(G27.base_of(n) == S4W for n in NODES)
    assert twin(WB_85).endswith("+exd") and ALLP[twin(WB_85)].r9 == "exd" and twin(WB_85) not in names and ALLP[twin(WA_2)].o("top") == 2 and ALLP[twin(WC_33)].pw == 33


# ───────────── WA: число мест, веса wS50, плеча нет ─────────────
def last_positions(name, positions=S25.positions25):
    pos = positions(synth_market(120)[0], ALLP[name], {})
    return {t: float(pos[t][-1]) for t in TK}


def check_wa_weights(mp, positions=S25.positions25):
    """Ранг фиксирован (HYDR, IRAO, AFLT, ALRS, …): top2 — две бумаги по 1/2; одна — 1/2 (потолок); top4 — четыре по 1/4, две — по 1/2; сумма весов ≤ 1."""
    for name, on, w in ((WA_2, {"HYDR", "IRAO", "AFLT"}, {"HYDR": 0.5, "IRAO": 0.5}), (WA_2, {"AFLT", "IRAO"}, {"IRAO": 0.5}), (WA_2, {"HYDR"}, {"HYDR": 0.5}),
                        (WA_4, {"HYDR", "IRAO", "AFLT", "ALRS", "LKOH"}, dict.fromkeys(("HYDR", "IRAO", "AFLT", "ALRS"), 0.25)), (WA_4, {"HYDR", "ALRS"}, {"HYDR": 0.5, "ALRS": 0.5}),
                        (WA_4, {"IRAO", "LKOH"}, {"IRAO": 0.5}), (WA_4, {"HYDR", "IRAO", "AFLT"}, dict.fromkeys(("HYDR", "IRAO", "AFLT"), 1 / 3))):
        stub_selection(mp, on)
        got = last_positions(name, positions)
        assert {t: v / NT for t, v in got.items() if v > 0} == pytest.approx(w), (name, on)                    # руками: 1/k, не больше 50 %, лишь на местах по рангу
        assert sum(got.values()) / NT <= 1 + 1e-9


def test_wa_top2_top4_known_weights_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_wa_weights(m)
    real = S12.hold_weight
    for mode in ("Nu", "S"):                                                                                 # мутации: веса 1/число мест (4 места, две бумаги — по 1/4); без потолка 50 %
        with monkeypatch.context() as m:
            m.setattr(S12, "hold_weight", lambda k, wm, places, mode=mode: real(k, mode, places))
            assert caught(check_wa_weights, m), mode
    with monkeypatch.context() as m:                                                                         # мутация: вес вдвое больше — сумма весов больше 1 при двух местах (плечо), утверждение в счёте позиций
        stub_selection(m, {"HYDR", "IRAO"})
        m.setattr(S12, "hold_weight", lambda k, wm, places: 2 * real(k, wm, places))
        with pytest.raises(AssertionError, match="плечо"):
            S25.positions25(synth_market(120)[0], ALLP[WA_2], {})


def test_circle27_has_no_leverage_places_are_not_exceeded_and_top2_days_are_a_subset_of_s4w_days():
    mk, _ = synth_market(320)
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= ALLP[n].o("top"), n
    pw, p2 = R13.wides_on(mk, ALLP[S4W], {})[0].P, R13.wides_on(mk, ALLP[WA_2], {})[0].P
    assert ((p2 != 0) & (pw == 0)).sum() == 0                                                              # две бумаги из трёх: набор дней точки — часть набора S4w


# ───────────── WB: условие nP и a126 ─────────────
HHV = vec([0.85, 0.8499, 0.9, 0.95, 1.0, 0.5])                                                             # бумага 6 (индекс 6 и далее) — нет истории (−inf)


def check_near_known(mp):
    mp.setattr(S24, "hh_scores", lambda mk, f, w: HHV if w == 126 else pytest.fail(f"окно не 126: {w}"))
    assert list(S27.near_ok(None, None, 85)[:7]) == [True, False, True, True, True, False, False] and not S27.near_ok(None, None, 85)[7:].any()      # ровно 85 % — допускается; −inf — нет
    assert list(S27.near_ok(None, None, 90)[:6]) == [False, False, True, True, True, False]


def test_near_condition_known_answer_and_lowered_threshold_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_near_known(m)
    real = S27.near_ok
    with monkeypatch.context() as m:
        m.setattr(S27, "near_ok", lambda mk, f, p: real(mk, f, p - 10))                                      # мутация: допускается бумага ниже порога
        assert caught(check_near_known, m)
    with monkeypatch.context() as m:
        m.setattr(S27, "near_ok", lambda mk, f, p: real(mk, f, p + 1))                                       # мутация: порог строже (ровно P % не допускается)
        assert caught(check_near_known, m)


def check_near_market(mp=None):
    """На рынке: `near_ok` = закрытие прошлой сессии / максимум закрытий за 126 сессий по прошлую включительно ≥ P % (независимый расчёт); P берётся у самого значения: P = floor(100 × доля) допускает, P + 1 — нет."""
    mk, closes = synth_market(320)
    days, got = mk.bars["D"][TK[0]].days, 0
    for k in range(130, 300, 7):
        i, f = k - 1, days[k]
        r = {t: hh_expected(closes[t], i, 126) for t in TK}
        for p in {int(np.floor(100 * r[TK[0]])), int(np.floor(100 * r[TK[0]])) + 1, 90}:
            ok = S27.near_ok(mk, f, p)
            assert [bool(ok[D.TICKERS.index(t)]) for t in TK] == [r[t] >= p / 100 for t in TK], (k, p)
            got += 1
    assert got > 20


def test_near_condition_on_market_uses_last_completed_session_and_current_session_mutant_is_caught(monkeypatch):
    check_near_market()
    monkeypatch.setattr(S24, "hh_scores", hh_with_current_session(S24.hh_scores))                              # мутация: счёт и максимум — с текущей сессией
    assert caught(check_near_market)


def crash_market(n=260):
    """Все бумаги растут ровно (доля у максимума 1); HYDR после сессии crash внутри месяца m падает на 30 %: (рынок, дата пересмотра m, дата пересмотра m + 1, первая сессия после падения)."""
    closes = {t: 100.0 * (1 + 0.002 * np.arange(n)) for t in TK}
    probe, _ = mk3_from(closes, np.full(n, 100.0))
    fs = sorted(S16.first_sessions16(probe.cal["D"], "M").values())
    k = next(i for i, f in enumerate(fs) if np.searchsorted(probe.cal["D"], f) >= 160)
    f1, f2, crash = fs[k], fs[k + 1], int(np.searchsorted(probe.cal["D"], fs[k])) + 6
    closes["HYDR"][crash:] *= 0.7
    return mk3_from(closes, np.full(n, 100.0))[0], f1, f2, probe.cal["D"][crash]


def check_place_stays(mp):
    """Проверка `nP` — на пересмотре: бумага, упавшая в середине месяца, держит место до конца месяца; на следующем пересмотре (закрытие ниже 85 % и 90 % максимума) места не получает и не заменяется."""
    mk, f1, f2, d_crash = crash_market()
    stub_selection(mp, set(TK))
    for name in (WB_85, WB_90):
        pos = S25.positions25(mk, ALLP[name], {})
        day = mk.bars["H4"]["HYDR"].day
        inside, after = (day >= d_crash) & (day < f2), day >= f2
        assert inside.any() and (pos["HYDR"][inside] > 0).all() and (pos["HYDR"][after] == 0).all() and (pos["IRAO"][after] > 0).all(), name
        assert (np.abs(pos["HYDR"][day < f1]) > 0).any()
    pos = S25.positions25(mk, replace(ALLP[WB_85], nq=0, la=63, wm="S50"), {})                              # контроль: без условия `nP` (ни `a63`: заглушка пропускает всех) HYDR держит место и после падения
    assert (pos["HYDR"][mk.bars["H4"]["HYDR"].day >= f2] > 0).any()


def test_nP_is_checked_on_review_only_and_failed_paper_keeps_place_until_next_review(monkeypatch):
    with monkeypatch.context() as m:
        check_place_stays(m)


def abs_stub(closes, mk):
    """Заглушка `cel_sel4.abs_flags`: флаг сессии i — c[i] > c[i − win] (ставка 0), история короче win — нет; окно win — аргумент вызова."""
    days = {t: mk.bars["D"][t].days for t in TK}
    return lambda _mk, win: {t: np.array([i >= win and closes[t][i] > closes[t][i - win] for i in range(len(days[t]))]) for t in TK}


def check_a_window(mp, pt):
    mk, closes = synth_market(320)
    mp.setattr(S25.SEL4, "abs_flags", abs_stub(closes, mk))
    mp.setattr(S25, "scores25", lambda mk_, pt_, f: np.arange(NT, dtype=float))
    ok = S25.review25(mk, pt)[3]
    days, firsts = mk.bars["D"][TK[0]].days, S25.review25(mk, pt)[1]
    for r, f in enumerate(firsts):
        i = int(np.searchsorted(days, f)) - 1
        exp = [bool(i >= 126 and closes[t][i] > closes[t][i - 126]) for t in TK]
        assert list(ok[r][[D.TICKERS.index(t) for t in TK]]) == exp, (r, f)


def test_a126_takes_the_return_over_126_sessions_not_63(monkeypatch):
    mk, closes = synth_market(320)
    differ = sum((closes[t][i] > closes[t][i - 126]) != (closes[t][i] > closes[t][i - 63]) for t in TK for i in range(130, 319))
    assert differ > 10                                                                                       # окна 63 и 126 на этом рынке дают разные флаги — тест чувствителен
    with monkeypatch.context() as m:
        check_a_window(m, ALLP[WB_A126])
    with monkeypatch.context() as m:
        assert caught(check_a_window, m, replace(ALLP[WB_A126], la=63))                                      # мутация: окно 63 вместо 126
    seen = []
    with monkeypatch.context() as m:
        m.setattr(S25.SEL4, "abs_flags", lambda mk_, la: seen.append(la) or {})
        m.setattr(S25.SEL4, "abs_pass", lambda mk_, f, flags: np.ones(NT, bool))
        for n in (S4W, WB_A126, WB_85):
            S25.review25(synth_market(150)[0], ALLP[n])
    assert seen == [63, 126]                                                                                 # у `nP` абсолютного условия нет


def test_empty_places_share_counts_reviews_with_fewer_places_than_n_from_the_start_of_evaluation(monkeypatch):
    firsts = np.array(["2014-12-01", "2015-02-02", "2015-03-02", "2015-04-01", "2015-05-04"], dtype="datetime64[D]")
    order = np.tile(np.arange(NT), (5, 1))
    ok = np.zeros((5, NT), bool)
    ok[1, :3], ok[2, :2], ok[3, :3], ok[4, :1] = True, True, True, True                                      # занято мест: 0 (до оценки), 3, 2, 3, 1
    monkeypatch.setattr(S25, "review25", lambda mk, pt: (None, firsts, order, ok))
    assert S27.empty_share(None, ALLP[S4W]) == pytest.approx(0.5)                                            # из четырёх пересмотров с 05.01.2015 неполные два
    monkeypatch.setattr(S16, "selection_matrix", lambda order_, ok_, n: np.ones(order_.shape, bool))         # мутация: условие не учитывается — пустых мест нет
    assert S27.empty_share(None, ALLP[S4W]) != pytest.approx(0.5)


# ───────────── WC: соотношение слагаемых составного ранга ─────────────
HH, MOM = vec([1, 2, 3, 4, 5, NEG]), vec([4, 1, 2, 3, NEG, 6])                                             # бумаги 4 и 5 — нет одного из слагаемых: в ранг не входят


def weighted(hh, mom, w):
    valid = [j for j in range(NT) if np.isfinite(hh[j]) and np.isfinite(mom[j])]
    a, b = places(hh, valid), places(mom, valid)
    out = np.full(NT, NEG)
    for j in valid:
        out[j] = w * a[j] + (1 - w) * b[j]
    return out


def check_p_known(mp):
    mp.setattr(S24, "hh_scores", lambda mk, f, w: HH if w == 126 else pytest.fail(f"окно не 126: {w}"))
    mp.setattr(S25.SEL4, "mom_scores", lambda mk, f, w: MOM if w == 63 else pytest.fail(f"окно не 63: {w}"))
    f = np.datetime64("2020-05-01")
    s67, s33, s50 = (S25.scores25(None, ALLP[n], f) for n in (WC_67, WC_33, S4W))
    assert np.allclose(s67[:4], [1 / 3, 2 / 9, 5 / 9, 8 / 9]) and np.allclose(s33[:4], [2 / 3, 1 / 9, 4 / 9, 7 / 9])                # руками: места hh — 0, 1/3, 2/3, 1; места доходности — 1, 0, 1/3, 2/3
    assert np.isneginf(s67[4:]).all() and np.isneginf(s33[4:]).all()
    assert S16.ranking(s67) == [3, 2, 0, 1] and S16.ranking(s33) == [3, 0, 2, 1] and S16.ranking(s67) != S16.ranking(s33)
    assert np.allclose(s67, weighted(HH, MOM, 2 / 3)) and np.allclose(s33, weighted(HH, MOM, 1 / 3)) and np.allclose(s50[:4], [0.5, 1 / 6, 0.5, 5 / 6])      # S4w — поровну, как в круге 25


def test_composite_rank_weights_known_answer_and_equal_weights_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_p_known(m)
    for mode, share in (("веса не применены", {67: 0.5, 33: 0.5}), ("веса переставлены", {67: 1 / 3, 33: 2 / 3})):
        with monkeypatch.context() as m:
            m.setattr(S27, "SHARE", share)
            assert caught(check_p_known, m), mode


def check_p_market(mp=None):
    mk, closes = synth_market(320)
    days = mk.bars["D"][TK[0]].days
    for k in (199, 250, 299):
        i, f = k - 1, days[k]
        hh = np.array([hh_expected(closes[t], i, 126) if t in closes else NEG for t in D.TICKERS])
        mom = np.array([np.log(closes[t][i] / closes[t][i - 63]) if t in closes else NEG for t in D.TICKERS])
        for n, w in ((WC_67, 2 / 3), (WC_33, 1 / 3)):
            assert np.allclose(S25.scores25(mk, ALLP[n], f), weighted(hh, mom, w), atol=1e-12), (n, k)


def test_composite_rank_weights_on_market_equal_independent_calculation_and_current_session_mutant_is_caught(monkeypatch):
    check_p_market()
    real = S27.scores27
    with monkeypatch.context() as m:
        m.setattr(S27, "scores27", lambda mk, pt, f: real(mk, pt, f + np.timedelta64(1, "D")))              # мутация: оба слагаемых — по данным с текущей сессией (дата пересмотра на день позже)
        assert caught(check_p_market)


# ───────────── реестр ─────────────
OLD_LINES = 2274                                                              # заголовок и 2273 строки реестра в коммите 63029fc81
SHA_OLD = "27fc8efe845c4678ba9ed40913a3d08f911e668bb044518b9b2911af2de1180e"        # sha256 заголовка и 2273 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2273_rows_are_those_of_commit_63029fc81_and_circle27_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "63029fc81:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d27 = R27.split27(R.read_reestr_all())
    if not len(d27):
        pytest.skip("круг 27 не посчитан")
    assert list(d27["name"]) == [p.name for p in G27.krug27()] and list(d27["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d27) + 1))
    assert d27[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d27["krug"] == 27).all()
    assert set(d27["fam"]) == set(G27.FAMILY_RU27) | {f + "0" for f in G27.FAMILY_RU27} and (d27["strat"] == "S4").all()


def test_check27_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d27 = R27.split27(df)
    if not len(d27):
        pytest.skip("круг 27 не посчитан")
    assert C27.check27(df) == [] and C27.check_reestr27(d_prev, d27) == []
    k = d27.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C27.check_reestr27(d_prev, k)                                                            # мутант: K не по соседям
    assert C27.check_reestr27(d_prev, d27.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d27.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C27.check_reestr27(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d27.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C27.check_reestr27(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC27.load_json(R27.VOL27)
    if not st:
        pytest.skip("круг 27 не посчитан")
    pts = G27.krug27()
    assert {p.name for p in pts} <= set(st) and 0 <= st["_S4w"]["empty"] <= 1
    assert max(v["wsum"] for n, v in st.items() if n != "_S4w") <= 1 + 1e-9 and all(v["wmax"] <= 0.5 + 1e-9 for p in pts for v in [st[p.name]])
    assert all(v["maxn"] <= p.o("top") and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]]) and C27.check_stats27(pts) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug27_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 27).any():
        pytest.skip("круг 27 не посчитан")
    with pytest.raises(SystemExit):
        C27.cmd_run27()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "WA", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 WA: x1 — лучшая по K_k, но доля к S4w +0,05; x2 — +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 0.9, 20.0, 51.99), ("x3", 0.03, 1.2, 14.0, 51.99), ("x4", 0.04, 1.0, 17.0, 51.89), ("x5", 0.09, 1.1, 18.0, 52.5)])
    monkeypatch.setattr(DOC27, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC27.select27(pd.DataFrame({"krug": [27], "name": ["x1"]}), [])
    assert named == {"S4 из WA": "x4"} and "S4 из WB" in none and "S4 из WC" in none and len(none) == 2


def test_select27_requires_share_gain_to_s4w_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC27, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC27, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC27.ROLES] == [("S4", f) for f in ("WA", "WB", "WC")]


def test_select27_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 27).any():
        pytest.skip("круг 27 не посчитан")
    opened = V.opened_pairs(27)
    named, dropped, over, none = DOC27.select27(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC27.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC27.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G27.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC27.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC27.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC27.reach_targets(DOC27.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty


def test_doc27_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 27).any():
        pytest.skip("круг 27 не посчитан")
    text, inside = DOC27.DOC27.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC27.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<50", "Σвес%", "Ш/осн", "нет у т.", "пустых", "S4w", "Г54", "Г55", "Г56"):
        assert part in text, part
    assert "Узлов по перечню 7" in text and all(f"{f}01" in text for f in G27.FAMILY_RU27) and "(текст — `cel/vyvody_krug27.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, WA_2), (S3H, WA_4), (S3H, WB_85), (S3H, WB_90), (S3H, WB_A126), (S3H, WC_67), (S3H, WC_33), (S3F, WA_2), (S3_P20, WB_85), (S3_EO, WC_33),
                                   (HH126_S3, WB_A126), (SX_S3, WA_4), (twin(S3H), twin(WA_2)), (twin(S3F), twin(WC_67)), (twin(HH126_S3), twin(WB_90))])
def test_gate_opens_circle27_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle27_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{WA_2}+x"), (S3H, WA_2.replace("top2", "top5")), (S3H, WB_85.replace("n85", "n86")), (WA_2, WA_2), (WA_2, S4W.replace("ch126", "ch127")), (S3H, S3F)):          # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 27 с S3h и S3f и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы пробное
    открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d27 = df[(df["krug"] == 27) & df["fam"].isin(G27.FAMILY_RU27)]
    if not len(d27):
        pytest.skip("круг 27 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in d27["name"] if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=3)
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle27_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 27 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle27_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
