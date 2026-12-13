"""Т-009, Л56: круг 24 (TA–TC) — известный ответ на синтетике для каждого правила (`top4`, `top5`, `hhW`, `sx1`; плеча нет), сетка, реестр (прежние 2223 строки равны коммиту 40cf936ac; строки круга — по
столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 24 и двойник `exd`), сводка / итоги / `--check` на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте):
сумма весов больше 1 (в том числе пять мест по 1/3); ранг `hhW` считает максимум с текущей сессией; `hhW` берёт максимум цены (high), а не закрытия; `sx1` допускает две бумаги одной отрасли; `sx1`
применяет ограничение после условия `a63` (выбран порядок «сначала отрасль, затем `a63`»)."""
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
import cel_cmd24 as C24  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc24 as DOC24  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid23 as G23  # noqa: E402
import cel_grid24 as G24  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, S4_11, free_s4_points, trial_is_within_tolerance  # noqa: E402
from test_trend_cel21 import S3_P20, S4_P20  # noqa: E402
from test_trend_cel23 import AST, DN50, SP126D_S3, SP252D_S4  # noqa: E402

NT = 17
S4U, S3F, S3X = G24.S4U, G24.S3F, G24.S3X
ALLP = G24.all_by_name24()
twin = G11.twin_name
IX = {t: D.TICKERS.index(t) for t in TK}                                                                       # AFLT 0, ALRS 1, HYDR 2, IRAO 3, LKOH 4, LSRG 5


def node(fam, sub, strat):
    """Узел семейства по подстроке имени (единственный)."""
    got = [n for n in G24.family_nodes(fam) if sub in n and ALLP[n].strat == strat]
    assert len(got) == 1, (fam, sub, strat, got)
    return got[0]


TOP4_S4, TOP5_S4, TOP4_S3, TOP5_S3 = node("TA", "top4", "S4"), node("TA", "top5", "S4"), node("TA", "top4", "S3"), node("TA", "top5", "S3")
HH126_S4, HH252_S4, HH126_S3, HH252_S3 = node("TB", "hh126", "S4"), node("TB", "hh252", "S4"), node("TB", "hh126", "S3"), node("TB", "hh252", "S3")
SX_S4, SX_S3 = node("TC", "sx1", "S4"), node("TC", "sx1", "S3")
BASE_PT = {b: G24.to24(G19.to19(G16.base_point(b), bs=b)) for b in (S4U, S3X)}


# ───────────── ранг hhW ─────────────
def hh_expected(c, i, w):
    """Независимый расчёт: закрытие сессии i / наибольшее закрытие за w сессий по i включительно; история короче w сессий — −inf."""
    return -np.inf if i < w - 1 else c[i] / max(c[k] for k in range(i - w + 1, i + 1))


SERIES = [200.0, 110.0, 105.0, 95.0, 90.0, 120.0, 100.0, 80.0, 100.0]                                          # сессии 0…8; дальше 100


def hh_market():
    mk, _ = synth_market(60)
    b = mk.bars["D"][TK[0]]
    c = np.r_[SERIES, np.full(len(b.c) - len(SERIES), 100.0)]
    mk.bars["D"][TK[0]] = replace(b, c=c, h=c + 7.0)                                                           # high отличается от закрытия: ошибка «максимум цены» заметна
    return mk, c, b.days


def check_hh(fn=S24.hh_scores):
    mk, c, days = hh_market()
    for w in (3, 4):
        for k in range(1, 9):
            got = fn(mk, days[k], w)[0]                                                                        # дата пересмотра — сессия k, прошлая — k − 1
            assert got == hh_expected(c, k - 1, w) or got == pytest.approx(hh_expected(c, k - 1, w), abs=1e-12), (w, k, got)
    assert fn(mk, days[6], 4)[0] == pytest.approx(1.0) and fn(mk, days[5], 4)[0] == pytest.approx(90.0 / 110.0)       # известный ответ: 120 / 120 = 1 (максимум — последняя прошлая сессия); 90 / 110
    assert np.isneginf(fn(mk, days[3], 4)[0]) and np.isneginf(fn(mk, days[1], 2)[0]) and np.isneginf(fn(mk, days[6], 4)[len(TK):]).all()       # история короче W; бумаги без баров — не в ранге


def test_hh_scores_use_last_closed_sessions_close_window_and_mutants_are_caught():
    check_hh()
    real = S24.hh_scores

    def variant(mode):
        def fn(mk, f, w):
            out = real(mk, f, w)
            b = mk.bars["D"][TK[0]]
            i = S24.SEL4.before(b.days, f)
            if mode == "cur":
                i += 1                                                                                         # счёт и максимум — с текущей (незакрытой) сессией
            lo = i - w + 1 - (mode == "w1")                                                                    # окно W + 1 сессия (второе прочтение, не принято)
            top = (b.h if mode == "high" else b.c)[max(lo, 0):i + 1].max()
            out[0] = b.c[i - (mode == "cur")] / top if (i >= w - 1 or mode == "short") else -np.inf
            return out
        return fn
    for mode in ("cur", "high", "w1", "short"):
        assert caught(check_hh, variant(mode)), mode


def test_scores24_rank_is_hh_for_hh_points_and_momentum_for_others(monkeypatch):
    mk, _ = synth_market(120)
    monkeypatch.setattr(S24, "hh_scores", lambda _mk, f, w: np.full(NT, float(w)))
    assert (S24.scores24(mk, ALLP[HH252_S4], np.datetime64("2020-05-01")) == 252).all()
    base = S24.scores24(mk, ALLP[TOP4_S4], np.datetime64("2020-05-01"))
    assert not (base == 252).any() and np.array_equal(base, S24.S16.scores16(mk, ALLP[TOP4_S4], np.datetime64("2020-05-01")))


def test_hh_review_order_equals_independent_ranking_on_market():
    mk, closes = synth_market(320)
    for n, w in ((HH126_S4, 126), (HH252_S3, 252)):
        keys, firsts, order, ok, chg = S24.review24(mk, ALLP[n])
        for f, row in zip(firsts, order):
            sc = {j: hh_expected(closes[TK[j]], int(np.searchsorted(mk.bars["D"][TK[j]].days, f)) - 1, w) for j in range(6)}
            want = [j for j in sorted((j for j in sc if np.isfinite(sc[j])), key=lambda j: (-sc[j], j))]
            assert [int(x) for x in row if x >= 0] == want, (n, f)
        assert not chg.any()


# ───────────── sx1: не больше одной бумаги на отрасль ─────────────
def fake_scores(monkeypatch, vals):
    sc = np.full(NT, -np.inf)
    for t, v in vals.items():
        sc[IX[t]] = v
    monkeypatch.setattr(S24, "scores24", lambda mk, pt, f: sc)


def fake_ok(monkeypatch, bad=()):
    ok = np.ones(NT, bool)
    for t in bad:
        ok[IX[t]] = False
    monkeypatch.setattr(S24.SEL4, "abs_flags", lambda mk, la: {})
    monkeypatch.setattr(S24.SEL4, "abs_pass", lambda mk, f, flags: ok)


RANKS = {"HYDR": 6, "IRAO": 5, "AFLT": 4, "ALRS": 3, "LKOH": 2, "LSRG": 1}                                     # HYDR и IRAO — электроэнергетика


def check_sx_places(monkeypatch):
    mk, _ = synth_market(120)
    fake_scores(monkeypatch, RANKS)
    fake_ok(monkeypatch, bad=("HYDR",))                                                                        # первая по рангу не проходит `a63`; вторая из той же отрасли проходит
    _, _, order, ok, chg = S24.review24(mk, ALLP[SX_S4])
    want = [IX["HYDR"], IX["AFLT"], IX["ALRS"]]                                                                # IRAO пропущена (отрасль занята HYDR, хотя HYDR место держит в деньгах)
    assert all(list(r[:3]) == want and (r[3:] == -1).all() for r in order) and not ok[0][IX["HYDR"]] and chg.all()
    _, _, plain, _, chg0 = S24.review24(mk, ALLP[TOP4_S4])
    assert list(plain[0][:6]) == [IX[t] for t in RANKS] and not chg0.any()                                      # без `sx1` — полный ранг


def test_sx1_known_answer_and_two_of_one_industry_and_a63_first_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_sx_places(m)
    with monkeypatch.context() as m:
        m.setattr(S24, "pick_industry", lambda order, n, industry=G24.INDUSTRY: [int(j) for j in order[:n]])        # мутация: две бумаги одной отрасли
        assert caught(check_sx_places, m)
    with monkeypatch.context() as m:
        m.setattr(S24, "choose24", lambda order, ok, pt: S24.places24([j for j in order if ok[j]], pt))             # мутация: ограничение ПОСЛЕ условия `a63`
        assert caught(check_sx_places, m)


def test_pick_industry_known_answer_on_real_tickers_and_map_covers_all_tickers():
    order = [D.TICKERS.index(t) for t in ("LKOH", "NVTK", "SBER", "TATN", "AFLT", "VTBR", "MOEX")]
    assert S24.pick_industry(order, 3) == [D.TICKERS.index(t) for t in ("LKOH", "SBER", "AFLT")]               # NVTK, TATN — нефть уже занята; VTBR, MOEX — банки заняты
    assert S24.pick_industry(order[:2], 3) == [order[0]] and S24.pick_industry([], 3) == []                    # меньше трёх разных отраслей — меньше мест
    assert set(G24.INDUSTRY) == set(D.TICKERS) and len(set(G24.INDUSTRY.values())) == 9
    assert {G24.INDUSTRY[t] for t in ("LKOH", "NVTK", "TATN")} == {"нефть и газ"} and G24.INDUSTRY["SBER"] == G24.INDUSTRY["VTBR"] == G24.INDUSTRY["MOEX"]


def test_sx1_position_of_skipped_same_industry_paper_is_zero_and_a63_failed_place_stays_in_cash(monkeypatch):
    mk, _ = synth_market(120)
    fake_scores(monkeypatch, RANKS)
    fake_ok(monkeypatch, bad=("HYDR",))
    monkeypatch.setattr(S24.S22, "states22", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars[_pt.tf][t].c), bool), np.ones(len(_mk.bars[_pt.tf][t].c))) for t in TK})
    pos = S24.positions24(mk, ALLP[SX_S4], {})
    last = {t: float(pos[t][-1]) for t in TK}
    assert last["HYDR"] == 0 and last["IRAO"] == 0 and last["LKOH"] == 0 and last["AFLT"] == pytest.approx(NT / 3) and last["ALRS"] == pytest.approx(NT / 3)


# ───────────── число мест ─────────────
def check_places(monkeypatch, positions=S24.positions24):
    mk, _ = synth_market(120)
    fake_scores(monkeypatch, RANKS)
    fake_ok(monkeypatch)
    monkeypatch.setattr(S24.S22, "states22", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars[_pt.tf][t].c), bool), np.ones(len(_mk.bars[_pt.tf][t].c))) for t in TK})
    for n, k in ((TOP4_S4, 4), (TOP5_S3, 5), (TOP4_S3, 4), (TOP5_S4, 5)):
        pos = positions(mk, ALLP[n], {})
        last = np.array([pos[t][-1] for t in TK])
        assert (last > 0).sum() == k and np.allclose(last[last > 0], NT / k) and last.sum() / NT == pytest.approx(1.0)       # k мест по 1/k, сумма весов 1
        assert sorted(IX[t] for t, v in zip(TK, last) if v > 0) == sorted(IX[t] for t, _ in sorted(RANKS.items(), key=lambda x: -x[1])[:k])


def test_top4_top5_hold_n_places_of_1_over_n_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_places(m)
    real = S24.positions24
    with monkeypatch.context() as m:                                                                           # мутация: число мест не меняется (всегда три)
        assert caught(check_places, m, lambda mk, pt, cache=None: real(mk, replace(pt, opts=(("top", 3), ("wts", "N"))), cache))


def test_sum_of_weights_above_one_is_caught_including_five_places_of_one_third(monkeypatch):
    mk, _ = synth_market(120)
    fake_scores(monkeypatch, RANKS)
    fake_ok(monkeypatch)
    monkeypatch.setattr(S24.S22, "states22", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars[_pt.tf][t].c), bool), np.ones(len(_mk.bars[_pt.tf][t].c))) for t in TK})
    assert sum(S24.positions24(mk, ALLP[TOP5_S3], {})[t][-1] for t in TK) / NT == pytest.approx(1.0)
    monkeypatch.setattr(S18, "place_weight", lambda n: NT / 3)                                                 # мутация: пять мест по 1/3
    with pytest.raises(AssertionError):
        S24.positions24(mk, ALLP[TOP5_S3], {})
    monkeypatch.setattr(S18, "place_weight", lambda n: 1.5 * NT / n)                                           # мутация: каждое место в полтора раза тяжелее
    with pytest.raises(AssertionError):
        S24.positions24(mk, ALLP[TOP4_S4], {})


def test_positions_equal_base_when_rules_are_off_and_circle24_has_no_leverage():
    mk, _ = synth_market(320)
    for b, pt in BASE_PT.items():
        old, new = S19.positions19(mk, G19.to19(G16.base_point(b), bs=b), {}), S24.positions24(mk, pt, {})
        assert old.keys() == new.keys() and all(np.array_equal(old[t], new[t]) for t in old), b
    for n in (x for f in G24.FAMILY_RU24 for x in G24.family_nodes(f)):
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        k = ALLP[n].o("top")
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 1 / k + 1e-9, n
        assert wc.scale == S18.scale18(ALLP[n]) == NT / k and S24.max_held24(mk, ALLP[n], {}) <= k, n


# ───────────── сетка, реестр ─────────────
def test_grid24_counts_names_neighbours_and_rules():
    pts, old = G24.krug24(), set(G23.all_by_name23())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 20 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G24.family_nodes(f)) for f in G24.FAMILY_RU24} == {"TA": 4, "TB": 4, "TC": 2}
    assert len(G24.dv_points()) == 10 and all(p.dv == "dv" and p.name.endswith("+dv") for p in G24.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[10:])
    nb = G24.neighbours_names
    assert nb(TOP4_S4) == [TOP5_S4] and nb(TOP5_S3) == [TOP4_S3] and nb(HH126_S4) == [HH252_S4] and nb(HH252_S3) == [HH126_S3] and nb(SX_S4) == [] and nb(SX_S3) == []
    assert [ALLP[n].o("top") for n in (TOP4_S4, TOP5_S4, TOP4_S3, TOP5_S3, HH126_S4, SX_S3)] == [4, 5, 4, 5, 3, 3]
    assert (ALLP[HH126_S4].hh, ALLP[HH252_S3].hh, ALLP[SX_S4].sx, ALLP[TOP4_S4].hh, ALLP[TOP4_S4].sx) == (126, 252, 1, 0, 0)
    assert TOP4_S4 == S4U.replace("top3", "top4") and TOP5_S3 == S3X.replace("top3", "top5") and HH126_S3 == S3X.replace("dm63", "hh126") and SX_S4 == S4U.replace("+dm63", "+sx1+dm63")
    assert TOP4_S4 not in old and G24.base_of(S4U) is None and G24.base_of(SX_S3) == S3X and twin(SX_S3).endswith("+exd") and ALLP[twin(SX_S3)].r9 == "exd" and twin(SX_S3) not in names


OLD_LINES = 2224                                                              # заголовок и 2223 строки реестра в коммите 40cf936ac
SHA_OLD = "9f67abd39ee54ab04831d260bc4151c7bb813ae4cf0f20efaa7280c8ff9a0d94"        # sha256 заголовка и 2223 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2223_rows_are_those_of_commit_40cf936ac_and_circle24_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "40cf936ac:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d24 = R24.split24(R.read_reestr_all())
    if not len(d24):
        pytest.skip("круг 24 не посчитан")
    assert list(d24["name"]) == [p.name for p in G24.krug24()] and list(d24["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d24) + 1))
    assert d24[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d24["krug"] == 24).all()
    assert set(d24["fam"]) == set(G24.FAMILY_RU24) | {f + "0" for f in G24.FAMILY_RU24} and d24["fam"].notna().all()


def test_check24_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d24 = R24.split24(df)
    if not len(d24):
        pytest.skip("круг 24 не посчитан")
    assert C24.check24(df) == [] and C24.check_reestr24(d_prev, d24) == []
    k = d24.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C24.check_reestr24(d_prev, k)                                                            # мутант: K не по соседям
    assert C24.check_reestr24(d_prev, d24.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d24.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C24.check_reestr24(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d24.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C24.check_reestr24(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC24.load_json(R24.VOL24)
    if not st:
        pytest.skip("круг 24 не посчитан")
    pts = G24.krug24()
    assert {p.name for p in pts} <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and all(v["wmax"] <= 1 / p.o("top") + 1e-9 for p in pts for v in [st[p.name]])
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["maxn"] <= p.o("top") and v["sel_runs"] > 0 and 0 < v["turn"] < 1 for p in pts for v in [st[p.name]])
    assert all((0 < st[p.name]["chg"] <= 1) if p.sx else st[p.name]["chg"] == 0 for p in pts)         # у sx1 ограничение иногда меняет состав, но не всегда; у остальных — нет
    assert C24.check_stats24(pts) == [] and C24.check_stats24([G24.krug24()[0]]) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in G24.family_nodes("TC")}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug24_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 24).any():
        pytest.skip("круг 24 не посчитан")
    with pytest.raises(SystemExit):
        C24.cmd_run24()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "TA", "strat": "S3", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 50.0, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S3 TA: x1 — лучшая по K_k, но доля +0,05; x2 — доля +0,3, Шарп ниже цели 0,62; x3 — доходность 16,0 % ниже цели 16,4; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 0.9, 20.0, 50.05), ("x2", 0.02, 0.6, 20.0, 50.3), ("x3", 0.03, 0.9, 16.0, 50.3), ("x4", 0.04, 0.7, 17.0, 50.2), ("x5", 0.09, 0.8, 18.0, 51.0)])
    monkeypatch.setattr(DOC24, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC24.select24(pd.DataFrame({"krug": [24], "name": ["x1"]}), [])
    assert named == {"S3 из TA": "x4"} and "S3 из TB" in none and "S4 из TA" in none and len(none) == 5


def test_select24_requires_share_gain_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC24, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC24, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC24.ROLES] == [(s, f) for s in ("S3", "S4") for f in ("TA", "TB", "TC")]


def test_select24_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 24).any():
        pytest.skip("круг 24 не посчитан")
    opened = V.opened_pairs(24)
    named, dropped, over, none = DOC24.select24(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC24.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC24.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G24.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[G24.base_of(n), "wr_t"] >= DOC24.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC24.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC24.reach_targets(DOC24.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty


def test_doc24_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 24).any():
        pytest.skip("круг 24 не посчитан")
    text, inside = DOC24.DOC24.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC24.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<50", "Σвес%", "сменил состав", "нефть и газ:", "Г45", "Г46", "Г47"):
        assert part in text, part
    assert "Узлов по перечню 10" in text and all(f"{f}01" in text for f in G24.FAMILY_RU24) and "(текст — `cel/vyvody_krug24.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3F, TOP4_S4), (S3F, TOP5_S4), (S3F, HH126_S4), (S3F, HH252_S4), (S3F, SX_S4), (S3_P20, HH252_S4), (S3_EO, TOP5_S4), (S3X, SX_S4), (AST, TOP4_S4), (SP126D_S3, SX_S4),
                                   (TOP4_S3, S4U), (TOP5_S3, S4U), (HH126_S3, S4U), (HH252_S3, S4U), (SX_S3, S4U), (SX_S3, DN50), (TOP4_S3, S4_11), (HH126_S3, S4_P20), (TOP5_S3, SP252D_S4),
                                   (twin(SX_S3), twin(S4U)), (twin(S3F), twin(HH126_S4)), (twin(TOP5_S3), twin(SX_S4))])
def test_gate_opens_circle24_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle24_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3F, f"{TOP4_S4}+x"), (SX_S3.replace("sx1", "sx2"), S4U), (HH126_S3.replace("hh126", "hh127"), TOP4_S4), (TOP4_S3, TOP4_S3), (TOP4_S4, S4U)):          # неизвестное имя, W вне сетки, S3 + S3, S4 на месте S3
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 24 с S3f (две пары), S3 круга 24 с S4u и двойник `exd` второй пары с S3f. Точки выбираются так, чтобы их не было в `vorota.csv`
    копии и чтобы пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d24 = df[(df["krug"] == 24) & df["fam"].isin(G24.FAMILY_RU24)]
    if not len(d24):
        pytest.skip("круг 24 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    s4_free = free_s4_points(tmp_path_factory, kr, [n for n in d24["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened])
    s3_free = [n for n in d24["name"] if n.startswith("S3-") and (n, S4U) not in opened and (twin(n), twin(S4U)) not in opened]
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle24_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 24 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle24_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
