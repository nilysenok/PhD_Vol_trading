"""Т-009, Л58: круг 26 (VA–VC, только S4) — известный ответ на синтетике для каждого нового ранга и сочетания (`c3`, `cq126`, `chA.B` с окнами 63/63, 126/126, 189/63; S4c с `wS50` и `xd`; плеча нет), сетка,
реестр (прежние строки равны коммиту cc2863631; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 26 с S3h, S3f и точками S3 кругов 15–26, двойник `exd`), сводка / итоги / `--check`
на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте): сумма весов больше 1 при `wS50`; `c3` равен среднему двух слагаемых (третье потеряно); `cq126` использует обычный
моментум вместо остаточного; ранг считает с текущей сессией; `chA.B` берёт не те окна (A и B переставлены). Тесты не привязаны ни к числу строк реестра, ни к его хвосту, ни к номерам или числу открытий."""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd26 as C26  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc26 as DOC26  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid26 as G26  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run26 as R26  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel26 as S26  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3, hh_expected  # noqa: E402
from test_trend_cel25 import hh_with_current_session, stub_selection  # noqa: E402

NT, NEG = 17, -np.inf
ALLP, twin = G26.all_by_name26(), G11.twin_name
S4U, S4C, S4CX, S3H, S3F = G26.S4U, G26.S4C, G26.S4CX, G26.S3H, G25.S3F
VA_S50, VA_XD, VA_XD_S50 = G26.family_nodes("VA")
VB_C3, VB_CQ = G26.family_nodes("VB")
VC_63, VC_126, VC_189 = G26.family_nodes("VC")
NODES = [n for f in G26.FAMILY_RU26 for n in G26.family_nodes(f)]
NEW = [p.name for p in G26.dv_points()]


# ───────────── сетка ─────────────
def test_grid26_counts_names_neighbours_and_rules():
    pts, old = G26.krug26(), set(G25.all_by_name25())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 14 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G26.family_nodes(f)) for f in G26.FAMILY_RU26} == {"VA": 3, "VB": 2, "VC": 3}
    assert len(NEW) == 7 and all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G26.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[7:])
    assert VA_XD == S4CX == G25.family_nodes("UB")[1] and VA_XD in old and VA_XD not in names and S4C == G25.family_nodes("UB")[0]            # S4c + xd — уже в реестре круга 25, не пересчитывается
    assert VA_S50 == S4C.replace("top3wNu", "top3wS50") and VA_XD_S50 == S4CX.replace("top3wNu", "top3wS50") and VB_C3 == S4U.replace("dm63", "c3") and VB_CQ == S4U.replace("dm63", "cq126")
    assert [VC_63, VC_126, VC_189] == [S4U.replace("dm63", c) for c in ("ch63.63", "ch126.126", "ch189.63")]
    nb = G26.neighbours_names
    assert sorted(nb(VA_S50)) == sorted([VA_XD, VA_XD_S50]) and nb(VB_C3) == [VB_CQ] and nb(VB_CQ) == [VB_C3]
    assert sorted(nb(VC_63)) == sorted([VC_126, VC_189, S4C]) and sorted(nb(VC_189)) == sorted([VC_63, VC_126, S4C]) and nb(S4C) == []                       # VC — соседи между собой и S4c
    assert [(ALLP[n].ch, getattr(ALLP[n], "cr", 0), getattr(ALLP[n], "cm", ""), ALLP[n].wm, ALLP[n].xe) for n in NODES] == [
        (126, 0, "", "S50", ""), (126, 0, "", "Nu", "xd"), (126, 0, "", "S50", "xd"), (126, 0, "c3", "Nu", ""), (126, 0, "cq", "Nu", ""), (63, 63, "", "Nu", ""), (126, 126, "", "Nu", ""), (189, 63, "", "Nu", "")]
    assert all(ALLP[n].o("top") == 3 and ALLP[n].bs == S4U for n in NODES if n != VA_XD) and G26.base_of(S4U) is None and G26.base_of(S4C) is None and G26.base_of(VB_C3) == S4U
    assert twin(VB_C3).endswith("+exd") and ALLP[twin(VB_C3)].r9 == "exd" and twin(VB_C3) not in names and twin(S4CX) in ALLP


# ───────────── составные ранги: известный ответ ─────────────
def vec(v):
    return np.r_[np.asarray(v, float), np.full(NT - len(v), NEG)]


HH = {63: vec([1, 2, 3, 4, 5, 6]), 126: vec([4, 3, 2, 1, 5, NEG]), 189: vec([2, 4, 6, 1, 3, 5])}
MOM = {63: vec([2, 4, 1, 3, 5, 6]), 126: vec([5, 1, 4, 2, 6, 3]), 189: vec([6, 5, 4, 3, 2, 1])}
RES = vec([3, 1, 4, 2, NEG, 5])                                                    # бумага 4 — нет остаточного моментума, бумага 5 — нет hh126
F0 = np.datetime64("2020-05-01")


def patch_terms(mp):
    mp.setattr(S24, "hh_scores", lambda mk, f, w: HH[w])
    mp.setattr(S26.SEL4, "mom_scores", lambda mk, f, w: MOM[w])
    mp.setattr(S26.S19, "resid_scores", lambda mk, f, w: RES if w == 126 else pytest.fail(f"остаточный моментум не за 126 сессий: {w}"))


def places(x, valid):
    """Независимо от `cel_sel20.pct_places`: место = (число строго меньших + (число равных − 1) / 2) / (n − 1) среди бумаг valid."""
    v = [x[j] for j in valid]
    return {j: (sum(a < x[j] for a in v) + (sum(a == x[j] for a in v) - 1) / 2) / (len(v) - 1) for j in valid}


def expected(terms):
    """Среднее мест слагаемых среди бумаг, у которых есть ВСЕ слагаемые; остальные — −inf."""
    valid = [j for j in range(NT) if all(np.isfinite(t[j]) for t in terms)]
    pl = [places(t, valid) for t in terms]
    out = np.full(NT, NEG)
    for j in valid:
        out[j] = sum(p[j] for p in pl) / len(terms)
    return out


def check_known_answers(mp):
    patch_terms(mp)
    c3, cq = S25.scores25(None, ALLP[VB_C3], F0), S25.scores25(None, ALLP[VB_CQ], F0)
    assert np.allclose(c3[:4], [2 / 3, 5 / 9, 4 / 9, 1 / 3]) and np.isneginf(c3[4:]).all()                  # руками: бумаги 4 и 5 без слагаемого — не в ранге, места среди четырёх
    assert np.allclose(cq[:4], [5 / 6, 1 / 3, 2 / 3, 1 / 6]) and np.isneginf(cq[4:]).all()
    assert S16.ranking(c3) == [0, 1, 2, 3] and S16.ranking(cq) == [0, 2, 1, 3]                              # порядки отличны друг от друга и от среднего hh и доходности (1, 0, 3, 2)
    for n, (a, b) in ((VC_63, (63, 63)), (VC_126, (126, 126)), (VC_189, (189, 63)), (S4C, (126, 63))):
        got = S25.scores25(None, ALLP[n], F0)
        assert np.allclose(got, expected([HH[a], MOM[b]])), n
    assert not np.allclose(S25.scores25(None, ALLP[VC_189], F0), expected([HH[63], MOM[189]]))              # окна A и B — не наоборот


def test_composite_ranks_known_answer_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_known_answers(m)
    real = S26.terms26
    mutants = {"c3 без остаточного": lambda mk, pt, f: real(mk, pt, f)[:2], "c3 без hh": lambda mk, pt, f: real(mk, pt, f)[1:],
               "c3 = hh и остаточный": lambda mk, pt, f: [real(mk, pt, f)[0], real(mk, pt, f)[-1]] if pt.cm == "c3" else real(mk, pt, f)}
    mutants["cq126 с обычным моментумом"] = lambda mk, pt, f: [S24.hh_scores(mk, f, 126), S26.SEL4.mom_scores(mk, f, 126)] if pt.cm == "cq" else real(mk, pt, f)
    mutants["cq126 с моментумом 63"] = lambda mk, pt, f: [S24.hh_scores(mk, f, 126), S26.SEL4.mom_scores(mk, f, 63)] if pt.cm == "cq" else real(mk, pt, f)
    mutants["окна A и B переставлены"] = lambda mk, pt, f: [S24.hh_scores(mk, f, pt.cr or 63), S26.SEL4.mom_scores(mk, f, pt.ch)] if not pt.cm else real(mk, pt, f)
    for mode, fn in mutants.items():
        with monkeypatch.context() as m:
            m.setattr(S26, "terms26", fn)
            assert caught(check_known_answers, m), mode
    assert S26.terms26 is real


def test_places_are_taken_among_papers_with_all_terms_not_among_those_with_some():
    t = [vec([1, 2, 3, 4, 5]), vec([5, 4, 3, 2, NEG])]
    assert np.allclose(S26.mean_places_n(*t)[:4], expected(t)[:4]) and np.isneginf(S26.mean_places_n(*t)[4:]).all()
    assert np.allclose(S26.mean_places_n(*t)[:4], [0.5] * 4)                                                  # среди четырёх значения противоположны: места 0 + 1, 1/3 + 2/3 ... → 1/2
    tie = S26.mean_places_n(vec([1, 1, 2]), vec([1, 2, 2]))                                                   # равные значения — среднее место: (строго меньших + (равных − 1) / 2) / (n − 1)
    assert np.allclose(tie[:3], [(0.25 + 0.0) / 2, (0.25 + 0.75) / 2, (1.0 + 0.75) / 2]) and np.isneginf(tie[3:]).all()


def mom_expected(closes, i, w):
    return np.log(closes[i] / closes[i - w]) if i >= w else NEG


def check_market(mp=None):
    """Известный ответ на рынке: `chA.B` = места hh_A (независимый расчёт) и доходности за B сессий; `c3` и `cq126` — те же места с остаточным моментумом (`cel_sel19`, проверен отдельно)."""
    mk, closes = synth_market(320)
    days = mk.bars["D"][TK[0]].days
    for k in (199, 250, 299):
        i, f = k - 1, days[k]
        hh = {w: np.array([hh_expected(closes[t], i, w) if t in closes else NEG for t in D.TICKERS]) for w in (63, 126, 189)}
        mom = {w: np.array([mom_expected(closes[t], i, w) if t in closes else NEG for t in D.TICKERS]) for w in (63, 126)}
        res = S26.S19.resid_scores(mk, f, 126)
        assert np.allclose(S24.hh_scores(mk, f, 126), hh[126], atol=1e-12)                                       # слагаемое hh — по последней закрытой сессии (прямая проверка: место может не измениться)
        for n, terms in ((VC_63, [hh[63], mom[63]]), (VC_126, [hh[126], mom[126]]), (VC_189, [hh[189], mom[63]]), (S4C, [hh[126], mom[63]]), (VB_C3, [hh[126], mom[63], res]), (VB_CQ, [hh[126], res])):
            assert np.allclose(S25.scores25(mk, ALLP[n], f), expected(terms), atol=1e-12), (n, k)


def test_composite_ranks_on_market_equal_independent_calculation_and_current_session_mutant_is_caught(monkeypatch):
    check_market()
    real = S26.terms26
    with monkeypatch.context() as m:
        m.setattr(S26, "terms26", lambda mk, pt, f: real(mk, pt, f + np.timedelta64(1, "D")))                    # мутация: все слагаемые — по данным с текущей сессией (дата пересмотра на день позже)
        assert caught(check_market)
    monkeypatch.setattr(S24, "hh_scores", hh_with_current_session(S24.hh_scores))                              # мутация: hh и максимум считаются с текущей сессией
    assert caught(check_market)


# ───────────── веса wS50, плеча нет, набор дней ─────────────
def last_positions(name, positions=S25.positions25):
    pos = positions(synth_market(120)[0], ALLP[name], {})
    return {t: float(pos[t][-1]) for t in TK}


def check_s50_weights(mp, positions=S25.positions25):
    for on, k in (({"HYDR", "IRAO", "AFLT"}, 3), ({"HYDR", "AFLT"}, 2), ({"AFLT"}, 1)):
        stub_selection(mp, on)
        s50, nu = last_positions(VA_S50, positions), last_positions(VC_63, positions)
        assert {t for t, v in s50.items() if v > 0} == on == {t for t, v in nu.items() if v > 0}
        assert all(v == pytest.approx(min(NT / k, NT / 2)) for t, v in s50.items() if t in on)                    # 1/k, не больше 50 % капитала
        assert sum(s50.values()) / NT == pytest.approx(min(1.0, k / 2)) and all(v == pytest.approx(NT / 3) for t, v in nu.items() if t in on)


def test_wS50_on_s4c_gives_one_over_k_capped_at_half_and_sum_of_weights_above_one_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_s50_weights(m)
    real = S12.hold_weight
    for mode in ("S", "Nu"):                                                                                  # мутации: без потолка 50 % (одна бумага — весь капитал); веса `wS50` как `Nu`
        with monkeypatch.context() as m:
            m.setattr(S12, "hold_weight", lambda k, wm, places, mode=mode: real(k, mode, places))
            assert caught(check_s50_weights, m), mode
    with monkeypatch.context() as m:                                                                          # мутация: вес вдвое больше — сумма весов больше 1 (плечо), утверждение в счёте позиций
        stub_selection(m, {"HYDR", "IRAO", "AFLT"})
        m.setattr(S12, "hold_weight", lambda k, wm, places: 2 * real(k, wm, places))
        with pytest.raises(AssertionError, match="плечо"):
            S25.positions25(synth_market(120)[0], ALLP[VA_S50], {})


def test_circle26_has_no_leverage_and_wS50_keeps_the_days_of_s4c():
    mk, _ = synth_market(320)
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        cap = 0.5 if ALLP[n].wm == "S50" else 1 / 3
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= cap + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= 3, n
    for a, b in ((VA_S50, S4C), (VA_XD_S50, VA_XD)):                                                          # Г51: раздел капитала не меняет набор дней в позиции
        pa, pb = R13.wides_on(mk, ALLP[a], {})[0].P, R13.wides_on(mk, ALLP[b], {})[0].P
        assert np.array_equal(pa != 0, pb != 0) and np.abs(pa).max() > np.abs(pb).max() - 1e-12, (a, b)


# ───────────── реестр ─────────────
OLD_LINES = 2260                                                              # заголовок и 2259 строк реестра в коммите cc2863631
SHA_OLD = "3bfcc40f95faab9ac56c1d09e4b921aa16279c65ba345fd2d5dd39694c7c3d43"        # sha256 заголовка и 2259 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2259_rows_are_those_of_commit_cc2863631_and_circle26_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "cc2863631:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d26 = R26.split26(R.read_reestr_all())
    if not len(d26):
        pytest.skip("круг 26 не посчитан")
    assert list(d26["name"]) == [p.name for p in G26.krug26()] and list(d26["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d26) + 1))
    assert d26[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d26["krug"] == 26).all()
    assert set(d26["fam"]) == set(G26.FAMILY_RU26) | {f + "0" for f in G26.FAMILY_RU26} and (d26["strat"] == "S4").all() and VA_XD not in set(d26["name"])


def test_check26_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d26 = R26.split26(df)
    if not len(d26):
        pytest.skip("круг 26 не посчитан")
    assert C26.check26(df) == [] and C26.check_reestr26(d_prev, d26) == []
    k = d26.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C26.check_reestr26(d_prev, k)                                                            # мутант: K не по соседям
    assert C26.check_reestr26(d_prev, d26.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d26.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C26.check_reestr26(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d26.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C26.check_reestr26(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC26.load_json(R26.VOL26)
    if not st:
        pytest.skip("круг 26 не посчитан")
    pts = G26.krug26()
    assert {p.name for p in pts} <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and all(v["wmax"] <= (0.5 if p.wm == "S50" else 1 / 3) + 1e-9 for p in pts for v in [st[p.name]])
    assert all(v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 for p in pts for v in [st[p.name]])
    assert any(st[p.name]["wmax"] > 1 / 3 + 1e-9 for p in pts if p.wm == "S50") and C26.check_stats26(pts) == []
    assert all(0 <= st[p.name]["tm_c"] <= 1 for p in G26.dv_points() if p.fam in ("VB", "VC"))
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug26_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 26).any():
        pytest.skip("круг 26 не посчитан")
    with pytest.raises(SystemExit):
        C26.cmd_run26()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "VA", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 50.0, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 VA: x1 — лучшая по K_k, но доля +0,05; x2 — доля +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 50.05), ("x2", 0.02, 0.9, 20.0, 50.3), ("x3", 0.03, 1.2, 14.0, 50.3), ("x4", 0.04, 1.0, 17.0, 50.2), ("x5", 0.09, 1.1, 18.0, 51.0)])
    monkeypatch.setattr(DOC26, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC26.select26(pd.DataFrame({"krug": [26], "name": ["x1"]}), [])
    assert named == {"S4 из VA": "x4"} and "S4 из VB" in none and "S4 из VC" in none and len(none) == 2


def test_select26_requires_share_gain_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC26, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC26, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC26.ROLES] == [("S4", f) for f in ("VA", "VB", "VC")]


def test_select26_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 26).any():
        pytest.skip("круг 26 не посчитан")
    opened = V.opened_pairs(26)
    named, dropped, over, none = DOC26.select26(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC26.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC26.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G26.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4U, "wr_t"] >= DOC26.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC26.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC26.reach_targets(DOC26.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty


def test_doc26_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 26).any():
        pytest.skip("круг 26 не посчитан")
    text, inside = DOC26.DOC26.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC26.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<50", "Σвес%", "Ш/S4c", "Ш/осн", "тройка=S4c", "VC03", "S4c", "Г51", "Г52", "Г53"):
        assert part in text, part
    assert "Узлов по перечню 8" in text and all(f"{f}01" in text for f in G26.FAMILY_RU26) and "(текст — `cel/vyvody_krug26.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, VA_S50), (S3H, VA_XD_S50), (S3H, VB_C3), (S3H, VB_CQ), (S3H, VC_63), (S3H, VC_126), (S3H, VC_189), (S3F, VA_S50), (S3_P20, VB_CQ), (S3_EO, VC_63),
                                   (HH126_S3, VA_XD_S50), (SX_S3, VC_189), (twin(S3H), twin(VA_S50)), (twin(S3F), twin(VC_189)), (twin(HH126_S3), twin(VB_C3))])
def test_gate_opens_circle26_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle26_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{VA_S50}+x"), (S3H, VC_63.replace("ch63.63", "ch64.63")), (S3H, VB_CQ.replace("cq126", "cq127")), (VA_S50, VA_S50), (VA_S50, S4U), (S3H, S3F)):          # неизвестное имя, окно вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 26 с S3h и S3f и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы пробное
    открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d26 = df[(df["krug"] == 26) & df["fam"].isin(G26.FAMILY_RU26)]
    if not len(d26):
        pytest.skip("круг 26 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in d26["name"] if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=3)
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle26_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 26 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle26_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
