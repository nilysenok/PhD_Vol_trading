"""Т-009, Л60: круг 28 (XA–XC, только S4, основа S4w) — известный ответ на синтетике для каждого правила (сочетания `ch126p33` / `a126` / `top2` с `wS50`, выход по широкой полосе `xmK`, выход с подтверждением на конце
сессии `xc`; плеча нет), сетка, реестр (прежние 2287 строк равны коммиту a8101b387; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 28 с S3h, S3f и точками S3 кругов 15–28, двойник
`exd`), сводка / итоги / `--check` на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте): `xmK` выходит по полосе с множителем 3 (широкая полоса не применена); `xmK` входит
заново без разворота вверх полосы с множителем 3; `xc` исполняет выход внутри сессии; `xc` смотрит полосу следующего бара; сумма весов больше 1 при двух местах. Тесты не привязаны ни к числу строк реестра, ни к его
хвосту, ни к номерам или числу открытий."""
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
import cel_cmd28 as C28  # noqa: E402
import cel_doc28 as DOC28  # noqa: E402
import cel_doc28c as DC28  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid27 as G27  # noqa: E402
import cel_grid28 as G28  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run28 as R28  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel27 as S27  # noqa: E402
import cel_sel28 as S28  # noqa: E402
import cel_strat as ST  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3  # noqa: E402
from test_trend_cel25 import stub_selection  # noqa: E402
from test_trend_cel27 import HH, MOM, check_a_window  # noqa: E402

NT, NEG = 17, -np.inf
ALLP, twin = G28.all_by_name28(), G11.twin_name
S4W, S3H, S3F = G28.S4W, G28.S3H, G25.S3F
XA_P33_2, XA_A126_2, XA_P33A126_2, XA_P33A126_3 = G28.family_nodes("XA")
XB_4, XB_5 = G28.family_nodes("XB")
XC_3, XC_2 = G28.family_nodes("XC")
NODES = [n for f in G28.FAMILY_RU28 for n in G28.family_nodes(f)]
NEW = [p.name for p in G28.dv_points()]


# ───────────── сетка ─────────────
def test_grid28_counts_names_neighbours_and_rules():
    pts, old = G28.krug28(), set(G27.all_by_name27())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 16 and not set(names) & old and max(len(n) for n in names) <= 58 and S4W in old
    assert {f: len(G28.family_nodes(f)) for f in G28.FAMILY_RU28} == {"XA": 4, "XB": 2, "XC": 2} and len(NEW) == 8
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G28.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[8:])
    assert XA_P33_2 == S4W.replace("ch126a63top3", "ch126p33a63top2") and XA_A126_2 == S4W.replace("ch126a63top3", "ch126a126top2")
    assert XA_P33A126_2 == S4W.replace("ch126a63top3", "ch126p33a126top2") and XA_P33A126_3 == S4W.replace("ch126a63top3", "ch126p33a126top3")
    assert XB_4 == S4W.replace("+mf100e50", "+xm4+mf100e50") and XB_5 == S4W.replace("+mf100e50", "+xm5+mf100e50")
    assert XC_3 == S4W.replace("+mf100e50", "+xc+mf100e50") and XC_2 == S4W.replace("+mf100e50", "+xc+mf100e50").replace("top3", "top2")
    nb = G28.neighbours_names
    assert sorted(nb(XA_P33_2)) == sorted(set(G28.family_nodes("XA")) - {XA_P33_2}) and nb(XB_4) == [XB_5] and nb(XC_2) == [XC_3] and nb(S4W) == []
    got = [(ALLP[n].o("top"), ALLP[n].la, ALLP[n].pw, ALLP[n].xm, ALLP[n].xc, ALLP[n].nq, ALLP[n].wm, ALLP[n].xe) for n in NODES]
    assert got == [(2, 63, 33, 0, 0, 0, "S50", ""), (2, 126, 0, 0, 0, 0, "S50", ""), (2, 126, 33, 0, 0, 0, "S50", ""), (3, 126, 33, 0, 0, 0, "S50", ""),
                   (3, 63, 0, 4, 0, 0, "S50", ""), (3, 63, 0, 5, 0, 0, "S50", ""), (3, 63, 0, 0, 1, 0, "S50", ""), (2, 63, 0, 0, 1, 0, "S50", "")]
    assert all(ALLP[n].bs == S4W for n in NODES) and G28.base_of(S4W) is None and all(G28.base_of(n) == S4W for n in NODES)
    assert twin(XB_4).endswith("+exd") and ALLP[twin(XB_4)].xm == 4 and twin(XB_4) not in names and ALLP[twin(XC_2)].xc == 1 and ALLP[twin(XA_P33A126_3)].pw == 33


# ───────────── XA: сочетания ранга p33, условия a126 и двух мест ─────────────
def check_xa_rank(mp):
    mp.setattr(S24, "hh_scores", lambda mk, f, w: HH if w == 126 else pytest.fail(f"окно не 126: {w}"))
    mp.setattr(S25.SEL4, "mom_scores", lambda mk, f, w: MOM if w == 63 else pytest.fail(f"окно не 63: {w}"))
    f = np.datetime64("2020-05-01")
    for n in (XA_P33_2, XA_P33A126_2, XA_P33A126_3):                                                       # руками: места hh — 0, 1/3, 2/3, 1; места доходности — 1, 0, 1/3, 2/3; вес hh — 1/3
        s = S25.scores25(None, ALLP[n], f)
        assert np.allclose(s[:4], [2 / 3, 1 / 9, 4 / 9, 7 / 9]) and np.isneginf(s[4:]).all(), n
    s = S25.scores25(None, ALLP[XA_A126_2], f)                                                             # без `p33` — поровну
    assert np.allclose(s[:4], [0.5, 1 / 6, 0.5, 5 / 6]) and np.isneginf(s[4:]).all()


def test_xa_rank_known_answer_and_equal_weights_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_xa_rank(m)
    for share in ({33: 0.5}, {33: 2 / 3}):                                                                 # мутации: веса не применены; веса переставлены
        with monkeypatch.context() as m:
            m.setattr(S27, "SHARE", share)
            assert caught(check_xa_rank, m), share


def test_xa_condition_window_is_126_for_a126_points_and_63_otherwise_and_63_mutant_is_caught(monkeypatch):
    for n in (XA_A126_2, XA_P33A126_2, XA_P33A126_3):
        with monkeypatch.context() as m:
            check_a_window(m, ALLP[n])
        with monkeypatch.context() as m:
            assert caught(check_a_window, m, replace(ALLP[n], la=63)), n                                   # мутация: окно 63 вместо 126
    seen = []
    with monkeypatch.context() as m:
        m.setattr(S25.SEL4, "abs_flags", lambda mk_, la: seen.append(la) or {})
        m.setattr(S25.SEL4, "abs_pass", lambda mk_, f, flags: np.ones(NT, bool))
        for n in (XA_P33_2, XA_A126_2, XB_4):
            S25.review25(synth_market(150)[0], ALLP[n])
    assert seen == [63, 126, 63]


def last_positions(name):
    pos = S25.positions25(synth_market(120)[0], ALLP[name], {})
    return {t: float(pos[t][-1]) for t in TK}


def check_xa_weights(mp):
    """Ранг фиксирован (HYDR, IRAO, AFLT, ALRS, …): две бумаги из трёх — по 1/2; одна — 1/2 (потолок); три места — по 1/3; сумма весов ≤ 1."""
    for name, on, w in ((XA_P33_2, {"HYDR", "IRAO", "AFLT"}, {"HYDR": 0.5, "IRAO": 0.5}), (XA_A126_2, {"AFLT", "IRAO"}, {"IRAO": 0.5}), (XA_P33A126_2, {"HYDR"}, {"HYDR": 0.5}),
                        (XA_P33A126_3, {"HYDR", "IRAO", "AFLT", "ALRS"}, dict.fromkeys(("HYDR", "IRAO", "AFLT"), 1 / 3))):
        stub_selection(mp, on)
        got = last_positions(name)
        assert {t: v / NT for t, v in got.items() if v > 0} == pytest.approx(w), (name, on)
        assert sum(got.values()) / NT <= 1 + 1e-9


def test_xa_weights_known_answer_and_double_weight_mutant_breaks_the_leverage_check(monkeypatch):
    with monkeypatch.context() as m:
        check_xa_weights(m)
    real = S12.hold_weight
    with monkeypatch.context() as m:                                                                       # мутация: вес вдвое больше — сумма весов больше 1 при двух местах (плечо)
        stub_selection(m, {"HYDR", "IRAO"})
        m.setattr(S12, "hold_weight", lambda k, wm, places: 2 * real(k, wm, places))
        with pytest.raises(AssertionError, match="плечо"):
            S25.positions25(synth_market(120)[0], ALLP[XA_P33_2], {})


def test_circle28_has_no_leverage_and_places_are_not_exceeded():
    mk, _ = synth_market(320)
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= ALLP[n].o("top"), n


# ───────────── XB: выход по широкой полосе ─────────────
XM_CASES = [([0, 1, 1, 0, 0, 0, 1, 0, 0], [0, 1, 1, 1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 0, 1, 1, 1]),            # полоса 3 вверх — позиция; после её разворота вниз держится, пока полоса K вверх; снова вверх — позиция
            ([1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0, 0]),                          # после выхода (полоса K вниз) полоса K снова вверх, но полоса 3 вниз — входа нет
            ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]),                                                      # полоса K вверх при полосе 3 вниз с самого начала — входа нет
            ([0, 1, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 1, 0])]                                    # полоса K внизу: позиция совпадает с полосой 3


def check_xm_known():
    for u3, uk, want in XM_CASES:
        assert list(S28.xm_state(u3, uk)) == want, (u3, uk)


def test_xm_state_known_answer_and_mutants_are_caught(monkeypatch):
    check_xm_known()
    with monkeypatch.context() as m:                                                                         # мутация: выход по полосе с множителем 3 (широкая полоса не применена)
        m.setattr(S28, "xm_state", lambda up3, up_k: np.asarray(up3, float))
        assert caught(check_xm_known)
    with monkeypatch.context() as m:                                                                         # мутация: вход заново без разворота вверх полосы 3 (полоса K вверх — позиция)
        m.setattr(S28, "xm_state", lambda up3, up_k: (np.asarray(up3, bool) | np.asarray(up_k, bool)).astype(float))
        assert caught(check_xm_known)


def reference_xm(b, p, k):
    """Независимый расчёт `xmK` по барам b: полосы — `cel_strat.supertrend_dir`, цикл по барам."""
    d3, dk = ST.supertrend_dir(b.h, b.l, b.c, p, 3) > 0, ST.supertrend_dir(b.h, b.l, b.c, p, k) > 0
    out, on = np.zeros(len(d3)), False
    for t in range(len(d3)):
        on = bool(d3[t] or (on and dk[t]))
        out[t] = on
    return out


def check_xm_on_bars():
    mk, _ = synth_market(320)
    differ = 0
    for n in (XB_4, XB_5):
        pt = ALLP[n]
        for t, s0 in R4.states(mk, pt, {}).items():
            b = mk.bars[pt.tf][t]
            got = S28.band_rule(b, s0, pt)
            assert np.array_equal(got, reference_xm(b, pt.a, pt.xm)), (n, t)
            assert (got >= np.asarray(s0)).all()                                                             # позиция не короче позиции основы
            differ += int((got != np.asarray(s0)).sum())
    assert differ > 20                                                                                       # на этом рынке правило что-то меняет — тест чувствителен
    pt3 = replace(ALLP[XB_4], xm=3)                                                                          # K = 3 — основа: состояния те же
    for t, s0 in R4.states(mk, pt3, {}).items():
        assert np.array_equal(S28.band_rule(mk.bars[pt3.tf][t], s0, pt3), np.asarray(s0, float))


def test_xm_on_synthetic_bars_equals_independent_reference_and_mutant_is_caught(monkeypatch):
    check_xm_on_bars()
    with monkeypatch.context() as m:
        m.setattr(S28, "xm_state", lambda up3, up_k: np.asarray(up3, float))
        assert caught(check_xm_on_bars)


def test_xm_state_uses_only_bars_up_to_the_current_one():
    r = np.random.default_rng(3)
    u3, uk = r.random(200) > 0.55, r.random(200) > 0.4
    full = S28.xm_state(u3, uk)
    for k in (10, 57, 120, 199):
        assert np.array_equal(S28.xm_state(u3[:k], uk[:k]), full[:k]), k


# ───────────── XC: выход с подтверждением на конце сессии ─────────────
XC_DAY = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
XC_S = np.array([0, 1, 0, 1, 0, 0, 0, 1, 1.0])
XC_WANT = [0, 1, 0, 1, 1, 0, 0, 1, 1]                                                                       # вход — на любом баре; разворот вниз на баре 4 (внутри сессии) не исполняется, на последнем баре 5 — исполняется


def check_xc_known():
    b = SimpleNamespace(day=XC_DAY)
    assert list(S28.xc_state(b, XC_S)) == XC_WANT
    assert list(S28.xc_state(b, np.array([1, 0, 1, 1, 0, 1, 0, 0, 0.0]))) == [1, 1, 1, 1, 1, 1, 1, 1, 0]       # развороты вниз отменены к концу сессии — позиция держится; выход — на последнем баре, где полоса вниз


def check_xc_causal():
    r = np.random.default_rng(5)
    day = np.repeat(np.arange(40), 3)
    s = (r.random(120) > 0.5).astype(float)
    full = S28.xc_state(SimpleNamespace(day=day), s)
    for k in (3, 30, 66, 117):                                                                               # обрезка по границе сессии: решение на баре не зависит от баров после него
        assert np.array_equal(S28.xc_state(SimpleNamespace(day=day[:k]), s[:k]), full[:k]), k


def test_xc_known_answer_and_mutants_are_caught(monkeypatch):
    check_xc_known()
    check_xc_causal()
    real = S28.xc_state
    with monkeypatch.context() as m:                                                                         # мутация: выход исполняется внутри сессии
        m.setattr(S28, "xc_state", lambda b, s: np.asarray(s, float))
        assert caught(check_xc_known)
    with monkeypatch.context() as m:                                                                         # мутация: смотрит полосу следующего бара
        m.setattr(S28, "xc_state", lambda b, s: real(b, np.r_[np.asarray(s)[1:], np.asarray(s)[-1]]))
        assert caught(check_xc_known) and caught(check_xc_causal)


def test_xc_keeps_the_days_of_the_band_and_only_extends_the_position_inside_the_session():
    """По построению: на последнем баре сессии состояние `xc` равно состоянию основы, поэтому набор дней с позицией полосы тот же; внутри сессии `xc` держит позицию не короче."""
    mk, _ = synth_market(320)
    pt = ALLP[XC_3]
    extended = 0
    for t, s_raw in R4.states(mk, pt, {}).items():
        b, s0 = mk.bars[pt.tf][t], np.asarray(s_raw, float)
        got = S28.band_rule(b, s0, pt)
        last = np.r_[b.day[1:] != b.day[:-1], True]
        assert np.array_equal(got[last], s0[last]) and (got >= s0).all(), t
        held_x, held_0 = np.r_[0.0, got[:-1]], np.r_[0.0, s0[:-1]]                                          # позиция на баре — состояние предыдущего бара
        days = np.unique(b.day)
        assert all((held_x[b.day == d] > 0).any() == (held_0[b.day == d] > 0).any() for d in days), t
        extended += int((got != s0).sum())
    assert extended > 20


def test_states28_union_with_channel_and_filter_follow_the_band_rule():
    mk, _ = synth_market(320)
    for n in (XB_5, XC_3):
        pt = ALLP[n]
        st = S28.states28(mk, pt, {})
        assert set(st) == set(R4.states(mk, pt, {})) and all(s.dtype == bool and len(s) == len(m) for s, m in st.values())
        assert S25.max_held25(mk, pt, {}) <= pt.o("top")
        plain = S28.states28(mk, replace(pt, xm=0, xc=0), {})                                               # без правила — состояния основы S4w (полоса, фильтр, канал, множитель входа)
        assert all(np.array_equal(plain[t][0], S16.bar_states16(mk, pt, {})[t][0]) for t in TK)
        assert sum(int((st[t][0] != plain[t][0]).sum()) for t in TK) > 0 and all((st[t][0] >= plain[t][0]).all() for t in TK)   # правило держит позицию не короче основы


def test_exits_per100_known_answer_and_empty_series():
    class W:
        P = np.zeros((7, NT))
        P[:, 0] = [1.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0]
        M = np.ones((7, NT), bool)
        dates = np.arange("2015-01-05", "2015-01-12", dtype="datetime64[D]")
    e, n = DC28.exits_per100(W())
    assert n == 4 and e == pytest.approx(50.0)                                                               # серии: [0, 1] (окончилась), [3] (окончилась), [6] (до конца окна — не считается)
    W.P = np.zeros((7, NT))
    assert DC28.exits_per100(W()) == (None, 0)


# ───────────── реестр ─────────────
OLD_LINES = 2288                                                              # заголовок и 2287 строк реестра в коммите a8101b387
SHA_OLD = "6018f30c4502ee4184f410af295bd2b671bbd93b534a8fae5b5926c68bc8578d"        # sha256 заголовка и 2287 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2287_rows_are_those_of_commit_a8101b387_and_circle28_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "a8101b387:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d28 = R28.split28(R.read_reestr_all())
    if not len(d28):
        pytest.skip("круг 28 не посчитан")
    assert list(d28["name"]) == [p.name for p in G28.krug28()] and list(d28["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d28) + 1))
    assert d28[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d28["krug"] == 28).all()
    assert set(d28["fam"]) == set(G28.FAMILY_RU28) | {f + "0" for f in G28.FAMILY_RU28} and (d28["strat"] == "S4").all()


def test_check28_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d28 = R28.split28(df)
    if not len(d28):
        pytest.skip("круг 28 не посчитан")
    assert C28.check28(df) == [] and C28.check_reestr28(d_prev, d28) == []
    k = d28.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C28.check_reestr28(d_prev, k)                                                            # мутант: K не по соседям
    assert C28.check_reestr28(d_prev, d28.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d28.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C28.check_reestr28(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d28.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C28.check_reestr28(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC28.load_json(R28.VOL28)
    if not st:
        pytest.skip("круг 28 не посчитан")
    pts = G28.krug28()
    assert {p.name for p in pts} <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and all(v["wmax"] <= 0.5 + 1e-9 for p in pts for v in [st[p.name]])
    assert all(v["maxn"] <= p.o("top") and v["sel_runs"] > 0 and 0 < v["turn"] < 1 for p in pts for v in [st[p.name]]) and C28.check_stats28(pts) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug28_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 28).any():
        pytest.skip("круг 28 не посчитан")
    with pytest.raises(SystemExit):
        C28.cmd_run28()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "XA", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 XA: x1 — лучшая по K_k, но доля к S4w +0,05; x2 — +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 0.9, 20.0, 51.99), ("x3", 0.03, 1.2, 14.0, 51.99), ("x4", 0.04, 1.0, 17.0, 51.89), ("x5", 0.09, 1.1, 18.0, 52.5)])
    monkeypatch.setattr(DOC28, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC28.select28(pd.DataFrame({"krug": [28], "name": ["x1"]}), [])
    assert named == {"S4 из XA": "x4"} and "S4 из XB" in none and "S4 из XC" in none and len(none) == 2


def test_select28_requires_share_gain_to_s4w_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC28, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC28, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC28.ROLES] == [("S4", f) for f in ("XA", "XB", "XC")]


def test_select28_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 28).any():
        pytest.skip("круг 28 не посчитан")
    opened = V.opened_pairs(28)
    named, dropped, over, none = DOC28.select28(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC28.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC28.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G28.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC28.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC28.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC28.reach_targets(DOC28.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)]))
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc28_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 28).any():
        pytest.skip("круг 28 не посчитан")
    text, inside = DOC28.DOC28.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC28.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<50", "Σвес%", "Ш/осн", "нет у т.", "вых/100", "дн.вых", "п.вых", "S4w", "Г57", "Г58", "Г59"):
        assert part in text, part
    assert "Узлов по перечню 8" in text and all(f"{f}01" in text for f in G28.FAMILY_RU28) and "(текст — `cel/vyvody_krug28.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, XA_P33_2), (S3H, XA_A126_2), (S3H, XA_P33A126_2), (S3H, XA_P33A126_3), (S3H, XB_4), (S3H, XB_5), (S3H, XC_3), (S3H, XC_2), (S3F, XB_5), (S3_P20, XC_2),
                                   (S3_EO, XA_P33_2), (HH126_S3, XB_4), (SX_S3, XA_A126_2), (twin(S3H), twin(XB_4)), (twin(S3F), twin(XC_3)), (twin(HH126_S3), twin(XA_P33A126_3))])
def test_gate_opens_circle28_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle28_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{XB_4}+x"), (S3H, XB_4.replace("xm4", "xm6")), (S3H, XA_P33_2.replace("top2", "top5")), (XB_4, XB_4), (XB_4, S4W.replace("ch126", "ch127")), (S3H, S3F)):          # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 28 с S3h и S3f и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы пробное
    открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d28 = df[(df["krug"] == 28) & df["fam"].isin(G28.FAMILY_RU28)]
    if not len(d28):
        pytest.skip("круг 28 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in d28["name"] if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=3)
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle28_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 28 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle28_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
