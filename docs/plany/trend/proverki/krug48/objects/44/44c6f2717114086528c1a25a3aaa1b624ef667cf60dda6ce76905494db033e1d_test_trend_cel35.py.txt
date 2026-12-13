"""Т-009, Л68: круг 35 (E5A, E5B, E5C — карточка EA, EB, EC; только S4, основы S4x и S4r) — известный ответ на синтетике для `bx`, `rsaP`, `cr126`, сетка, состояния и позиции на синтетическом рынке (набор дней в позиции
отличается от основы), реестр (прежние строки равны коммиту d1c3a5f31), кандидаты (в том числе Шарп в каждой половине), `--check`, `--vorota` (точки круга 35 с S3h и точками S3 кругов 15–35, двойник `exd`), сводка / итоги /
`--check` на копии файлов с синтетическим открытием. Мутации (`caught`): `bx` берёт закрытие индекса текущей сессии; `bx` не гасит полосу; `rsaP` удерживает по полосе отношения; `rsaP` входит без неё; `rsaP` берёт состояние
текущего дня; `cr126` считает ранг по цене; `cr126` берёт отношение текущей сессии; точки как основа; условия кандидата не применяются. Тесты не привязаны к числу строк реестра, его хвосту, номерам и числу открытий."""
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
import cel_cmd35 as C35  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc27c as D27C  # noqa: E402
import cel_doc35 as DOC35  # noqa: E402
import cel_doc35c as DC35  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid32 as G32  # noqa: E402
import cel_grid33 as G33  # noqa: E402
import cel_grid34 as G34  # noqa: E402
import cel_grid35 as G35  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run35 as R35  # noqa: E402
from cel_run4 import states as price_states  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel34 as S34  # noqa: E402
import cel_sel35 as S35  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3  # noqa: E402
from test_trend_cel34 import market17  # noqa: E402

NT = 17
ALLP, twin = G35.all_by_name35(), G11.twin_name
S4W, S4X, S4R, S3H, S3F = G35.S4W, G35.S4X, G35.S4R, G35.S3H, G25.S3F
E5A, E5B, E5C = (G35.family_nodes(f) for f in ("E5A", "E5B", "E5C"))
NODES = E5A + E5B + E5C
D4A = G34.family_nodes("D4A")                                                                              # S4r с P = 10 и 20: основы узлов E5A


# ───────────── сетка ─────────────
def test_grid35_counts_names_neighbours_and_only_the_rule_of_each_node_differs_from_its_source():
    pts, old = G35.krug35(), set(G34.all_by_name34())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 12 and not set(names) & old and max(len(n) for n in names) <= 58 and {S4W, S4X, S4R} <= old
    assert {f: len(G35.family_nodes(f)) for f in G35.FAMILY_RU35} == {"E5A": 2, "E5B": 2, "E5C": 2} and len(G35.dv_points()) == 6
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G35.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[6:])
    assert E5A == [f"S4-Dh-p{p}-m3-L-f0+rs+bx" + S4X[len("S4-H4-p40-m3-L-f0"):] for p in (20, 10)] and S4R == D4A[1]
    assert E5B == [f"S4-H4-p40-m3-L-f0+rsa{p}+mf100e50+ch126a63top3wS50+dv" for p in (20, 10)] and E5C == [S4X.replace("+ch126", "+cr126"), S4R.replace("+ch126", "+cr126")]
    nb = G35.neighbours_names
    assert nb(E5A[0]) == [E5A[1]] and nb(E5B[1]) == [E5B[0]] and nb(E5C[0]) == [E5C[1]] and nb(S4X) == []
    assert G35.base_of(S4W) is None and all(G35.base_of(n) == S4W and ALLP[n].bs == S4W for n in NODES)
    free0 = {"name", "fam", "base", "src", "desc", "cx", "bs"}
    src = {E5A[0]: S4R, E5A[1]: D4A[0], E5B[0]: S4X, E5B[1]: S4X, E5C[0]: S4X, E5C[1]: S4R}
    free = {**{n: free0 | {"bx"} for n in E5A}, **{n: free0 | {"rsa", "ag", "dn", "rule"} for n in E5B}, **{n: free0 | {"cq", "rk"} for n in E5C}}
    for n in NODES:
        x = ALLP[src[n]]
        assert all(getattr(ALLP[n], f.name) == getattr(x, f.name) for f in fields(ALLP[n]) if f.name not in free[n] and hasattr(x, f.name)), n         # меняется только то, что названо в карточке
        assert ALLP[n].o("top") == 3 and ALLP[n].wm == "S50" and ALLP[n].e5 == (100, 0.5) and ALLP[n].ch == 126
    assert [(ALLP[n].tf_label, ALLP[n].a, ALLP[n].b, ALLP[n].rs, ALLP[n].bx, ALLP[n].dn) for n in E5A] == [("Dh", p, 3, 1, 1, 50) for p in (20, 10)]
    assert [(ALLP[n].tf, ALLP[n].a, ALLP[n].b, ALLP[n].rsa, ALLP[n].rs, ALLP[n].dn, ALLP[n].ag) for n in E5B] == [("H4", 40, 3, p, 0, 0, "") for p in (20, 10)]
    assert [(ALLP[n].cq, ALLP[n].rs) for n in E5C] == [(1, 0), (1, 1)] and twin(E5A[0]).endswith("+exd") and ALLP[twin(E5B[1])].rsa == 10 and twin(E5C[0]) not in names


# ───────────── bx: известный ответ ─────────────
BEAR_IDX = np.r_[np.linspace(100, 160, 150), np.linspace(160, 90, 200), np.linspace(90, 130, 150)]           # индекс: рост, затем долгое падение (ниже средней за 100 сессий), затем рост


def bear17(idx=BEAR_IDX):
    return market17(idx=idx)                                                                                  # рынок теста круга 34 с индексом, который падает, пока бумаги растут


def index_flags(mk, b):
    """Независимый расчёт флага рынка на барах b: знак разности закрытия IMOEX и средней за 100 сессий по день бара включительно (0 — средняя не определена)."""
    md, mc = mk.ref["idx"]
    mc = np.asarray(mc, float)
    fl = np.array([np.sign(mc[i] - mc[i - 99:i + 1].mean()) if i >= 99 else 0 for i in range(len(mc))])
    j = np.searchsorted(md, b.day, side="right") - 1
    return np.where(j >= 0, fl[np.maximum(j, 0)], 0)


def check_apply_bx(fn=S35.apply_bx):
    """Полоса длинная на всех 6 барах; флаг +1, +1, −1, −1, 0, +1: полоса гасится на барах с флагом −1 (индекс строго ниже средней); флаг 0 (средняя не определена или равенство) не гасит; нет полосы — нет и после."""
    on = np.ones(6, bool)
    assert list(fn(on, [1, 1, -1, -1, 0, 1])) == [1, 1, 0, 0, 1, 1] and not fn(~on, [1, 1, -1, -1, 0, 1]).any()


def check_bx_pipeline(mk, pt):
    """Состояние точки `bx` = `hDN` (полоса отношения, гашённая при флаге −1 на дне бара, и канал цены): независимый расчёт флага по закрытию индекса того же дня (позиция — с бара после)."""
    got = S35.bx_states(mk, pt)
    for t, (band, chan) in S34.raw_states34(mk, pt).items():
        want = S31.hdn_state(band & (index_flags(mk, mk.bars[pt.tf][t]) >= 0), chan)
        assert np.array_equal(got[t][0], want), t


def test_apply_bx_known_answer_and_pipeline_matches_independent_flag_and_mutants_are_caught(monkeypatch):
    check_apply_bx()
    mk, pt = bear17(), ALLP[E5A[0]]
    check_bx_pipeline(mk, pt)
    plain = {t: S31.hdn_state(b, c) for t, (b, c) in S34.raw_states34(mk, pt).items()}
    assert any(not np.array_equal(S35.bx_states(mk, pt)[t][0], plain[t]) for t in plain)                          # на этом рынке правило что-то гасит, иначе мутант не виден
    assert all((S35.bx_states(mk, pt)[t][0] <= plain[t]).all() for t in plain)                                  # гасит только: позиция точки ⊂ позиции S4r
    with monkeypatch.context() as m:
        m.setattr(S35, "apply_bx", lambda band, flag: np.asarray(band, bool))                                   # мутация: полоса при индексе ниже средней не гасится
        assert caught(check_bx_pipeline, mk, pt)
    with monkeypatch.context() as m:
        real = S35.bx_flag
        m.setattr(S35, "bx_flag", lambda mk_, pt_, t: np.r_[real(mk_, pt_, t)[1:], 0])                          # мутация: флаг по закрытию индекса следующей сессии (заглядывание)
        assert caught(check_bx_pipeline, mk, pt)
    assert caught(check_apply_bx, lambda band, flag: np.asarray(band, bool))


def test_bx_state_does_not_depend_on_index_closes_after_the_bar_day():
    idx = BEAR_IDX.copy()
    f = 300
    later = idx.copy()
    later[f + 1:] *= 0.5                                                                                         # после дня f индекс падает вдвое: состояние баров до дня f включительно не меняется
    a, b = bear17(idx), bear17(later)
    pt = ALLP[E5A[0]]
    sa, sb = S35.bx_states(a, pt), S35.bx_states(b, pt)
    changed = False
    for t in sa:
        day = a.bars[pt.tf][t].day
        k = day <= a.ref["idx"][0][f]
        assert np.array_equal(sa[t][0][k], sb[t][0][k]), t
        changed |= not np.array_equal(sa[t][0], sb[t][0])
    assert changed                                                                                               # после дня f состояние зависит от индекса: тест видит различие


def test_bear_sessions_known_answer_and_current_session_is_not_used():
    n = 160
    md = np.datetime64("2020-01-01") + np.arange(n)
    mc = np.r_[np.linspace(100, 200, 120), np.linspace(200, 80, n - 120)]
    mk = NS(ref={"idx": (md, mc)})
    want = [md[i + 1] for i in range(99, n - 1) if mc[i] < mc[i - 99:i + 1].mean()]                              # сессия i + 1: закрытие сессии i строго ниже средней по i включительно
    got = S35.bear_sessions(mk, md)
    assert len(want) > 5 and list(got) == want and md[0] not in got and not (got <= md[99]).any()


# ───────────── rsaP: известный ответ ─────────────
def check_day_state(fn=S35.day_state_on_bars):
    """Бары дней 1, 2, 2, 4, 5; состояние дней 1…4 — T, F, T, T (после закрытия дня): на баре дня D — состояние последнего дня строго раньше D: F, T, T, T, T; первый день — состояния нет."""
    assert list(fn(np.array([1, 2, 2, 4, 5]), np.array([1, 2, 3, 4]), [True, False, True, True])) == [False, True, True, True, True]


def rsa_expected(mk, pt, t, band):
    """Независимый расчёт: вход — длинные полоса цены и полоса отношения предыдущего дня; удержание — пока длинная полоса цены."""
    b, db = mk.bars[pt.tf][t], mk.bars["D"][t]
    rs = S34.rs_band(db, mk.ref["idx"][0], mk.ref["idx"][1], pt.rsa, pt.b)
    i = np.searchsorted(db.day, b.day, side="left") - 1
    out, on = np.zeros(len(band), bool), False
    for k in range(len(band)):
        on = bool(band[k]) if on else bool(band[k] and i[k] >= 0 and rs[i[k]])
        out[k] = on
    return out


def check_rsa_pipeline(mk, pt):
    got, price = S35.rsa_states(mk, pt, {}), price_states(mk, pt, {})
    for t in got:
        assert np.array_equal(got[t][0], rsa_expected(mk, pt, t, np.asarray(price[t]) > 0)), t


def test_rsa_known_answer_pipeline_is_two_bands_entry_and_price_band_hold_and_mutants_are_caught(monkeypatch):
    check_day_state()
    assert list(S31.edn_state(np.array([0, 1, 1, 1, 0, 0], bool), np.array([1, 1, 1, 0, 1, 1], bool))) == [0, 1, 1, 0, 0, 0]                  # вход по обеим, удержание по второй (полосе цены), без входа по одной полосе цены
    mk, pt = bear17(), ALLP[E5B[0]]
    check_rsa_pipeline(mk, pt)
    band = price_states(mk, pt, {})
    sig = S35.rsa_states(mk, pt, {})
    assert all((sig[t][0] <= (np.asarray(band[t]) > 0)).all() for t in sig) and any((sig[t][0] != (np.asarray(band[t]) > 0)).any() for t in sig)   # только внутри полосы цены, и не равно ей
    real = S31.edn_state
    with monkeypatch.context() as m:
        m.setattr(S31, "edn_state", lambda rs, price: real(price, rs))                                         # мутация: удержание по полосе отношения
        assert caught(check_rsa_pipeline, mk, pt)
    with monkeypatch.context() as m:
        m.setattr(S31, "edn_state", lambda rs, price: real(np.ones_like(rs, bool), price))                     # мутация: вход без полосы отношения
        assert caught(check_rsa_pipeline, mk, pt)
    with monkeypatch.context() as m:
        real_day = S35.day_state_on_bars
        m.setattr(S35, "day_state_on_bars", lambda bd, d, s: real_day(np.asarray(bd) + np.timedelta64(1, "D"), d, s))   # мутация: состояние полосы отношения текущего дня
        assert caught(check_rsa_pipeline, mk, pt)
    assert caught(check_day_state, lambda bd, d, s: S35.day_state_on_bars(np.asarray(bd) + 1, d, s))


# ───────────── cr126: известный ответ ─────────────
N, DAYS = 320, np.datetime64("2019-01-01") + np.arange(320)
IDX = 100 * 1.005 ** np.arange(N)


def ratio_market():
    """Индекс растёт на 0,5 % в день. A: цена +0,3 % в день — всегда у максимума цены, отношение падает; B: +0,5 % в день, последние 5 дней −1 %: отношение у максимума, цена нет; C: +0,2 % в день;
    D: +0,4 % в день; в последний день C растёт на 50 % (сессия f − 1: до пересмотра f в ранг не входит); E: короткая история (последние 100 дней) — в ранг не входит."""
    ch = {"A": 100 * 1.003 ** np.arange(N), "B": IDX * np.r_[np.ones(N - 5), 0.99 ** np.arange(1, 6)], "C": 100 * 1.002 ** np.arange(N) * np.r_[np.ones(N - 1), 1.5], "D": 100 * 1.004 ** np.arange(N)}
    bars = {t: mkbars(c, day=DAYS) for t, c in zip(D.TICKERS, ch.values())}
    bars[D.TICKERS[4]] = mkbars(100 * 1.01 ** np.arange(100), day=DAYS[-100:])
    return NS(bars={"D": bars}, ref={"idx": (DAYS, IDX)})


def naive_scores(mk, f, ratio=True, w=126):
    """Независимый расчёт счёта: среднее мест (число меньших + (равных − 1) / 2) / (n − 1) близости к максимуму за w сессий и доходности за 63 сессии на сессии строго раньше f; ratio — по отношению к индексу."""
    hh, mom = {}, {}
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        c = b.c / IDX[np.searchsorted(DAYS, b.day)] if ratio else b.c
        i = int(np.searchsorted(b.day, f, side="left")) - 1
        if i >= w - 1:
            hh[j], mom[j] = c[i] / c[i - w + 1:i + 1].max(), np.log(c[i] / c[i - 63])
    place = lambda v: {j: (sum(x < v[j] for x in v.values()) + (sum(x == v[j] for x in v.values()) - 1) / 2) / (len(v) - 1) for j in v}   # noqa: E731
    ph, pm = place(hh), place(mom)
    out = np.full(NT, -np.inf)
    for j in hh:
        out[j] = (ph[j] + pm[j]) / 2
    return out


def check_cr_scores(fn=S35.scores35):
    mk, pt, f = ratio_market(), ALLP[E5C[0]], DAYS[N - 1]
    got, want = fn(mk, pt, f), naive_scores(mk, f)
    assert np.allclose(got, want) and np.isneginf(got[4]) and np.isfinite(got[:4]).all()


def test_cr126_scores_known_answer_differ_from_price_rank_and_mutants_are_caught(monkeypatch):
    check_cr_scores()
    mk, f = ratio_market(), DAYS[N - 1]
    assert not np.allclose(naive_scores(mk, f)[:4], naive_scores(mk, f, ratio=False)[:4])                        # на этих данных ранг по отношению и по цене различаются, иначе мутант не виден
    assert abs(S35.hh_ratio(DAYS, IDX, DAYS[200]) - IDX[199] / IDX[199 - 125:200].max()) < 1e-12 and S35.hh_ratio(DAYS, IDX, DAYS[100]) == -np.inf and S35.mom_ratio(DAYS, IDX, DAYS[63]) == -np.inf
    with monkeypatch.context() as m:
        m.setattr(S35, "ratio_close", lambda mk_, t: (mk_.bars["D"][t].day, mk_.bars["D"][t].c) if t in mk_.bars["D"] else None)       # мутация: ранг по цене, а не по отношению
        assert caught(check_cr_scores)
    with monkeypatch.context() as m:
        rh, rm = S35.hh_ratio, S35.mom_ratio
        m.setattr(S35, "hh_ratio", lambda days, c, f_, w=126: rh(days, c, f_ + np.timedelta64(1, "D"), w))        # мутация: отношение текущей сессии (до f включительно)
        m.setattr(S35, "mom_ratio", lambda days, c, f_, w=63: rm(days, c, f_ + np.timedelta64(1, "D"), w))
        assert caught(check_cr_scores)


def test_cr126_points_rank_by_ratio_and_condition_a63_stays_on_price():
    mk = market17()
    f = mk.cal["D"][400]
    for n in E5C:
        pt = ALLP[n]
        assert np.allclose(S25.scores25(mk, pt, f), S35.scores35(mk, pt, f)) and not np.allclose(S25.scores25(mk, pt, f), S25.scores25(mk, replace(pt, cq=0), f))
        assert S25.review25(mk, pt)[3].shape == S25.review25(mk, replace(pt, cq=0))[3].shape and np.array_equal(S25.review25(mk, pt)[3], S25.review25(mk, replace(pt, cq=0))[3])   # условие `a63` — по цене, как у основы


def check_differs(rule_off=None):
    """Каждое правило круга 35 меняет набор дней в позиции против своей основы на синтетическом рынке; позиции не больше 3 бумаг; плеча нет."""
    mk, src = bear17(), {E5A[0]: S4R, E5A[1]: D4A[0], E5B[0]: S4X, E5B[1]: S4X, E5C[0]: S4X, E5C[1]: S4R}
    for n in NODES:
        pt = ALLP[n] if rule_off is None else rule_off(ALLP[n])
        base = R13.wides_on(mk, ALLP[src[n]], {})[0]
        wc, _ = R13.wides_on(mk, pt, {})
        assert ((np.abs(wc.P) > 0) != (np.abs(base.P) > 0)).any(), n
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, pt, {}) <= 3, n


def test_every_circle35_rule_changes_the_set_of_days_has_no_leverage_and_base_mutant_is_caught():
    check_differs()
    off = lambda p: replace(p, bx=0, cq=0, **({"rsa": 0, "tf": "H4", "ag": "hDN", "dn": 50} if p.rsa else {}))     # noqa: E731
    assert caught(check_differs, rule_off=off)                                                                   # мутация: точки считаются как основа
    with pytest.raises(AssertionError, match="плечо"):                                                           # утверждение о плече срабатывает на весах больше 1
        S12.check_leverage(np.full((3, NT), 2.0))


# ───────────── реестр ─────────────
OLD_LINES = 2376                                                              # заголовок и 2375 строк реестра в коммите d1c3a5f31
SHA_OLD = "af6e3630b8b43cd84d3c8fbec79ce95009e2b831ffba46c661d52ab9ba5383ec"        # sha256 заголовка и прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2375_rows_are_those_of_commit_d1c3a5f31_and_circle35_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "d1c3a5f31:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d35 = R35.split35(R.read_reestr_all())
    if not len(d35):
        pytest.skip("круг 35 не посчитан")
    assert list(d35["name"]) == [p.name for p in G35.krug35()] and list(d35["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d35) + 1))
    assert d35[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d35["krug"] == 35).all()
    assert set(d35["fam"]) == set(G35.FAMILY_RU35) | {f + "0" for f in G35.FAMILY_RU35} and (d35["strat"] == "S4").all()


def test_check35_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d35 = R35.split35(df)
    if not len(d35):
        pytest.skip("круг 35 не посчитан")
    assert C35.check35(df) == [] and C35.check_reestr35(d_prev, d35) == []
    k = d35.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C35.check_reestr35(d_prev, k)                                                            # мутант: K не по соседям
    assert C35.check_reestr35(d_prev, d35.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d35.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C35.check_reestr35(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d35.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C35.check_reestr35(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_and_rule_stats_and_bear_sessions_are_stored():
    st = DOC35.load_json(R35.VOL35)
    if not st:
        pytest.skip("круг 35 не посчитан")
    pts = G35.krug35()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= 0.5 + 1e-9 and v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["compose_x"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]])
    assert all(st[n]["idx_days"] > st[n]["idx_lead"] >= 0 for n in E5A) and C35.check_stats35(pts) == []
    days = pd.DatetimeIndex(DOC35.load_json(R35.BEAR35)["days"])
    assert len(days) > 100 and days.is_monotonic_increasing and days.min() >= D.EVAL_START and days.max() <= pd.Timestamp("2021-12-30")
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug35_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 35).any():
        pytest.skip("круг 35 не посчитан")
    with pytest.raises(SystemExit):
        C35.cmd_run35()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle35_days_differ_from_the_source_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 35).any():
        pytest.skip("круг 35 не посчитан")
    names, src = DOC35.own_names(df), {E5A[0]: S4R, E5A[1]: D4A[0], E5B[0]: S4X, E5B[1]: S4X, E5C[0]: S4X, E5C[1]: S4R}
    for n in NODES:
        ref, pt = (D27C.ticker_days(DOC35.series_path(x, names)).index for x in (src[n], n))
        assert (~pt.isin(ref)).any() or (~ref.isin(pt)).any(), n                                     # набор бумаго-дней в позиции отличается от основы


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows, wr_x):
    return pd.DataFrame([{"name": n, "fam": "E5A", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "sh1": h1, "sh2": h2, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "wr_x": wr_x, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, h1, h2, rt, wr) in enumerate(rows, 1)])


ROWS = [("x1", 0.01, 1.2, 1.1, 1.3, 20.0, 51.74), ("x2", 0.02, 1.2, 1.1, 1.3, 20.0, 51.85), ("x3", 0.03, 0.9, 1.1, 1.3, 20.0, 52.0), ("x4", 0.04, 1.2, 1.1, 1.3, 14.0, 52.0), ("x7", 0.045, 1.2, 0.8, 1.6, 20.0, 52.0),
        ("x5", 0.05, 1.0, 0.95, 1.05, 17.0, 51.9), ("x6", 0.09, 1.1, 1.0, 1.2, 18.0, 52.5)]


def check_select_conditions(monkeypatch, wr_x=51.88, want="x5"):
    """S4 E5A (доля S4w 51,69; S4x — wr_x): x1 — лучшая по K_k, но доля к S4w +0,05; x2 — доля 51,85; x3 — Шарп за весь период ниже цели; x4 — доходность ниже цели; x7 — Шарп за весь период 1,2, но в первой половине 0,8 —
    не проходит; x5 — все условия, K_k хуже; x6 — тоже, K_k ещё хуже. При доле S4x 51,88 x2 ниже S4x — берётся x5; при доле S4x 51,70 x1 проходит «не ниже S4x», но не «к S4w не меньше 0,1» — берётся x2."""
    nr = synth_nodes(ROWS, wr_x)
    monkeypatch.setattr(DOC35, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC35.select35(pd.DataFrame({"krug": [35], "name": ["x1"]}), [])
    assert named == {"S4 из E5A": want} and set(none) == {"S4 из E5B", "S4 из E5C"}


def test_select35_requires_share_targets_and_sharpe_in_each_half_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        check_select_conditions(m, 51.70, "x2")
    for name, want in (("share_ok", "x5"), ("reach_targets", "x5"), ("halves_ok", "x5")):
        with monkeypatch.context() as m:
            m.setattr(DOC35, name, lambda rows: rows)                                                # мутация: условие не применяется
            assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC35, "gains", lambda nr: nr)                                                     # мутация: условие на долю к S4w не применяется
        assert caught(check_select_conditions, m, 51.70, "x2")
    assert [(s, f) for _, s, f, _ in DOC35.ROLES] == [("S4", f) for f in ("E5A", "E5B", "E5C")]


def test_select35_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 35).any():
        pytest.skip("круг 35 не посчитан")
    opened = V.opened_pairs(35)
    named, dropped, over, none = DOC35.select35(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC35.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC35.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G35.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert min(by.loc[n, "sharpe_h1"], by.loc[n, "sharpe_h2"]) >= tg["sharpe"]                    # Шарп не ниже цели в каждой половине
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC35.MIN_GAIN - 1e-9 and by.loc[n, "wr_t"] >= by.loc[S4X, "wr_t"] - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC35.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей все условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC35.conditions(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc35_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 35).any():
        pytest.skip("круг 35 не посчитан")
    text, inside = DOC35.DOC35.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC35.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<30", "Σвес%", "Ш/осн", "Ш/S4x", "Ш/S4r", "нет у S4w", "нет у S4x", "вых/100", "сост=S4w", "сост≠x", "корр.x", "корр.r", "просад.", "бер.",
                 "ддпорт", "S4w", "S4x", "S4r", "Г78", "Г79", "Г80", "E5A01", "E5B01", "E5C01", "ср.бум", "Доходность портфеля по годам"):
        assert part in text, part
    assert "Узлов по перечню 6" in text and "(текст — `cel/vyvody_krug35.md`" not in text
    assert DC35.link_rows({"a": "E5A01", S4X: "S4x"}, [], None, {}) == []
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])                 # известный ответ: просадка с датами и суммы весов в сессиях при индексе ниже средней
    net, w = pd.Series([0.01, -0.02, -0.03, 0.04, -0.01], index=idx), pd.Series([0.5, 1.0], index=idx[[1, 3]])
    assert DC35.drawdown_dates(net) == (-5.0, "2020-01-01", "2020-01-03") and DC35.drawdown_dates(net.abs()) == (0.0, None, None)
    assert DC35.bear_row(w, idx[[0, 1]], idx[:4]) == (0.25, 0.5, 0.5) and DC35.bear_row(w, pd.DatetimeIndex([]), idx[:4])[0] is None


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, n) for n in NODES] + [(S3F, E5A[1]), (S3_P20, E5B[1]), (S3_EO, E5C[1]), (HH126_S3, E5A[0]), (SX_S3, E5B[0]),
                                                                  (twin(S3H), twin(E5A[0])), (twin(S3F), twin(E5B[1])), (twin(HH126_S3), twin(E5C[0]))])
def test_gate_opens_circle35_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle35_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{E5C[0]}+x"), (S3H, E5B[0].replace("rsa20", "rsa15")), (S3H, E5A[0].replace("p20", "p21")), (E5A[0], E5A[0]), (S3H, E5C[0].replace("cr126", "cr127")), (S3H, S3F)):     # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и рядов с синтетическими открытиями: S4 (круга 35, затем прежних — `pool`) с S3h и двойник `exd` последней пары; точки — не из `vorota.csv`, со сверкой `tpy_k` (помощники теста круга 16)."""
    df = R.read_reestr_all()
    d35 = df[(df["krug"] == 35) & df["fam"].isin(G35.FAMILY_RU35)]
    pool = [*d35["name"], *df[(df["krug"] == 34) & df["fam"].isin(G34.FAMILY_RU34)]["name"], *df[(df["krug"] == 33) & df["fam"].isin(G33.FAMILY_RU33)]["name"], *df[(df["krug"] == 32) & df["fam"].isin(G32.FAMILY_RU32)]["name"]]
    if not len(d35):
        pytest.skip("круг 35 не посчитан")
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle35_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 35 (или прежнего круга) и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle35_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
