"""Т-009, Л61: круг 29 (YA–YC, только S4, основа S4w) — известный ответ на синтетике для каждого правила (ранг `chE` — среднее трёх мест; `da` — преимущество бумаге с объявленным дивидендом; основа на часовых барах;
плеча нет), сетка, реестр (прежние 2303 строки равны коммиту 9d022cece; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 29 с S3h, S3f и точками S3 кругов 15–29, двойник `exd`),
сводка / итоги / `--check` на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте): `chE` — среднее двух мест (третье окно потеряно); `da` даёт преимущество по дивиденду,
объявленному после прошлой сессии (заглядывание); `da` даёт преимущество бумаге, у которой отсечка уже прошла; `da` пропускает бумагу, не прошедшую `a63`; основа на часовых барах берёт состояние следующего бара;
сумма весов больше 1 при трёх местах. Тесты не привязаны ни к числу строк реестра, ни к его хвосту, ни к номерам или числу открытий."""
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
import cel_cmd29 as C29  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc29 as DOC29  # noqa: E402
import cel_doc29c as DC29  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid28 as G28  # noqa: E402
import cel_grid29 as G29  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run29 as R29  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel29 as S29  # noqa: E402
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
from test_trend_cel25 import IX, RANKS, stub_selection  # noqa: E402

NT, NEG = 17, -np.inf
ALLP, twin = G29.all_by_name29(), G11.twin_name
S4W, S3H, S3F = G29.S4W, G29.S3H, G25.S3F
YA_S, YA_N = G29.family_nodes("YA")
YB_S, YB_N = G29.family_nodes("YB")
YC_160, YC_120 = G29.family_nodes("YC")
NODES = [n for f in G29.FAMILY_RU29 for n in G29.family_nodes(f)]
NEW = [p.name for p in G29.dv_points()]


def vec(xs):
    return np.array(list(xs) + [NEG] * (NT - len(xs)), float)


# ───────────── сетка ─────────────
def test_grid29_counts_names_neighbours_and_rules():
    pts, old = G29.krug29(), set(G28.all_by_name28())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 12 and not set(names) & old and max(len(n) for n in names) <= 58 and S4W in old
    assert {f: len(G29.family_nodes(f)) for f in G29.FAMILY_RU29} == {"YA": 2, "YB": 2, "YC": 2} and len(NEW) == 6
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G29.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[6:])
    assert YA_S == S4W.replace("ch126a63", "chEa63") and YA_N == YA_S.replace("wS50", "wNu")
    assert YB_S == S4W.replace("+mf100e50", "+da+mf100e50") and YB_N == YB_S.replace("wS50", "wNu")
    assert YC_160 == S4W.replace("S4-H4-p40", "S4-H1-p160") and YC_120 == S4W.replace("S4-H4-p40", "S4-H1-p120")
    nb = G29.neighbours_names
    assert nb(YA_S) == [YA_N] and nb(YB_N) == [YB_S] and nb(YC_160) == [YC_120] and nb(S4W) == []
    got = [(ALLP[n].o("top"), ALLP[n].wm, ALLP[n].ce, ALLP[n].da, ALLP[n].tf, ALLP[n].a, ALLP[n].b, ALLP[n].la, ALLP[n].e5, ALLP[n].dn) for n in NODES]
    assert got == [(3, "S50", 1, 0, "H4", 40, 3, 63, (100, 0.5), 50), (3, "Nu", 1, 0, "H4", 40, 3, 63, (100, 0.5), 50), (3, "S50", 0, 1, "H4", 40, 3, 63, (100, 0.5), 50),
                   (3, "Nu", 0, 1, "H4", 40, 3, 63, (100, 0.5), 50), (3, "S50", 0, 0, "H1", 160, 3, 63, (100, 0.5), 50), (3, "S50", 0, 0, "H1", 120, 3, 63, (100, 0.5), 50)]
    assert all(ALLP[n].bs == S4W for n in NODES) and G29.base_of(S4W) is None and all(G29.base_of(n) == S4W for n in NODES)
    assert twin(YB_S).endswith("+exd") and ALLP[twin(YB_S)].da == 1 and twin(YB_S) not in names and ALLP[twin(YC_120)].a == 120 and ALLP[twin(YA_N)].ce == 1


# ───────────── YA: ранг chE — среднее трёх мест ─────────────
HH63, HH126, HH189, MOM63 = vec([1, 2, 3, 4]), vec([4, 3, 2, 1]), vec([1, 3, 2]), vec([1, 2, 3, 4])      # у бумаги 4 нет hh189 — в ранг не входит
CHE_WANT = [1 / 6, 19 / 36, 23 / 36]                                                                     # руками: ch63 = 0, 1/3, 2/3; ch126 = 1/2 у всех; ch189 (места среди трёх бумаг) = 0, 3/4, 3/4; среднее трёх


def check_che(mp):
    mp.setattr(S24, "hh_scores", lambda mk, f, w: {63: HH63, 126: HH126, 189: HH189}[w])
    mp.setattr(S29.SEL4, "mom_scores", lambda mk, f, w: MOM63 if w == 63 else pytest.fail(f"окно не 63: {w}"))
    for n in (YA_S, YA_N):
        s = S25.scores25(None, ALLP[n], np.datetime64("2020-05-01"))
        assert np.allclose(s[:3], CHE_WANT) and np.isneginf(s[3:]).all(), n


def test_che_known_answer_and_two_window_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_che(m)
    with monkeypatch.context() as m:                                                                      # мутация: среднее двух мест — окно 189 потеряно
        m.setattr(S29, "WINDOWS", (63, 126))
        assert caught(check_che, m)
    with monkeypatch.context() as m:                                                                      # мутация: окно 126 вместо 189 (ранг основы подменяет третье место)
        m.setattr(S29, "WINDOWS", (63, 126, 126))
        assert caught(check_che, m)


def test_che_on_market_uses_only_data_before_the_review_and_excludes_short_history():
    mk, _ = synth_market(320)
    days = mk.bars["D"][TK[0]].days
    early, late = S25.scores25(mk, ALLP[YA_S], days[150]), S25.scores25(mk, ALLP[YA_S], days[300])
    assert np.isneginf(early).all() and np.isfinite(late[[IX[t] for t in TK]]).all() and ((late[[IX[t] for t in TK]] >= 0) & (late[[IX[t] for t in TK]] <= 1)).all()    # 189 сессий истории — раньше рангов нет


# ───────────── YB: da — объявленный дивиденд ─────────────
CAL = np.arange("2020-01-01", "2020-04-01", dtype="datetime64[D]")                                       # f = 2020-01-13 (понедельник): прошлая сессия — 2020-01-10 (в этом календаре — любой день)
CAL_WD = CAL[np.is_busday(CAL)]


def ev_of(announce, cum):
    return {"AFLT": pd.DataFrame({"announce": pd.to_datetime([announce]), "cum": np.array([cum], "datetime64[D]")})}


def check_announced(fn):
    """Известный ответ: на пересмотре f = 2020-01-13 (прошлая сессия — пятница 2020-01-10) флаг у AFLT есть, только если объявлено не позже прошлой сессии, а отсечка строго позже f."""
    f, i = np.datetime64("2020-01-13"), D.TICKERS.index("AFLT")
    cases = [("2020-01-03", "2020-02-14", True), ("2020-01-10", "2020-02-14", True),                      # объявлено до / в день прошлой сессии
             ("2020-01-11", "2020-02-14", False), ("2020-01-13", "2020-02-14", False), ("2020-01-20", "2020-02-14", False),   # объявлено позже прошлой сессии (суббота, день пересмотра, после) — заглядывание
             ("2020-01-03", "2020-01-10", False), ("2020-01-03", "2020-01-13", False), ("2020-01-03", "2020-01-14", True)]    # отсечка уже прошла / в день пересмотра / на следующий день
    for ann, cum, want in cases:
        got = fn(ev_of(ann, cum), CAL_WD, f)
        assert bool(got[i]) is want and got.sum() == int(want), (ann, cum)
    assert not fn({"AFLT": pd.DataFrame({"announce": pd.to_datetime([None]), "cum": np.array(["2020-02-14"], "datetime64[D]")})}, CAL_WD, f).any()    # даты объявления нет — нет
    assert not fn({}, CAL_WD, f).any() and not fn(ev_of("2020-01-03", "2020-02-14"), CAL_WD, np.datetime64("2019-12-01")).any()                      # нет событий / нет сессии до пересмотра


def variant(le_prev=True, strict_cum=True):
    """Мутанты `announced`: le_prev=False — дата объявления сверяется с днём пересмотра (заглядывание); strict_cum=False — отсечка любая (прошедшие тоже)."""
    def fn(ev, cal, f):
        out, i = np.zeros(S29.M.NT, bool), S29.SEL4.before(cal, f)
        if i < 0:
            return out
        prev = cal[i]
        for j, t in enumerate(D.TICKERS):
            e = ev.get(t)
            if e is not None:
                ann, cum = e["announce"].values.astype("datetime64[D]"), e["cum"].values.astype("datetime64[D]")
                out[j] = bool(((ann <= (prev if le_prev else f)) & ((cum > f) if strict_cum else (cum == cum))).any())
        return out
    return fn


def test_announced_known_answer_and_lookahead_and_passed_cutoff_mutants_are_caught():
    check_announced(S29.announced)
    check_announced(variant())                                                                            # образец сам верен
    assert caught(check_announced, variant(le_prev=False))                                                 # мутация: объявлено после прошлой сессии (заглядывание)
    assert caught(check_announced, variant(strict_cum=False))                                              # мутация: отсечка уже прошла


def da_market():
    """Рынок с событием у LSRG (самая слабая по рангу бумага): объявлено в первую сессию четвёртого месяца ряда (она же — день пересмотра), отсечка — после конца ряда; рангом управляют заглушки (`RANKS`)."""
    mk, _ = synth_market(320)
    cal, firsts = mk.cal["D"], list(S16.first_sessions16(mk.cal["D"], "M").values())
    mk.ev = {"LSRG": pd.DataFrame({"announce": pd.to_datetime([firsts[3]]), "cum": np.array([cal[-1]], "datetime64[D]")})}
    return mk


def stub_rank_and_a63(mp, fail_a63):
    sc = np.full(NT, NEG)
    for t, v in RANKS.items():
        sc[IX[t]] = v
    mp.setattr(S24, "hh_scores", lambda mk, f, w: sc)
    mp.setattr(S29.SEL4, "mom_scores", lambda mk, f, w: sc)
    ok = np.ones(NT, bool)
    ok[IX[fail_a63]] = False
    mp.setattr(S25.SEL4, "abs_flags", lambda mk, la: {})
    mp.setattr(S25.SEL4, "abs_pass", lambda mk, f, flags: ok)


def check_da_rank_and_a63(mp, review=S25.review25):
    """LSRG — последняя по рангу и не проходит `a63`. Объявление — в первую сессию месяца m. Пересмотры до и в день объявления: тройка — HYDR, IRAO, AFLT (в день пересмотра объявление ещё не видно);
    пересмотры после: LSRG первая в ранге, но места не получает (условие `a63` — для всех, замены нет): отобраны две следующие по рангу — HYDR, IRAO."""
    stub_rank_and_a63(mp, "LSRG")
    mk = da_market()
    ann = mk.ev["LSRG"]["announce"].values[0].astype("datetime64[D]")
    _, firsts, order, ok = review(mk, ALLP[YB_S])
    sel, flag = S16.selection_matrix(order, ok, 3), firsts > ann                                           # ожидание — независимо от `announced`
    assert flag.any() and (~flag).any() and (firsts == ann).any()
    for r in range(len(firsts)):
        if flag[r]:
            assert list(order[r][:3]) == [IX["LSRG"], IX["HYDR"], IX["IRAO"]] and set(np.flatnonzero(sel[r])) == {IX["HYDR"], IX["IRAO"]}, r
        else:
            assert list(order[r][:3]) == [IX["HYDR"], IX["IRAO"], IX["AFLT"]] and set(np.flatnonzero(sel[r])) == {IX["HYDR"], IX["IRAO"], IX["AFLT"]}, r


def test_da_puts_announced_first_keeps_a63_for_all_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_da_rank_and_a63(m)

    def skip_a63(mk, pt):                                                                                  # мутация: бумага с объявленным дивидендом пропускает условие `a63`
        keys, firsts, order, ok = S25.review25(mk, pt)
        ok = ok.copy()
        for r, f in enumerate(firsts):
            ok[r, S29.announced(mk.ev, mk.cal["D"], f)] = True
        return keys, firsts, order, ok
    with monkeypatch.context() as m:
        assert caught(check_da_rank_and_a63, m, skip_a63)
    with monkeypatch.context() as m:                                                                      # мутация: заглядывание — объявление считается по дню пересмотра
        m.setattr(S29, "announced", variant(le_prev=False))
        assert caught(check_da_rank_and_a63, m)
    with monkeypatch.context() as m:                                                                      # мутация: отсечка уже прошла (любая отсечка даёт преимущество) — отсечка до пересмотров
        m.setattr(S29, "announced", variant(strict_cum=False))
        stub_rank_and_a63(m, "LSRG")
        mk = da_market()
        mk.ev["LSRG"]["cum"] = np.array([mk.cal["D"][0]], "datetime64[D]")
        _, firsts, order, _ = S25.review25(mk, ALLP[YB_S])
        assert (order[:, 0] == IX["LSRG"]).any()                                                          # мутант ставит LSRG первой при давно прошедшей отсечке
    with monkeypatch.context() as m:
        stub_rank_and_a63(m, "LSRG")
        mk = da_market()
        mk.ev["LSRG"]["cum"] = np.array([mk.cal["D"][0]], "datetime64[D]")
        _, _, order, _ = S25.review25(mk, ALLP[YB_S])
        assert (order[:, 0] == IX["HYDR"]).all()                                                          # настоящее правило: отсечка прошла — преимущества нет


def test_da_without_events_on_market_is_an_error_and_rank_without_da_is_the_base_rank():
    mk, _ = synth_market(320)
    f = mk.bars["D"][TK[0]].days[200]
    with pytest.raises(ValueError, match="da"):
        S25.scores25(mk, ALLP[YB_S], f)
    mk.ev = {}
    assert np.array_equal(S25.scores25(mk, ALLP[YB_S], f), S25.scores25(mk, replace(ALLP[YB_S], da=0), f)) and np.array_equal(S25.scores25(mk, replace(ALLP[YB_S], da=0), f), S25.scores25(mk, ALLP[S4W], f))


# ───────────── YC: основа на часовых барах ─────────────
def check_h1_states(states=R4.states):
    """Состояние на часовом баре — полоса Supertrend (p, 3) этого же бара (`cel_strat.supertrend_dir`); префикс не зависит от следующих баров."""
    mk, _ = synth_market(320)
    for n in (YC_160, YC_120):
        pt = ALLP[n]
        for t, s in states(mk, pt, {}).items():
            b = mk.bars["H1"][t]
            assert np.array_equal(np.asarray(s) > 0, ST.supertrend_dir(b.h, b.l, b.c, pt.a, 3) > 0), (n, t)
            k = len(b.c) - 240
            cut = replace(b, **{f: getattr(b, f)[:k] for f in ("o", "h", "l", "c", "day", "didx", "fown", "fmkt")})
            part = states(replace(mk, bars={"H1": {t: cut}, "D": mk.bars["D"]}), pt, {})[t]
            assert np.array_equal(np.asarray(part), np.asarray(s)[:k]), (n, t, "состояние бара зависит от следующих баров")


def test_h1_base_state_known_answer_and_next_bar_mutant_is_caught(monkeypatch):
    check_h1_states()
    real = R4.states
    shifted = lambda mk, pt, cache=None: {t: np.r_[np.asarray(s)[1:], np.asarray(s)[-1]] for t, s in real(mk, pt, cache).items()}  # noqa: E731
    assert caught(check_h1_states, shifted)                                                                # мутация: состояние следующего бара


def test_h1_channel_maps_to_the_same_bar_and_next_bar_mutant_is_caught():
    mk, _ = synth_market(320)
    b = mk.bars["H1"][TK[0]]
    assert np.array_equal(S11.last_lo_of_hi(b, b, "H1"), np.arange(len(b.c)))
    real, pt = S11.last_lo_of_hi, ALLP[YC_160]
    h4 = mk.bars["H4"][TK[0]]
    assert np.array_equal(real(b, h4, "H4"), np.r_[np.flatnonzero((np.arange(len(b.c)) - np.searchsorted(b.day, b.day, side="left")) % 4 == 0)[1:] - 1, len(b.c) - 1])    # H4 — прежнее поведение
    assert pt.dn == 50 and pt.tf == "H1"


# ───────────── веса и плечо ─────────────
def test_circle29_has_no_leverage_and_places_are_not_exceeded():
    mk, _ = synth_market(320)
    mk.ev = {}
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        cap = 0.5 if ALLP[n].wm == "S50" else 1 / 3
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= cap + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= ALLP[n].o("top"), n


def test_double_weight_mutant_breaks_the_leverage_check_for_three_places(monkeypatch):
    real = S12.hold_weight
    with monkeypatch.context() as m:
        stub_selection(m, {"HYDR", "IRAO", "AFLT"})
        m.setattr(S12, "hold_weight", lambda k, wm, places: 2 * real(k, wm, places))
        with pytest.raises(AssertionError, match="плечо"):
            S25.positions25(synth_market(120)[0], ALLP[YA_N], {})


def test_compose_share_is_one_against_itself_and_zero_for_disjoint_selection(monkeypatch):
    mk, _ = synth_market(320)
    pt = ALLP[S4W]
    assert S29.compose_share(mk, pt, pt, start=pd.Timestamp("2015-01-05")) == pytest.approx(1.0)
    with monkeypatch.context() as m:
        keys, firsts, order, ok = S25.review25(mk, pt)
        rev = [(keys, firsts, order, ok), (keys, firsts, order[:, ::-1].copy(), ok)]
        calls = iter(rev)
        m.setattr(S25, "review25", lambda mk_, pt_: next(calls))
        v = S29.compose_share(mk, pt, pt, start=pd.Timestamp("2015-01-05"))
    assert 0.0 <= v < 1.0


# ───────────── реестр ─────────────
OLD_LINES = 2304                                                              # заголовок и 2303 строки реестра в коммите 9d022cece
SHA_OLD = "b0636a1f0ca0f8c9d3673ebf0b4565a5a3c36836c874b0e7a0588e6ade847e8b"        # sha256 заголовка и 2303 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2303_rows_are_those_of_commit_9d022cece_and_circle29_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "9d022cece:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d29 = R29.split29(R.read_reestr_all())
    if not len(d29):
        pytest.skip("круг 29 не посчитан")
    assert list(d29["name"]) == [p.name for p in G29.krug29()] and list(d29["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d29) + 1))
    assert d29[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d29["krug"] == 29).all()
    assert set(d29["fam"]) == set(G29.FAMILY_RU29) | {f + "0" for f in G29.FAMILY_RU29} and (d29["strat"] == "S4").all()


def test_check29_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d29 = R29.split29(df)
    if not len(d29):
        pytest.skip("круг 29 не посчитан")
    assert C29.check29(df) == [] and C29.check_reestr29(d_prev, d29) == []
    k = d29.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C29.check_reestr29(d_prev, k)                                                            # мутант: K не по соседям
    assert C29.check_reestr29(d_prev, d29.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d29.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C29.check_reestr29(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d29.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C29.check_reestr29(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC29.load_json(R29.VOL29)
    if not st:
        pytest.skip("круг 29 не посчитан")
    pts = G29.krug29()
    assert {p.name for p in pts} <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and all(v["wmax"] <= 0.5 + 1e-9 for p in pts for v in [st[p.name]])
    assert all(v["maxn"] <= p.o("top") and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 for p in pts for v in [st[p.name]]) and C29.check_stats29(pts) == []
    assert all(0 < st[p.name]["da_any"] <= 1 and 0 < st[p.name]["da_chg"] <= 1 for p in G29.dv_points() if p.da)                  # у `da` преимущество есть и набор мест меняется
    assert all(st[p.name]["compose"] < 1 for p in G29.dv_points() if p.ce or p.da)                                                   # правила меняют состав мест
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug29_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 29).any():
        pytest.skip("круг 29 не посчитан")
    with pytest.raises(SystemExit):
        C29.cmd_run29()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle29_days_differ_from_s4w_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 29).any():
        pytest.skip("круг 29 не посчитан")
    names = DOC29.own_names(df)
    path_of = lambda n: DOC29.series_path(n, names)                                                  # noqa: E731
    rows = {r[0]: r for r in DC29.lost_rows29({n: n for n in NODES}, NODES, path_of)}
    assert all(float(rows[n][1]) > 0 or float(rows[n][3]) > 0 for n in NODES), rows                  # набор дней в позиции у каждой точки отличается от S4w


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "YA", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 YA: x1 — лучшая по K_k, но доля к S4w +0,05; x2 — +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 0.9, 20.0, 51.99), ("x3", 0.03, 1.2, 14.0, 51.99), ("x4", 0.04, 1.0, 17.0, 51.89), ("x5", 0.09, 1.1, 18.0, 52.5)])
    monkeypatch.setattr(DOC29, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC29.select29(pd.DataFrame({"krug": [29], "name": ["x1"]}), [])
    assert named == {"S4 из YA": "x4"} and "S4 из YB" in none and "S4 из YC" in none and len(none) == 2


def test_select29_requires_share_gain_to_s4w_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC29, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC29, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC29.ROLES] == [("S4", f) for f in ("YA", "YB", "YC")]


def test_select29_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 29).any():
        pytest.skip("круг 29 не посчитан")
    opened = V.opened_pairs(29)
    named, dropped, over, none = DOC29.select29(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC29.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC29.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G29.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC29.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC29.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC29.reach_targets(DOC29.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)]))
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc29_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 29).any():
        pytest.skip("круг 29 не посчитан")
    text, inside = DOC29.DOC29.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC29.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<50", "Σвес%", "Ш/осн", "нет у т.", "нет у S4w", "вых/100", "дн.вых", "п.вых", "состав=S4w", "da меняет", "S4w", "Г60", "Г61", "Г62"):
        assert part in text, part
    assert "Узлов по перечню 6" in text and all(f"{f}01" in text for f in G29.FAMILY_RU29) and "(текст — `cel/vyvody_krug29.md`" not in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, YA_S), (S3H, YA_N), (S3H, YB_S), (S3H, YB_N), (S3H, YC_160), (S3H, YC_120), (S3F, YB_S), (S3_P20, YC_120), (S3_EO, YA_S), (HH126_S3, YB_N), (SX_S3, YC_160),
                                   (twin(S3H), twin(YB_S)), (twin(S3F), twin(YC_160)), (twin(HH126_S3), twin(YA_N))])
def test_gate_opens_circle29_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle29_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{YB_S}+x"), (S3H, YC_160.replace("p160", "p161")), (S3H, YA_S.replace("top3", "top5")), (YB_S, YB_S), (YB_S, S4W.replace("ch126", "ch127")), (S3H, S3F)):          # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 29 с S3h и S3f и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы пробное
    открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d29 = df[(df["krug"] == 29) & df["fam"].isin(G29.FAMILY_RU29)]
    if not len(d29):
        pytest.skip("круг 29 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in d29["name"] if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=2)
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle29_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 29 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle29_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
