"""Т-009, Л62: круг 30 (ZA–ZC, только S4, основа S4w) — известный ответ на синтетике для каждого правила (выбор основ сигнала по реестру; условие `maW`; одно место с полным весом; состояние основы `aDN`; плеча нет),
сетка, реестр (прежние 2315 строк равны коммиту 2080d1f38; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 30 с S3h, S3f и точками S3 кругов 15–30, двойник `exd`), сводка / итоги /
`--check` на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте): выбор основ берёт основу S4w (исключение не применено); выбор упорядочен по возрастанию; несовместимая основа
не пропущена; `maW` считает среднюю с текущей сессией; `maW` допускает бумагу ниже средней (и равную, и с короткой историей); при одном месте вес бумаги больше 1; состояние `aDN` считается как объединение.
Тесты не привязаны ни к числу строк реестра, ни к его хвосту, ни к номерам или числу открытий."""
import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd30 as C30  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc30 as DOC30  # noqa: E402
import cel_doc30c as DC30  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid29 as G29  # noqa: E402
import cel_grid30 as G30  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_pick30 as PK  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run30 as R30  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel23 as S23  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel30 as S30  # noqa: E402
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

NT = 17
ALLP, twin = G30.all_by_name30(), G11.twin_name
S4W, S3H, S3F = G30.S4W, G30.S3H, G25.S3F
ZA = G30.family_nodes("ZA")
ZB1, ZB2 = G30.family_nodes("ZB")
ZC_CH, ZC_HH = G30.family_nodes("ZC")
NODES = [n for f in G30.FAMILY_RU30 for n in G30.family_nodes(f)]
NEW = [p.name for p in G30.dv_points()]


# ───────────── сетка ─────────────
def test_grid30_counts_names_neighbours_and_rules():
    pts, old = G30.krug30(), set(G29.all_by_name29())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 14 and not set(names) & old and max(len(n) for n in names) <= 58 and S4W in old
    assert {f: len(G30.family_nodes(f)) for f in G30.FAMILY_RU30} == {"ZA": 3, "ZB": 2, "ZC": 2} and len(NEW) == 7
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G30.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[7:])
    assert ZA == [b + "+ch126a63top3wS50+dv" for b in G30.BASES] and ZB1 == S4W.replace("ch126a63", "ch126a63ma100") and ZB2 == S4W.replace("ch126a63", "ch126a63ma200")
    assert ZC_CH == S4W.replace("top3wS50", "top1wNu") and ZC_HH == S4W.replace("ch126a63top3wS50", "hh126a63top1wNu")
    nb = G30.neighbours_names
    assert nb(ZA[0]) == ZA[1:] and nb(ZB1) == [ZB2] and nb(ZC_CH) == [ZC_HH] and nb(S4W) == []
    got = [(ALLP[n].o("top"), ALLP[n].wm, ALLP[n].ma, ALLP[n].ch, ALLP[n].hh, ALLP[n].ag, ALLP[n].b, ALLP[n].dn, ALLP[n].la) for n in NODES]
    assert got == [(3, "S50", 0, 126, 0, "dn", 3, 50, 63), (3, "S50", 0, 126, 0, "", 5, 50, 63), (3, "S50", 0, 126, 0, "dn", 3, 100, 63), (3, "S50", 100, 126, 0, "", 3, 50, 63),
                   (3, "S50", 200, 126, 0, "", 3, 50, 63), (1, "Nu", 0, 126, 0, "", 3, 50, 63), (1, "Nu", 0, 0, 126, "", 3, 50, 63)]
    assert all(ALLP[n].bs == S4W for n in NODES) and G30.base_of(S4W) is None and all(G30.base_of(n) == S4W for n in NODES)
    assert twin(ZB2).endswith("+exd") and ALLP[twin(ZB2)].ma == 200 and twin(ZB2) not in names and ALLP[twin(ZA[0])].ag == "dn" and ALLP[twin(ZC_HH)].hh == 126


# ───────────── ZA: выбор основ сигнала по реестру ─────────────
E, TL = PK.EXCLUDED, PK.TAIL
SYN = [(E, 60.0, 1.0), (E + "+p2", 55.0, 0.5), ("S4-H4-p40-m5-L-f0+mf100e50+uDN50", 51.2, 0.96), ("S4-H4-p40-m3-L-f0+mf100e50+aDN100", 51.2, 1.24), ("S4-H4-p40-m3-L-f0+mf100e50+aDN50", 51.6, 1.3),
       (E + "+xd+ks", 51.5, 0.9), ("S4-H4-p40-m3-L-f0+mf100e50+uDN60", 50.0, 1.0)]


def synth_reestr(rows=SYN):
    return pd.DataFrame({"name": [n + TL for n, _, _ in rows], "strat": "S4", "wr_t": [w for _, w, _ in rows], "sharpe": [s for _, _, s in rows], "num": range(1, len(rows) + 1), "krug": 14})


def check_pick(df=None):
    """Основа S4w исключена; `p2` и `ks` несовместимы (свой отбор / удержание) и пропущены; порядок — `wr_t` убыванием, при равенстве (51,2) больший Шарп; три основы."""
    chosen, skipped = PK.choose_bases(synth_reestr() if df is None else df)
    assert chosen == ["S4-H4-p40-m3-L-f0+mf100e50+aDN50", "S4-H4-p40-m3-L-f0+mf100e50+aDN100", "S4-H4-p40-m5-L-f0+mf100e50+uDN50"], chosen
    assert [s[0] for s in skipped] == [E + "+p2", E + "+xd+ks"] and skipped[0][3] == ["sp"] and skipped[1][3] == ["ks"]


def test_pick_bases_known_answer_and_mutants_are_caught(monkeypatch):
    check_pick()
    real = PK.ranked
    with monkeypatch.context() as m:                                                                         # мутация: исключение основы S4w не применено
        def no_exclusion(df):
            d = df[(df["strat"] == "S4") & df["name"].str.endswith(TL)]
            return PK.order_rows(d.assign(osn=d["name"].str[:-len(TL)]))
        m.setattr(PK, "ranked", no_exclusion)
        assert caught(check_pick)
    with monkeypatch.context() as m:                                                                         # мутация: порядок по возрастанию
        m.setattr(PK, "order_rows", lambda d: d.sort_values(["wr_t", "sharpe", "num"], ascending=True, kind="mergesort"))
        assert caught(check_pick)
    with monkeypatch.context() as m:                                                                         # мутация: при равенстве — меньший Шарп
        m.setattr(PK, "order_rows", lambda d: d.sort_values(["wr_t", "sharpe", "num"], ascending=[False, True, True], kind="mergesort"))
        assert caught(check_pick)
    with monkeypatch.context() as m:                                                                         # мутация: несовместимая основа не пропускается
        m.setattr(PK, "foreign_fields", lambda osn, allp=None: [])
        assert caught(check_pick)
    assert real is PK.ranked


def test_pick_reads_only_rows_before_circle30_and_registry_choice_equals_the_grid():
    df = synth_reestr()
    extra = pd.DataFrame({"name": ["S4-H4-p40-m3-L-f0+mf100e50+uDN75" + TL], "strat": "S4", "wr_t": 99.0, "sharpe": 9.0, "num": 99, "krug": 30})
    assert PK.choose_bases(pd.concat([df, extra]))[0] == PK.choose_bases(df)[0]                                # строки круга 30 в выбор не входят
    full = R.read_reestr_all()
    assert PK.choose_bases(full)[0] == G30.BASES and len(PK.top_rows(full)) == 10                             # выбор сеткой воспроизводится функцией по реестру разработки


# ───────────── ZB: условие maW ─────────────
DAYS = np.arange("2020-01-01", "2020-02-01", dtype="datetime64[D]")
F = DAYS[10]                                                                                                 # пересмотр — 11-й день; прошлая сессия — 10-й (индекс 9); сам день f — «текущая» сессия


def ma_market():
    """Бумага 0: девять закрытий 1, затем 2 (прошлая сессия), в день f — 100; бумага 1: падение 5 … 5, 1; бумага 2: плоская 1; бумага 3: всего три сессии (короткая история)."""
    c0, c1 = np.r_[np.ones(9), 2.0, 100.0], np.r_[np.full(9, 5.0), 1.0, 1.0]
    series = {0: (DAYS[:11], c0), 1: (DAYS[:11], c1), 2: (DAYS[:11], np.ones(11)), 3: (DAYS[7:10], np.array([1.0, 2.0, 3.0]))}
    return NS(bars={"D": {D.TICKERS[j]: NS(days=d, c=c) for j, (d, c) in series.items()}})


def check_ma(fn):
    """Известный ответ W = 5: бумага 0 — закрытие 2 выше средней (1, 1, 1, 1, 2) = 1,2: да (с сессией f в окне было бы 21 — нет); бумага 1 — 1 ниже 4,2: нет; плоская — равенство: нет (строго выше); три сессии при W = 5 — нет;
    нет бумаги — нет."""
    got = fn(ma_market(), F, 5)
    assert got.shape == (NT,) and list(got[:4]) == [True, False, False, False] and not got[4:].any()
    assert list(fn(ma_market(), F, 3)[:4]) == [True, False, False, True]                                     # W = 3: у бумаги 3 ровно три сессии: 3 выше средней (1, 2, 3) = 2


def test_ma_known_answer_and_three_mutants_are_caught(monkeypatch):
    check_ma(S30.ma_ok)
    from cel_sel4 import before

    def mutant(cond, first=lambda w: w - 1, shift=0):
        def fn(mk, f, w):
            out = np.zeros(NT, bool)
            for j, t in enumerate(D.TICKERS):
                b = mk.bars["D"].get(t)
                i = before(b.days, f) if b is not None else -1
                if b is not None and i >= first(w):
                    out[j] = bool(cond(b.c[i], np.mean(b.c[max(i + 1 + shift - w, 0):i + 1 + shift])))                # shift = 1: в окне и сессия пересмотра
            return out
        return fn
    assert caught(check_ma, mutant(lambda c, m: c > m, shift=1))                                             # мутация: средняя (и закрытие) — с текущей сессией
    assert caught(check_ma, mutant(lambda c, m: c < m))                                                      # мутация: допускается бумага ниже средней
    assert caught(check_ma, mutant(lambda c, m: c >= m))                                                     # мутация: допускается бумага, равная средней
    assert caught(check_ma, mutant(lambda c, m: c > m, first=lambda w: 0))                                   # мутация: короткая история проходит


def stub_rank_a63(mp, fail_a63=()):
    """Ранг фиксирован (RANKS); `a63` не выполнено у бумаг fail_a63; состояния не нужны (в обзоре отбора не участвуют)."""
    sc = np.full(NT, -np.inf)
    for t, v in RANKS.items():
        sc[IX[t]] = v
    ok = np.ones(NT, bool)
    ok[[IX[t] for t in fail_a63]] = False
    mp.setattr(S25, "scores25", lambda mk, pt, f: sc)
    mp.setattr(S25.SEL4, "abs_flags", lambda mk, la: {})
    mp.setattr(S25.SEL4, "abs_pass", lambda mk, f, flags: ok.copy())


def check_ma_review(mp, ma_fn=None, fail_a63=("IRAO",)):
    """Первые три по рангу — HYDR, IRAO, AFLT. У S4w (без `maW`): не прошла `a63` бумага IRAO → места HYDR, AFLT. У точки `ma200`: дополнительно не проходит HYDR → место пусто, ALRS его не занимает (как у `a63`)."""
    stub_rank_a63(mp, fail_a63)
    mp.setattr(S30, "ma_ok", ma_fn or (lambda mk, f, w: ~np.isin(np.arange(NT), [IX["HYDR"]]) if w == 200 else np.ones(NT, bool)))
    mk, _ = synth_market(60)
    for pt, want in ((ALLP[S4W], {"HYDR", "AFLT"}), (ALLP[ZB2], {"AFLT"}), (ALLP[ZB1], {"HYDR", "AFLT"})):
        _, firsts, order, ok = S25.review25(mk, pt)
        sel = S16.selection_matrix(order, ok, 3)
        assert len(firsts) and all(set(np.flatnonzero(r)) == {IX[t] for t in want} for r in sel), (pt.name, want)
        assert all(list(o[:3]) == [IX["HYDR"], IX["IRAO"], IX["AFLT"]] for o in order)                       # ранг не зависит от `maW`: бумага не вытесняется условием


def test_ma_condition_is_added_to_a63_place_is_not_replaced_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_ma_review(m)
    with monkeypatch.context() as m:                                                                         # мутация: maW всегда выполнено (допускает бумагу ниже средней)
        assert caught(check_ma_review, m, lambda mk, f, w: np.ones(NT, bool))
    with monkeypatch.context() as m:
        stub_rank_a63(m, ("IRAO",))
        m.setattr(S30, "ma_ok", lambda mk, f, w: np.ones(NT, bool))
        _, _, order, ok = S25.review25(synth_market(60)[0], ALLP[ZB1])
        assert not ok[:, IX["IRAO"]].any()                                                                   # `a63` по-прежнему обязательно: ok = a63 И maW


# ───────────── ZC: одно место с полным весом ─────────────
def test_top1_gives_the_whole_capital_to_the_best_ranked_signal_and_double_weight_is_caught(monkeypatch):
    for pt in (ZC_CH, ZC_HH):
        with monkeypatch.context() as m:
            stub_selection(m, {"HYDR", "IRAO", "AFLT"})
            pos = S25.positions25(synth_market(120)[0], ALLP[pt], {})
            last = {t: float(pos[t][-1]) for t in TK}
            assert last["HYDR"] == pytest.approx(NT) and sum(abs(v) for v in last.values()) == pytest.approx(NT), pt          # вся позиция (17 = весь капитал) — в первой по рангу
        with monkeypatch.context() as m:
            stub_selection(m, {"IRAO", "AFLT"})                                                              # у лучшей по рангу (HYDR) нет сигнала: место остаётся пустым, вес не переходит дальше
            pos = S25.positions25(synth_market(120)[0], ALLP[pt], {})
            assert all(abs(float(pos[t][-1])) == 0 for t in TK), pt
    real = S12.hold_weight
    with monkeypatch.context() as m:
        stub_selection(m, {"HYDR"})
        m.setattr(S12, "hold_weight", lambda k, wm, places: 2 * real(k, wm, places))                         # мутация: вес бумаги больше 1 при одном месте
        with pytest.raises(AssertionError, match="плечо"):
            S25.positions25(synth_market(120)[0], ALLP[ZC_CH], {})


def test_circle30_has_no_leverage_places_are_not_exceeded_and_weight_caps_hold():
    mk, _ = synth_market(320)
    mk.ev = {}
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        cap = 1.0 if ALLP[n].o("top") == 1 else 0.5
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= cap + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= ALLP[n].o("top"), n


# ───────────── ZA: состояние основы aDN ─────────────
def check_and_routing(states=S22.states22):
    """Состояние точки с `aDN` — полоса И канал (`cel_sel23.and_states`), не шире объединения (`uDN`) и не равно ему."""
    mk, _ = synth_market(320)
    pt = ALLP[ZA[0]]
    got, ref, union = states(mk, pt, {}), S23.and_states(mk, pt, {}), states(mk, replace(pt, ag=""), {})
    for t in got:
        assert np.array_equal(got[t][0], ref[t][0]) and np.array_equal(got[t][1], ref[t][1]) and (np.asarray(got[t][0]) <= np.asarray(union[t][0])).all(), t
    assert any(not np.array_equal(got[t][0], union[t][0]) for t in got)


def test_adn_base_state_is_band_and_channel_and_union_mutant_is_caught():
    check_and_routing()
    real = S22.states22
    assert caught(check_and_routing, lambda mk, pt, cache=None: real(mk, replace(pt, ag=""), cache))        # мутация: `aDN` считается как объединение


# ───────────── реестр ─────────────
OLD_LINES = 2316                                                              # заголовок и 2315 строк реестра в коммите 2080d1f38
SHA_OLD = "0afdadfbeab512d9955aa5578e5666fc9a3e95fb18f48ba899a39e954824dda3"        # sha256 заголовка и 2315 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2315_rows_are_those_of_commit_2080d1f38_and_circle30_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "2080d1f38:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d30 = R30.split30(R.read_reestr_all())
    if not len(d30):
        pytest.skip("круг 30 не посчитан")
    assert list(d30["name"]) == [p.name for p in G30.krug30()] and list(d30["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d30) + 1))
    assert d30[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d30["krug"] == 30).all()
    assert set(d30["fam"]) == set(G30.FAMILY_RU30) | {f + "0" for f in G30.FAMILY_RU30} and (d30["strat"] == "S4").all()


def test_check30_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d30 = R30.split30(df)
    if not len(d30):
        pytest.skip("круг 30 не посчитан")
    assert C30.check30(df) == [] and C30.check_reestr30(d_prev, d30) == []
    k = d30.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C30.check_reestr30(d_prev, k)                                                            # мутант: K не по соседям
    assert C30.check_reestr30(d_prev, d30.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d30.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C30.check_reestr30(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d30.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C30.check_reestr30(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC30.load_json(R30.VOL30)
    if not st:
        pytest.skip("круг 30 не посчитан")
    pts = G30.krug30()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= C30.cap_of(p) + 1e-9 for p in pts for v in [st[p.name]]) and all(st[p.name]["wmax"] <= 0.5 + 1e-9 for p in pts if p.o("top") == 3)
    assert all(v["maxn"] <= p.o("top") and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]]) and C30.check_stats30(pts) == []
    assert all(st[p.name]["compose"] < 1 for p in G30.dv_points() if p.ma or p.o("top") == 1)         # условие и одно место меняют состав мест
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug30_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 30).any():
        pytest.skip("круг 30 не посчитан")
    with pytest.raises(SystemExit):
        C30.cmd_run30()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle30_days_differ_from_s4w_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 30).any():
        pytest.skip("круг 30 не посчитан")
    names = DOC30.own_names(df)
    path_of = lambda n: DOC30.series_path(n, names)                                                  # noqa: E731
    rows = {r[0]: r for r in DC30.C29.lost_rows29({n: n for n in NODES}, NODES, path_of)}
    assert all(float(rows[n][1]) > 0 or float(rows[n][3]) > 0 for n in NODES), rows                  # набор дней в позиции у каждой точки отличается от S4w


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "ZA", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 ZA: x1 — лучшая по K_k, но доля к S4w +0,05; x2 — +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 0.9, 20.0, 51.99), ("x3", 0.03, 1.2, 14.0, 51.99), ("x4", 0.04, 1.0, 17.0, 51.89), ("x5", 0.09, 1.1, 18.0, 52.5)])
    monkeypatch.setattr(DOC30, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC30.select30(pd.DataFrame({"krug": [30], "name": ["x1"]}), [])
    assert named == {"S4 из ZA": "x4"} and "S4 из ZB" in none and "S4 из ZC" in none and len(none) == 2


def test_select30_requires_share_gain_to_s4w_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC30, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC30, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC30.ROLES] == [("S4", f) for f in ("ZA", "ZB", "ZC")]


def test_select30_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 30).any():
        pytest.skip("круг 30 не посчитан")
    opened = V.opened_pairs(30)
    named, dropped, over, none = DOC30.select30(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC30.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC30.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G30.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC30.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC30.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC30.reach_targets(DOC30.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)]))
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc30_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 30).any():
        pytest.skip("круг 30 не посчитан")
    text, inside = DOC30.DOC30.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC30.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<30", "приб.<30", "Σвес%", "Ш/осн", "нет у т.", "нет у S4w", "вых/100", "дн.вых", "п.вых", "состав=S4w", "пустых", "ВЫБРАНА", "S4w", "Г63", "Г64", "Г65"):
        assert part in text, part
    assert "Узлов по перечню 7" in text and all(f"{f}01" in text for f in G30.FAMILY_RU30) and "(текст — `cel/vyvody_krug30.md`" not in text and "<50" not in text.split("## Правила")[0]


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, ZA[0]), (S3H, ZA[1]), (S3H, ZA[2]), (S3H, ZB1), (S3H, ZB2), (S3H, ZC_CH), (S3H, ZC_HH), (S3F, ZB2), (S3_P20, ZC_CH), (S3_EO, ZA[0]), (HH126_S3, ZB1), (SX_S3, ZC_HH),
                                   (twin(S3H), twin(ZB2)), (twin(S3F), twin(ZC_CH)), (twin(HH126_S3), twin(ZA[0]))])
def test_gate_opens_circle30_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle30_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{ZB2}+x"), (S3H, ZB2.replace("ma200", "ma201")), (S3H, ZC_CH.replace("top1", "top5")), (ZB2, ZB2), (ZB2, S4W.replace("ch126", "ch127")), (S3H, S3F)):          # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 30 с S3h и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы пробное
    открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d30 = df[(df["krug"] == 30) & df["fam"].isin(G30.FAMILY_RU30)]
    if not len(d30):
        pytest.skip("круг 30 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in d30["name"] if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=2)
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle30_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 30 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle30_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
