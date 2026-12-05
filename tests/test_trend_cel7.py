"""Т-004, Л25: круг 7 — известные ответы на синтетике: AD (ансамбль окон отбора: бумага, отобранная одним окном из двух, получает половину доли; сумма весов = 1), AE (средняя позиция наборов
параметров: вход из нуля средней позиции, комиссия на |Δ средней позиции| с взаимозачётом), AG (веса AD × средняя позиция AE), AF на новой основе (правила W круга 5), волатильность портфеля;
сетка (70), K_t по решётке круга 7, реестр, названные варианты, ворота для точек круга 7.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): в AD окно видит текущую сессию; в AD сумма весов > 1 (сумма вместо среднего); в AE комиссия считается по
каждому набору без взаимозачёта либо не считается; в AE отбор делается по данным месяца (после усреднения за месяц), а не до первой сессии; K_t берёт соседей другого семейства; волатильность без √252.
Тест в сеть и к данным ≥ 2022 не ходит (реестр и сохранённые ряды читаются из репозитория)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc7 as DOC7  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid6 as G6  # noqa: E402
import cel_grid7 as G7  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run5 as R5  # noqa: E402
import cel_run7 as R7  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel7 as S7  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel3 import gate_kw, mk3_from  # noqa: E402
from test_trend_cel4 import first_of_period, inclusive, key_at  # noqa: E402
from test_trend_cel5 import p5, w_case  # noqa: E402

TK = {t: D.TICKERS.index(t) for t in ("AFLT", "ALRS", "SBER")}
PTS = {p.name: p for p in G7.krug7()}


# ───────────── сетка ─────────────
def test_grid7_counts_names_bases_and_neighbours_stay_inside_family_base_set():
    pts = G7.krug7()
    fam = {f: sum(p.fam == f for p in pts) for f in ("AD", "AE", "AF", "AG")}
    assert len(pts) == 70 and fam == {"AD": 36, "AE": 12, "AF": 16, "AG": 6} and len({p.name for p in pts}) == 70 and all(R4.is_nw(p) for p in pts)
    assert [len(v) for v in G7.PSETS.values()] == [4, 2, 6, 2] and G7.WSETS == {"E1": (63, 126), "E2": (63, 126, 252), "E3": (21, 63, 126)}
    old = set(G6.all_by_name6())
    assert [p.name for p in pts if p.name in old] == []                                                   # имена не пересекаются с кругами 1–6
    assert sorted(p.name for p in pts if p.name.endswith("+r7")) == ["S3-H1-N50-MN-L-f0+cs200top2wNu+r7", "S3-H1-N50-MN-L-f0+cs200top3wNu+r7",
                                                                    "S3-H1-N50-MN-L-f0+sw200top2wNu+r7", "S3-H1-N50-MN-L-f0+sw200top3wNu+r7"]   # дубли круга 5 — новые точки по перечню
    assert {(p.strat, p.tf, p.a, p.b) for p in pts if p.fam == "AD"} == {(s, "H1", a, b) for s, _, a, b, _ in G7.BASES7}
    assert {p.o("top") for p in pts if p.fam == "AF"} == {2, 3} and {p.sm for p in pts if p.fam == "AF"} == {200} and {p.sel for p in pts if p.fam == "AF"} == {"W", "X"}
    assert all(p.shorts == (p.sel == "W") for p in pts if p.fam == "AF")
    assert PTS["S3-H1-N50-MN-L-f0+ew63_126top3wNu"].wins == (63, 126) and PTS["S3-H1-ensP2-L-f0+lm63top2wNu"].sets == ((50, 1), (100, 1))
    assert PTS["S4-H1-ensP6-L-f0+ew63_126_252top4wNu"].wins == (63, 126, 252) and len(PTS["S4-H1-ensP6-L-f0+ew63_126_252top4wNu"].sets) == 6
    for p in pts:
        nb = G7.neighbours_names(p.name)
        assert nb and all(q in PTS and PTS[q].fam == p.fam and PTS[q].strat == p.strat and getattr(PTS[q], "ew", ()) == getattr(p, "ew", ()) and getattr(PTS[q], "ep", ()) == getattr(p, "ep", ()) and
                          PTS[q].base == p.base[:-len(p.base.split("+")[1])] + PTS[q].base.split("+")[1] and abs(PTS[q].o("top") - p.o("top")) == 1 for q in nb)
        assert len(nb) == (1 if p.o("top") in (2, 4) or p.fam == "AF" else 2)                           # шаг по N: крайний — один сосед, N = 3 — два (AF: N {2, 3} — один)
    assert sorted(G7.neighbours_names("S3-H1-N50-MN-L-f0+ew63_126top3wNu")) == ["S3-H1-N50-MN-L-f0+ew63_126top2wNu", "S3-H1-N50-MN-L-f0+ew63_126top4wNu"]
    assert set(G7.member_names("S4", "P6", 3)) <= set(G6.all_by_name6()) and len(G7.member_names("S3", "P4", 2)) == 4


# ───────────── AD: ансамбль окон отбора ─────────────
def ad_case(jump_at=None, n=200):
    """AFLT растёт 1 % в день последние 10 сессий перед f (сильнейший за окно 10), ALRS — 1 % в день с f−50 до f−10 (сильнейший за окно 40); SBER стоит и обваливается вверх на jump_at."""
    t = np.arange(n)
    days = pd.bdate_range("2020-01-06", periods=n)
    f = first_of_period(days, "M", 110)
    a = 100 * 1.01 ** np.maximum(0, t - (f - 10))
    b = 100 * 1.01 ** np.clip(t - (f - 50), 0, 40)
    jump = f if jump_at is None else jump_at
    c = np.where(t < jump, 100.0, 300.0)
    mk, _ = mk3_from({"AFLT": a, "ALRS": b, "SBER": c}, [100.0] * n, start="2020-01-06")
    return mk, days, f


def check_ad():
    mk, days, f = ad_case()
    w = S7.month_weights(mk, (10, 40), 1)[key_at(days, f, "M")]
    assert w[TK["AFLT"]] == pytest.approx(0.5) and w[TK["ALRS"]] == pytest.approx(0.5) and w[TK["SBER"]] == 0.0      # каждая отобрана одним окном из двух — половина доли 1/N
    assert w.sum() == pytest.approx(1.0)                                                                             # сумма весов = 1


def test_ad_half_share_sum_one_and_mutations(monkeypatch):
    check_ad()
    m = [np.array([1, 1, 0, 0], bool), np.array([0, 1, 1, 0], bool)]
    assert list(S7.ad_weights(m, 2)) == [0.25, 0.5, 0.25, 0.0] and S7.ad_weights(m, 2).sum() == 1.0              # N = 2: общая бумага — полный вес 1/2, остальные — по 1/4
    monkeypatch.setattr(S7, "ad_weights", lambda masks, n: np.sum([np.asarray(x, float) for x in masks], axis=0) / n)       # мутация: сумма вместо среднего (сумма весов 2)
    assert caught(check_ad)
    monkeypatch.undo()
    monkeypatch.setattr(SEL4, "before", inclusive)                                                                   # мутация: окно видит текущую сессию (SBER обвал на первой сессии месяца)
    assert caught(check_ad)


def test_ad_window_without_history_gives_cash_not_more_weight():
    mk, days, f = ad_case()
    w = S7.month_weights(mk, (10, 400), 1)[key_at(days, f, "M")]                                                     # окно 400 сессий истории не имеет: его доля — деньги
    assert w.sum() == pytest.approx(0.5) and w[TK["AFLT"]] == pytest.approx(0.5)


# ───────────── AE: средняя позиция наборов, комиссия ─────────────
def check_ae_cost():
    b = mkbars([100.0] * 6)
    ser = S7.series7(b, [np.array([1, 1, 0, 0, 0, 0.0]), np.array([0, 0, 1, 1, 0, 0.0])], np.full(6, 0.5))          # набор A выходит на баре 2, набор B входит на нём же: средняя позиция не меняется
    k = 0.5 * S7.K17
    assert np.allclose(ser["pos"], [0, k / 2, k / 2, k / 2, k / 2, 0])
    assert ser["cost"].sum() == pytest.approx(M.COMM * k) and ser["cost"][2] == 0.0                                  # комиссия: вход 0,5k и выход 0,5k средней позиции; встречные изменения гасятся
    assert ser["entries"].sum() == pytest.approx(k / 2) and ser["entries"][2] == 0.0                                 # вход один — из нуля средней позиции, не по набору


def test_ae_average_position_commission_on_net_change_and_mutations(monkeypatch):
    check_ae_cost()

    def per_set(b, states, wbar):                                                                                    # мутация: комиссия по каждому набору (доля 1/2 каждого), без взаимозачёта
        out = M.bar_series(b, np.mean(states, axis=0) * wbar * S7.K17)
        out["cost"] = sum(M.bar_series(b, np.asarray(s, float) * wbar * S7.K17 / len(states))["cost"] for s in states)
        return out
    monkeypatch.setattr(S7, "series7", per_set)
    assert caught(check_ae_cost)
    monkeypatch.undo()
    monkeypatch.setattr(S7, "series7", lambda b, states, wbar: {**M.bar_series(b, np.mean(states, axis=0) * wbar * S7.K17), "cost": np.zeros(6)})       # мутация: комиссия не считается
    assert caught(check_ae_cost)


def test_ae_selection_before_first_session_not_after_month_data(monkeypatch):
    days = pd.bdate_range("2020-01-06", periods=200)
    f = first_of_period(days, "M", 110)
    nm = first_of_period(days, "M", f + 1)
    mk, _, _ = ad_case(jump_at=nm - 4)                                                                               # SBER обваливается вверх внутри месяца — отбор месяца этого не видит

    def check():
        w = S7.month_weights(mk, (10,), 1)[key_at(days, f, "M")]
        assert w[TK["AFLT"]] == 1.0 and w[TK["SBER"]] == 0.0
    check()

    def last_sessions(cal, per):                                                                                     # мутация: отбор по данным месяца (в последнюю сессию месяца)
        k = SEL4.period_key(cal, per)
        last = np.r_[k[1:] != k[:-1], True]
        return dict(zip(k[last], cal[last]))
    monkeypatch.setattr(SEL4, "first_sessions", last_sessions)
    assert caught(check)


# ───────────── AE, AG: сквозной расчёт на барах ─────────────
def e2e_point(ew, n, ep=((3, 1), (500, 1))):
    """Точка AE / AG на дневных барах: набор 1 (канал 3) входит на подъёме, набор 2 (канал 500 при 300 днях истории) не входит никогда — средняя позиция 0,5."""
    return G7._p7(("S3", "D", *ep[0], "f0"), "x", "", n, fam="AG" if len(ew) > 1 else "AE", ew=ew, ep=ep, pset="Px", dh=True)


def e2e_market():
    n = 420                                                                                                          # к первой сессии месяца f у всех окон (до 252 сессий) есть история
    t = np.arange(n)
    mk, _ = mk3_from({"AFLT": 100 * 1.01 ** t, "ALRS": 100 * 1.004 ** t, "SBER": np.full(n, 100.0)}, [100.0] * n, start="2020-01-06")
    days = pd.bdate_range("2020-01-06", periods=n)
    f = first_of_period(days, "M", 300)
    return mk, f, first_of_period(days, "M", f + 1)


def test_ae_and_ag_positions_known_answer_scale_and_weight_sum():
    mk, f, nm = e2e_market()
    wc, wn = R7.wides7(mk, e2e_point((63,), 1))                                                                      # AE, N = 1: отобрана AFLT; один из двух наборов в позиции → 0,5 × 17
    assert wc.scale == 17.0 and wc.P[f + 1:nm, TK["AFLT"]].tolist() == [0.5 * 17.0] * (nm - f - 1) and not wc.P[f + 1:nm, TK["ALRS"]].any() and not wc.P[f + 1:nm, TK["SBER"]].any()
    assert (np.abs(wc.P).sum(axis=1) / 17).max() <= 0.5 + 1e-12                                                      # сумма |весов| ≤ 1 (здесь 0,5: второй набор в деньгах)
    wc2, _ = R7.wides7(mk, e2e_point((63, 126, 252), 2))                                                             # AG, N = 2: обе бумаги отобраны всеми окнами — вес 1/2 × средняя позиция 0,5 × 17
    assert wc2.scale == 8.5 and wc2.P[f + 1:nm, TK["AFLT"]].tolist() == [0.5 * 0.5 * 17.0] * (nm - f - 1) and wc2.P[f + 1:nm, TK["ALRS"]].tolist() == [0.5 * 0.5 * 17.0] * (nm - f - 1)
    assert wn.scale == 17.0 and wn.P.shape == wc.P.shape


def test_ag_weights_come_from_ad_and_average_positions_from_ae(monkeypatch):
    mk, f, nm = e2e_market()
    pt = e2e_point((10, 40), 1, ep=((3, 1), (3, 1)))                                                                  # одинаковые наборы: средняя позиция = состояние; окна (10, 40): оба выбирают AFLT
    wc, _ = R7.wides7(mk, pt)
    assert wc.P[f + 1:nm, TK["AFLT"]].tolist() == [17.0] * (nm - f - 1)
    monkeypatch.setattr(S7, "ad_weights", lambda masks, n: np.sum([np.asarray(x, float) for x in masks], axis=0) / n)       # мутация: сумма весов 2 — позиция 34 нарушает плечо ≤ 1
    wc, _ = R7.wides7(mk, pt)
    assert not (np.abs(wc.P).sum(axis=1) / 17 <= 1.0 + 1e-12).all()


# ───────────── AF на новой основе ─────────────
def test_af_new_base_equals_circle5_rule_and_delegates():
    af = next(p for p in G7.krug7() if p.fam == "AF" and p.strat == "S3" and p.base.startswith("S3-H1-N100-MN") and p.sel == "W" and p.o("top") == 2)       # основа круга 7: H1 N100 M=N
    pt = replace(af, tf="D", a=3, b=1, sm=3, dh=True, opts=G2.opts(top=1, wts="N"))                                    # малые окна — синтетика
    mk, days, idx, f, g, nm = w_case()
    a, b = R7.wides7(mk, pt)[0], R5.wides5(mk, p5("W"))[0]
    assert np.array_equal(a.P, b.P) and np.array_equal(a.G, b.G) and np.array_equal(a.C, b.C) and a.scale == b.scale == 17.0
    assert float(a.P[g + 1, TK["AFLT"]]) == 17.0 and float(a.P[g + 2, TK["ALRS"]]) == -17.0                             # бычье состояние — длинная по сильнейшей, медвежье — короткая по слабейшей
    ax = R7.wides7(mk, replace(pt, sel="X", shorts=False))[0]
    assert not (ax.P < 0).any() and (ax.P[g + 2:nm, TK["AFLT"]] == 0).all()                                            # X: в медвежьем состоянии — деньги
    old = p5("V", n=1, la=126)
    assert np.array_equal(R7.wides7(mk, old)[0].P, R5.wides5(mk, old)[0].P)                                           # точки кругов 1–6 — без изменений


# ───────────── волатильность портфеля ─────────────
def vol_wide(n=100):
    dates = np.arange(np.datetime64("2016-01-04"), np.datetime64("2016-01-04") + n)
    G = np.zeros((n, M.NT))
    G[:, 0] = np.where(np.arange(n) % 2 == 0, 0.17, -0.17)                                                           # портфель (среднее по 17): ±0,01 в день
    return M.Wide(dates=dates, P=np.zeros((n, M.NT)), G=G, C=np.zeros((n, M.NT)), Ct=np.zeros((n, M.NT)), E=np.zeros((n, M.NT)), M=np.ones((n, M.NT), bool))


def check_vol():
    assert R7.port_vol(vol_wide(100)) == pytest.approx(0.01 * np.sqrt(100 / 99) * np.sqrt(252) * 100, abs=1e-9)
    z = vol_wide(100)
    z.G[:] = 0.0
    assert R7.port_vol(z) == 0.0                                                                                      # нулевой разброс — нулевая волатильность, не NaN


def test_port_vol_known_answer_and_mutant_without_annualisation(monkeypatch):
    check_vol()
    monkeypatch.setattr(R7, "sqrt", lambda x: 1.0)
    assert caught(check_vol)


# ───────────── K_t, реестр ─────────────
def frame7():
    pts = G7.krug7()
    d = pd.DataFrame([{"num": 824 + i, "name": p.name, "strat": p.strat, "fam": p.fam, "base": p.base, "wts": p.wts, "sides": "LS" if p.shorts else "L", "dd_port": -10.0,
                       "lag_sharpe": 0.3 + 0.001 * i, "lag_ret": 0.1, "lag_dd": 0.0, "lag_wr": 0.2, "wr_t": 45.0, "sharpe": 0.8, "sharpe_h1": 0.5, "sharpe_h2": 0.5, "sharpe_next": 0.7}
                      for i, p in enumerate(pts)])
    d["lag_wr_t"] = [W.lag_wr_t(s, 45.0) for s in d["strat"]]
    d["mera"] = d[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1)                                          # мера = наибольшее из четырёх отставаний
    d["mera_t"] = d[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1)
    by = d.set_index("name")
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        d[col] = [float(np.mean([r[key]] + [by.loc[x, key] for x in G7.neighbours_names(r["name"])])) for _, r in d.iterrows()]
    d["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d.itertuples()]
    return d, pd.DataFrame({"name": [f"o{i}" for i in range(823)], "mera": 0.0, "mera_t": 0.0})


def test_k_t_known_and_mutant_takes_neighbours_of_another_family(monkeypatch):
    nm = "S3-H1-N50-MN-L-f0+ew63_126top3wNu"
    nbs = G7.neighbours_names(nm)

    def check():
        names = [p.name for p in G7.krug7()]
        mera = {n: 9.0 for n in names}
        mera[nm] = 0.1
        mera.update(zip(nbs, (0.2, 0.3)))
        df7 = pd.DataFrame({"name": names, "mera": [mera[n] for n in names], "mera_t": [mera[n] for n in names], "sharpe": 1.0, "sharpe_h1": 1.0, "sharpe_h2": 1.0, "sharpe_next": 1.0})
        r = R7.add_k7(df7, pd.DataFrame({"name": ["o"], "mera": 0.0, "mera_t": 0.0})).set_index("name").loc[nm]
        assert abs(r["K_t"] - 0.2) < 1e-12 and abs(r["K"] - 0.2) < 1e-12 and r["admitted"]                               # (0,1 + 0,2 + 0,3) / 3: точка и два соседа по N
    check()
    other = G7.neighbours_names("S4-H1-ensP6-L-f0+lm63top3wNu")
    monkeypatch.setattr(G7, "neighbours_names", lambda n: other)
    assert caught(check)


def test_check_reestr7_accepts_consistent_and_catches_wrong_k_order_and_admission():
    d, prev = frame7()
    assert C7.check_reestr7(prev, d) == []
    assert any("K_t" in x for x in C7.check_reestr7(prev, d.assign(K_t=d["K_t"] + 0.01)))
    assert any("K не" in x for x in C7.check_reestr7(prev, d.assign(K=d["K"] + 0.01)))
    assert any("имена" in x for x in C7.check_reestr7(prev, d.iloc[::-1]))
    assert any("допуск" in x for x in C7.check_reestr7(prev, d.assign(admitted=~d["admitted"])))
    assert any("стороны" in x for x in C7.check_reestr7(prev, d.assign(sides="L")))                                   # AF-W — длинные и короткие


def test_append_reestr7_only_appends_and_refuses_repeat_or_gap(tmp_path):
    cols = R7.COLS7
    p = tmp_path / "r.csv"
    p.write_text(",".join(cols) + "\n" + ",".join(["1", "old"] + ["0"] * (len(cols) - 2)) + "\n", encoding="utf-8")
    before = p.read_bytes()
    d7 = pd.DataFrame({c: [0.0] for c in cols}).assign(num=[2], name=["new"])
    with pytest.raises(SystemExit):                                                                                   # реестру нужны dd_port и wr_t (он собран из прежних кругов)
        R7.append_reestr7(d7.assign(num=[5]), p)
    q = pd.read_csv(p)
    assert before == p.read_bytes() and len(q) == 1


def test_real_registry_circle7_consistent_and_af_duplicates_reproduce_circle5():
    df = R.read_reestr()
    d16, d7 = R7.split7(df)
    assert len(d16) == 823 and list(d16["num"]) == list(range(1, 824))
    if not len(d7):
        pytest.skip("круг 7 ещё не посчитан")
    assert len(d7) == 70 and list(d7["num"]) == list(range(824, 894)) and C7.check_reestr7(d16, d7) == []
    assert max(abs(df["K_t"] - df["name"].map(W.k_t_all(df)))) < 1e-9                                                  # K_t всех строк по соседям своего круга (включая решётку круга 7)
    by = df.set_index("name")
    for n in [p.name for p in G7.krug7() if p.name.endswith("+r7")]:
        for k in ("sharpe", "ret", "expo", "dd", "wr_t", "sharpe_next", "sharpe_h1", "sharpe_h2", "dd_port"):
            assert abs(by.loc[n, k] - by.loc[n[:-3], k]) < 1e-6, (n, k)                                                # дубль круга 5 даёт те же числа


# ───────────── названные варианты ─────────────
def rowd(name, strat, krug, fam, k, num, adm=True):
    return {"name": name, "strat": strat, "krug": krug, "fam": fam, "K_t": k, "num": num, "admitted": adm, "mera_t": k, "K": k, "mera": k}


S3AD, S4AD = "S3-H1-N50-MN-L-f0+ew63_126top3wNu", "S4-H1-p200-m4-L-f0+ew63_126top3wNu"
S3AE, S4AE = "S3-H1-ensP4-L-f0+lm63top3wNu", "S4-H1-ensP6-L-f0+lm63top3wNu"
S3AF, S4AF = "S3-H1-N100-MN-L-f0+cs200top2wNu", "S4-H1-p100-m6-L-f0+sw200top2wNu"
S3M, S4M = "S3-H1-N50-MN-L-f0+lm63top3wNu", "S4-H4-p40-m3-L-f0+lm63top3wNu"                                          # узлы круга 4


def named_df(adm_s4ae=True):
    return pd.DataFrame([rowd(S3M, "S3", 4, "M", 0.020, 1), rowd(S4M, "S4", 4, "M", 0.020, 2), rowd(S3AD, "S3", 7, "AD", 0.030, 3), rowd(S4AD, "S4", 7, "AD", 0.050, 4),
                         rowd(S3AE, "S3", 7, "AE", 0.040, 5), rowd(S4AE, "S4", 7, "AE", 0.035, 6, adm_s4ae), rowd(S3AF, "S3", 7, "AF", 0.060, 7), rowd(S4AF, "S4", 7, "AF", 0.070, 8)])


def check_named():
    nm = DOC7.named7(named_df())
    assert nm.get(DOC7.ROLE_MAIN) == (S3M, S4M)                                                                       # главный — лучшие по K_t среди кругов 1–7
    assert nm.get(DOC7.ROLE_A) == (S3AD, S4AE)                                                                        # (а) — лучшая по сумме K_t пара среди ансамблей (0,030 + 0,035)
    assert nm.get(DOC7.ROLE_B) == (S3AF, S4AF)                                                                        # (б) — пара семейства AF


def test_named7_main_and_contrasts_known_skip_opened_and_absent_reason(monkeypatch):
    check_named()
    nm = DOC7.named7(named_df(), [(S3M, S4M)])
    assert nm[DOC7.ROLE_MAIN] == (S3AD, S4M)                                                                          # открывавшаяся пара пропущена — следующая
    assert DOC7.named7(named_df(adm_s4ae=False))[DOC7.ROLE_A] == (S3AD, S4AD)                                          # недопущенная точка не берётся
    d = named_df()
    assert DOC7.ROLE_B not in DOC7.named7(d[~d["name"].isin([S4AF])]) and DOC7.absent7(d[~d["name"].isin([S4AF])], ("AF",)) == "допущенных точек семейства: S3 1, S4 0"
    only = d[d["name"].isin([S3AF, S4AF])]
    assert DOC7.named7(only) == {DOC7.ROLE_MAIN: (S3AF, S4AF)}                                                         # контраст (б) совпал с главным — дважды не называется
    monkeypatch.setattr(DOC7, "fam_pair", lambda df, opened, fams: (S3M, S4M))                                         # мутация: контрасты берутся среди всех кругов
    assert caught(check_named)


def test_opened_list_is_frozen_in_code_and_later_openings_do_not_change_it(tmp_path):
    assert len(DOC7.OPEN6) == 2 and V.OPENED_BEFORE[7] == 13 and len(DOC7.opened7()) == 15
    assert {x for pair in DOC7.OPEN6 for x in pair} <= set(G7.all_by_name7()) and DOC7.opened7()[-2:] == list(DOC7.OPEN6)
    assert len(V.opened_pairs(7)) == 13
    rows = "num,time,s3,s4\n" + "".join(f"{i},t,S3-{i},S4-{i}\n" for i in range(1, 18))                              # 17 открытий: после 13-го документ круга 7 не меняется
    (tmp_path / "vorota.csv").write_text(rows, encoding="utf-8")
    assert DOC7.opened7(tmp_path / "vorota.csv") == [(f"S3-{i}", f"S4-{i}") for i in range(1, 14)] + list(DOC7.OPEN6)


# ───────────── ворота: точки круга 7 ─────────────
def test_gate_opens_circle7_pair_writes_dd_port_and_keeps_vorota_format(tmp_path):
    p3_, p4_ = "S3-H1-N50-MN-L-f0+ew63_126top2wNu", "S4-H1-ensP2-L-f0+lm63top2wNu"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    assert list(V.read_rows(tmp_path / "vorota.csv")[0]) == V.VCOLS and row["num"] == 1 and "S3_dd_port" in row and "S4_dd_port" in row              # формат vorota.csv не менялся
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p3_}.parquet")
    assert q["date"].min() >= pd.Timestamp("2022-01-03") and q["scale"].iloc[0] == 8.5 and q["pos"].abs().max() <= 17.0 / 2 + 1e-9
    assert float(row["mera_pair"]) == max(float(row["S3_mera"]), float(row["S4_mera"]))
    dop = V.read_rows(tmp_path / V.DOP_NAME)                                                                          # vorota_dop.csv: dd_port и исправленные числа рядом
    assert len(dop) == 1 and dop[0]["s3"] == p3_ and dop[0]["S3_dd_port"] != "" and dop[0]["S4_dd_port"] != "" and float(dop[0]["S3_wr_t"]) >= float(row["S3_wr"]) - 1e-9
    assert float(dop[0]["mera_pair_t"]) == max(float(dop[0]["S3_mera_t"]), float(dop[0]["S4_mera_t"])) and dop[0]["planka_t"] != ""
    with pytest.raises(SystemExit):
        V.open_pair(p3_, p4_, **gate_kw(tmp_path))                                                                    # повторное открытие — отказ
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+ew63_126top9wNu", p4_, **gate_kw(tmp_path))                                    # нет такой точки


def test_gate_still_opens_old_circle_point_next_to_circle7_point(tmp_path):
    p3_, p4_ = "S3-H1-N50-MN-L-f0+lm63top2wNu", "S4-H1-ensP6-L-f0+ew63_126_252top2wNu"                                 # S3 — круг 4, S4 — AG
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    assert row["num"] == 1 and (tmp_path / "vorota" / "1" / f"{p4_}.parquet").exists() and float(V.read_rows(tmp_path / "vorota.csv")[0]["S4_sharpe"]) == pytest.approx(float(row["S4_sharpe"]))


def test_development_window_ends_2021_and_no_circle7_row_reads_later_bars():
    assert D.last_day("razrabotka") == pd.Timestamp("2021-12-30") and len(D.TICKERS) == M.NT == 17 and R.WIN["full"][1] == pd.Timestamp("2021-12-30")
    df = R.read_reestr()
    d7 = df[df["krug"] == 7]
    if len(d7):                                                                                                       # ряды названных точек круга 7 кончаются 30.12.2021
        for n in {n for pair in DOC7.named7(df, DOC7.opened7()).values() for n in pair if n in set(d7["name"])}:
            assert pd.read_parquet(R.CEL / n / "daily.parquet")["date"].max() <= pd.Timestamp("2021-12-30")
