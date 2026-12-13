"""Т-007, Л34: круг 11 (S4, правило `dv`; семейства EA–EE) — известный ответ на синтетике для каждого правила (фильтр рынка `mfL` в режимах h и e, веса wiv, две полосы st2, выход по времени ntT_g), сетка,
реестр (прежние 1281 строка равны коммиту 83079380a), кандидаты, `--check`, `--vorota` для точки круга 11 и двойника `exd` (на синтетике, ворот не открываем).
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): фильтр рынка смотрит индекс текущей сессии; режим e закрывает открытую позицию при индексе ниже средней; σ весов включает
текущий день; сумма весов больше 1; вес ∝ σ, а не 1/σ; старшая полоса — по незакрытому бару; выход b срабатывает от старшей полосы; ntT_g считает T барами / выходит при закрытии выше порога / входит вновь без нового
переворота. Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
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
import cel_cmd11 as C11  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_doc11 as DOC11  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run11 as R11  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel3 import mk3_from  # noqa: E402
from test_trend_cel9 import synth_gate_market  # noqa: E402

TK = D.TICKERS[:6]


def synth_market(n=320, seed=11, vols=(0.005, 0.01, 0.02, 0.04, 0.008, 0.016), idx=None):
    r = np.random.default_rng(seed)
    closes = {t: 100 * np.exp(np.cumsum(0.0015 + v * r.normal(size=n))) for t, v in zip(TK, vols)}
    idx = np.mean([c / c[0] for c in closes.values()], axis=0) if idx is None else idx
    return mk3_from(closes, idx)[0], closes


# ───────────── фильтр рынка ─────────────
S_E = np.array([0, 1, 1, 1, 1, 0, 1, 1.0])
F_E = np.array([1, 1, 1, -1, -1, -1, -1, 1])


def check_mf_modes():
    assert list(S11.mf_apply(S_E, F_E, "h")) == [0, 1, 1, 0, 0, 0, 0, 1]      # h: позиция только пока индекс выше средней, возврат — когда выше снова и состояние длинное
    assert list(S11.mf_apply(S_E, F_E, "e")) == [0, 1, 1, 1, 1, 0, 0, 0]      # e: открытая позиция держится до выхода стратегии; вход при индексе ниже средней отброшен до следующего входа


def test_mf_modes_known_answer_and_mutant_e_closes_on_index_below_is_caught(monkeypatch):
    check_mf_modes()
    real = S11.mf_apply
    monkeypatch.setattr(S11, "mf_apply", lambda s, f, mode: real(s, f, "h"))        # мутация: режим e закрывает открытую позицию при индексе ниже средней
    assert caught(check_mf_modes)


def idx_drop(n=150, x=100):
    idx = 100 + 0.5 * np.arange(n, dtype=float)
    idx[x:] = 50.0
    return idx


def check_mf_market_flag():
    """Индекс падает ниже SMA 20 в день X: на барах дня X ещё действует флаг дня X−1 (выше), со следующего дня — ниже."""
    mk, _ = synth_market(150, idx=idx_drop())
    p = G11.make(("S4", "H1", 20, 2, "f0"), "EA", "+mf20h", 0, mf=(20, "h"))
    b = mk.bars["H1"][TK[0]]
    s = S11.state11(mk, p, {})[TK[0]]
    d0 = int(np.flatnonzero(b.day == mk.cal["D"][100])[0])                          # первый бар дня X
    assert s[d0] > 0 and (s[d0 + 9:d0 + 9 * 6] == 0).all()


def test_mf_uses_index_of_last_completed_session_and_mutant_with_current_session_is_caught(monkeypatch):
    check_mf_market_flag()
    real = D.asof_flag
    monkeypatch.setattr(D, "asof_flag", lambda rd, rf, bd, strict: real(rd, rf, bd, False))    # мутация: флаг индекса — текущей сессии
    assert caught(check_mf_market_flag)


def test_mf_h_equals_the_old_mkt_filter_of_circle_1():
    mk, _ = synth_market(150, idx=idx_drop())
    p = G11.make(("S4", "H1", 20, 2, "f0"), "EA", "+mf20h", 0, mf=(20, "h"))
    old = G2.P2(name="x", strat="S4", fam="", base="", tf="H1", a=20, b=2, filt="mkt", sma=20)
    for t in TK:
        assert np.array_equal(S11.state11(mk, p, {})[t], R2.state_ticker(mk, old, t))


# ───────────── веса, обратные волатильности ─────────────
def first_f(mk, k=-1):
    return list(SEL4.first_sessions(mk.cal["D"], "M").values())[k]


def check_sigma(mk, closes):
    f = first_f(mk)
    sig = S11.sigma_scores(mk, f, 63)
    for j, t in enumerate(TK):
        b = mk.bars["D"][t]
        i = int(np.searchsorted(b.days, f, side="left")) - 1
        assert sig[j] == pytest.approx(np.std(np.diff(np.log(b.c[i - 63:i + 1])), ddof=1), rel=1e-12)


def test_sigma_uses_closes_before_the_revision_day_and_mutant_with_current_day_is_caught(monkeypatch):
    mk, closes = synth_market()
    check_sigma(mk, closes)
    monkeypatch.setattr(S11, "_last_done", lambda days, f: SEL4.before(days, f) + 1)           # мутация: σ включает текущий день
    assert caught(check_sigma, mk, closes)


def check_weights():
    sig = np.array([0.01, 0.02, 0.04] + [np.nan] * 14)
    w = S11.iv_vector(sig, np.ones(17, bool))
    assert w.sum() == pytest.approx(1.0) and w[3:].sum() == 0                                  # сумма весов 1 (плеча нет); бумага без σ не участвует
    assert w[0] / w[1] == pytest.approx(2.0) and w[1] / w[2] == pytest.approx(2.0)             # вес ∝ 1/σ
    assert S11.iv_vector(sig, np.zeros(17, bool)).sum() == 0


def test_weights_are_inverse_to_sigma_sum_to_one_and_mutants_are_caught(monkeypatch):
    check_weights()
    monkeypatch.setattr(S11, "normalise", lambda x: 1.5 * x / x.sum())                         # мутация: сумма весов больше 1
    assert caught(check_weights)
    monkeypatch.undo()
    monkeypatch.setattr(S11, "inv_sigma", lambda s: s)                                         # мутация: вес пропорционален σ
    assert caught(check_weights)


def test_wiv_positions_no_leverage_and_monthly_weights_follow_the_vectors():
    mk, _ = synth_market()
    p = G11.make(("S4", "H4", 40, 3, "f0"), "EB", "", 3, iv=63)
    pos = S11.positions11(mk, p, {})
    tot = sum(np.abs(s) for s in pos.values() if len(s) == len(pos[TK[0]]))
    assert tot.max() <= M_NT + 1e-9 and S11.scale_of(p) == M_NT / 3
    w = S11.iv_weights(mk, p)
    k, f = list(SEL4.first_sessions(mk.cal["D"], "M").items())[-1]
    sel = SEL4.top_mask(SEL4.mom_scores(mk, f, 63), 3)
    assert np.allclose(w[k], S11.iv_vector(S11.sigma_scores(mk, f, 63), sel)) and (w[k] > 0).sum() <= 3
    q = G11.make(("S4", "H4", 40, 3, "f0"), "EB", "", 0, iv=126)
    assert S11.scale_of(q) == 1.0 and all(v.sum() <= 1 + 1e-12 for v in S11.iv_weights(mk, q).values())


M_NT = 17


# ───────────── две полосы ─────────────
def st2_case(mode):
    n = 12
    lo = mkbars(np.full(n, 100.0), day=np.repeat(np.datetime64("2020-01-01") + np.arange(4), 3))
    hi = mkbars(np.full(4, 100.0))
    up_lo, up_hi = np.ones(n, bool), np.array([1, 1, 0, 0], bool)
    return S11, lo, hi, up_lo, up_hi, mode


def run_st2(mode, monkeypatch=None):
    _, lo, hi, up_lo, up_hi, _ = st2_case(mode)
    orig = S11.band_up
    S11.band_up = lambda b, p, m: up_lo if b is lo else up_hi
    try:
        return S11.st2_state(lo, hi, "D", (1, 1), (1, 1), mode)
    finally:
        S11.band_up = orig


def check_st2():
    a, b = run_st2("a"), run_st2("b")
    assert list(a[:3]) == [0, 0, 1] and a[6] == 1 and a[7] == 1 and a[8] == 0 and (a[8:] == 0).all()    # вход на закрытии первого дня; старшая полоса третьего дня «закрыта» только на последнем баре дня
    assert (b[2:] == 1).all()                                                                          # выход b: старшая нужна лишь для входа


def test_st2_uses_last_closed_higher_bar_and_exit_b_ignores_higher_band_and_mutants_are_caught(monkeypatch):
    check_st2()
    monkeypatch.setattr(S11, "closed_index", lambda last_lo, n: np.repeat(np.arange(4), 3))     # мутация: старшая полоса — по незакрытому бару (день бара)
    assert caught(check_st2)
    monkeypatch.undo()
    real = S11.st2_arrays
    monkeypatch.setattr(S11, "st2_arrays", lambda ul, uh, ex: real(ul, uh, "a"))                # мутация: выход b срабатывает от старшей полосы
    assert caught(check_st2)


def test_h4_blocks_over_h1_close_at_block_end_and_cut_of_day():
    lo = mkbars(np.arange(1, 19, dtype=float), day=np.repeat(np.datetime64("2020-01-01") + np.arange(2), 9))
    hi = mkbars(np.arange(6, dtype=float))                                                        # три блока в день: 4, 4, 1 бар
    assert list(S11.last_lo_of_hi(lo, hi, "H4")) == [3, 7, 8, 12, 16, 17]
    assert list(S11.closed_index(np.array([3, 7, 8, 12, 16, 17]), 18)[[0, 2, 3, 4, 8, 9]]) == [-1, -1, 0, 0, 2, 2]


# ───────────── выход по времени ─────────────
def nt_ref(up, c, clock, last, tmax, g, above=False, rearm=False):
    s, armed, ec, ecl, out = 0.0, True, 0.0, 0.0, []
    for t in range(len(c)):
        if s > 0:
            if not up[t]:
                s = 0.0
            elif last[t] and clock[t] - ecl == tmax and ((c[t] > ec * (1 + g)) if above else (c[t] <= ec * (1 + g))):
                s, armed = 0.0, rearm
        elif up[t] and armed:
            s, ec, ecl = 1.0, c[t], clock[t]
        if s == 0.0 and not up[t]:
            armed = True
        out.append(s)
    return np.array(out)


def nt_bars(c3):
    c = np.repeat(np.asarray(c3, float), 3)
    return mkbars(c, day=np.repeat(np.datetime64("2020-01-01") + np.arange(len(c3)), 3))


def check_nt():
    flat, rise = nt_bars([100, 100, 100, 99, 100, 100]), nt_bars([100, 101, 102, 103, 104, 105])
    up = np.ones(18, bool)
    a = S11.nt_state(flat, up, 2, 0.0)
    assert (a[:8] == 1).all() and (a[8:] == 0).all()               # T = 2 сессии от сессии входа (бар 8 — последний бар третьей сессии), закрытие не выше входа → выход; вход заново — только по новому перевороту
    assert (S11.nt_state(rise, up, 2, 0.0) == 1).all()             # закрытие выше порога — позиция держится
    assert (S11.nt_state(rise, up, 2, 0.5)[8:] == 0).all()         # порог 50 % не достигнут — выход
    up2 = up.copy()
    up2[12] = False
    b = S11.nt_state(flat, up2, 2, 0.0)
    assert b[8] == 0 and b[12] == 0 and b[13] == 1                 # после падения направления и нового переворота вход вновь возможен


def test_nt_known_answer_matches_reference_and_mutants_are_caught(monkeypatch):
    check_nt()
    b = nt_bars([100, 101, 99, 100, 98, 102, 97, 103])
    r = np.random.default_rng(1).random(24) > 0.3
    last = np.r_[b.day[1:] != b.day[:-1], True]
    assert np.array_equal(S11.nt_state(b, r, 2, 0.01), nt_ref(r, b.c, b.didx.astype(float), last, 2, 0.01))
    monkeypatch.setattr(S11, "session_clock", lambda b: np.arange(len(b.c), dtype=float))      # мутация: T считается барами, а не сессиями
    assert caught(check_nt)
    monkeypatch.undo()
    ref = lambda above, rearm: (lambda up, c, clock, last, tmax, g: nt_ref(up, c, clock, last, tmax, g, above, rearm))  # noqa: E731
    monkeypatch.setattr(S11, "_nt_loop", ref(True, False))                                      # мутация: выход при закрытии выше порога
    assert caught(check_nt)
    monkeypatch.setattr(S11, "_nt_loop", ref(False, True))                                      # мутация: вход вновь без нового переворота
    assert caught(check_nt)


# ───────────── сетка ─────────────
def test_grid11_counts_names_neighbours_and_rules():
    pts, allp = G11.krug11(), G11.all_by_name11()
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) and not set(names) & set(G10.all_by_name10())
    assert {f: len(G11.family_nodes(f)) for f in G11.FAMILY_RU11} == {"EA": 24, "EB": 28, "EC": 18, "ED": 24, "EE": 14} and sum(len(G11.family_nodes(f)) for f in G11.FAMILY_RU11) == 108
    dv = G11.dv_points()
    assert len(dv) == 106 and len(pts) == 206 and all(p.strat == "S4" and p.dv == "dv" and p.name.endswith("+dv") for p in dv)
    assert all(p.base in allp and p.base == p.name[:-3] for p in dv if isinstance(p, G11.P11)) and G11.S3_FIXED in allp
    for p in pts[len(dv):]:
        assert p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in allp
    t = G11.twin_name("S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu+dv")
    assert t.endswith("+mf100e+lm63top3wNu+exd") and allp[t].r9 == "exd" and t not in names
    nb, h4 = G11.neighbours_names, "S4-H4-p40-m3-L-f0"
    assert nb(f"{h4}+mf100h+dv") == [f"{h4}+mf200h+dv"] and nb(f"{h4}+nt20g3+lm63top3wNu+dv") == [f"{h4}+nt10g3+lm63top3wNu+dv", f"{h4}+nt40g3+lm63top3wNu+dv"]
    assert nb(f"{h4}+lm63top7wiv63+dv") == [f"{h4}+lm63top6wiv63+dv", f"{h4}+lm63top8wiv63+dv"] and nb(f"{h4}+wiv63+dv") == []
    assert nb(f"{h4}+st2D10x4a+dv") == [f"{h4}+st2D10x4b+dv"] and nb(f"{h4}+st2D10x4a+lm63top5wiv63+dv") == [f"{h4}+st2D10x4a+lm63top8wiv63+dv"]
    assert nb(f"{h4}+mf100h+lm63top6wiv63+dv") == [f"{h4}+mf100h+lm63top5wiv63+dv", f"{h4}+mf100h+lm63top8wiv63+dv"]
    p = allp[f"{h4}+mf100e+lm63top5wiv63+dv"] if f"{h4}+mf100e+lm63top5wiv63+dv" in allp else None
    assert p is None                                                                              # e × wiv в сетке нет (EE — только режим h)
    assert allp[f"{h4}+lm63top5wiv63+dv"].wts == "1/σ63" and allp[f"{h4}+lm63top5wNu+dv"].wts == "1/N" and R11.ref_name(allp[f"{h4}+nt20g3+lm63top3wNu+dv"]) == f"{h4}+lm63top3wNu+dv"


# ───────────── реестр ─────────────
SHA_FIRST_1282_LINES = "c57864e4f146ef11c7085bac3927672b10022db74c1a14d0ee2459f36ddeaafc"      # sha256 заголовка и строк 1–1281 реестра в коммите 83079380a


def test_reestr_first_1281_rows_are_those_of_commit_83079380a_and_circle11_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    assert hashlib.sha256(b"\n".join(raw[:1282]) + b"\n").hexdigest() == SHA_FIRST_1282_LINES
    git = subprocess.run(["git", "show", "83079380a:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:1282] == raw[:1282]
    df = R.read_reestr(last_krug=11)
    df10, d11 = R11.split11(df)
    if not len(d11):
        pytest.skip("круг 11 не посчитан")
    assert len(df10) == 1281 and list(d11["name"]) == [p.name for p in G11.krug11()] and list(d11["num"]) == list(range(1282, 1282 + len(d11)))
    assert d11[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and set(d11["fam"]) >= set(G11.FAMILY_RU11) and (d11["krug"] == 11).all()


def test_check11_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr(last_krug=11)
    df10, d11 = R11.split11(df)
    if not len(d11):
        pytest.skip("круг 11 не посчитан")
    assert C11.check11(df) == [] and C11.check_reestr11(df10, d11) == []
    k = d11.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C11.check_reestr11(df10, k)                                                              # мутант: K не по соседям
    assert C11.check_reestr11(df10, d11.iloc[::-1])                                                 # мутант: порядок строк не равен сетке
    a = d11.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C11.check_reestr11(df10, a)                                                              # мутант: допуск не по правилу
    w = d11.copy()
    w.loc[w["name"].str.contains("wiv63"), "wts"] = "1/N"
    assert C11.check_reestr11(df10, w)                                                              # мутант: у точки с весами wiv стоят равные веса


def test_select11_skips_opened_pairs_ranks_by_kk_and_doc_tables_are_narrow():
    df = R.read_reestr(last_krug=11)
    if not (df["krug"] == 11).any():
        pytest.skip("круг 11 не посчитан")
    assert V.OPENED_BEFORE[11] == 47 == len(V.opened_pairs(11))
    nm, _ = DOC11.select11(df, ())
    assert nm[DOC11.MAIN] == DOC11.ranked(df).iloc[0]["name"] and DOC11.ranked(df)["admitted"].all()
    nm2, _ = DOC11.select11(df, [(G11.S3_FIXED, nm[DOC11.MAIN])])
    assert nm2[DOC11.MAIN] != nm[DOC11.MAIN]                                                        # открытая пара не называется
    fams = [v for k, v in nm.items() if k != DOC11.MAIN]
    assert len(set(nm.values())) == len(nm) and all(df.set_index("name").loc[v, "fam"] in G11.FAMILY_RU11 for v in fams)
    text = DOC11.DOC11.read_text(encoding="utf-8")
    inside = False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков
    assert text == DOC11.build(df)


# ───────────── счёт на синтетике и `--vorota` ─────────────
def test_wides11_runs_every_rule_on_synthetic_market_with_dividend_and_base_has_same_positions():
    mk, closes = synth_market()
    cal = mk.cal["D"]
    svod = pd.DataFrame([(TK[0], pd.Timestamp(cal[250]), 1.0, pd.Timestamp(cal[200]), 1, 1)], columns=DIV.COLS)
    b = R9.Bundle(mk, "razrabotka", svod)
    allp = G11.all_by_name11()
    for n in (f"S4-H4-p40-m3-L-f0+{x}+dv" for x in ("mf100e+lm63top3wNu", "nt20g3+lm63top3wNu", "st2D10x4a+lm63top3wNu", "lm63top5wiv63", "wiv126")):
        dv, base = R11.wides11(b, allp[n])[0], R11.wides11(b, allp[n[:-3]])[0]
        assert np.array_equal(dv.P, base.P) and np.abs(dv.G - base.G).sum() >= 0 and dv.scale == base.scale
    assert np.abs(R11.wides11(b, allp[f"S4-H4-p40-m3-L-f0+mf100h+dv"])[0].G - R11.wides11(b, allp["S4-H4-p40-m3-L-f0+mf100h"])[0].G).sum() > 0   # зачисление дивиденда есть


def open_kw(tmp_path, monkeypatch, s3, s4):
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n06.12.2026,{s3},{s4},P-1\n", encoding="utf-8")
    svod = tmp_path / "svod.csv"
    svod.write_text("ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\nAFLT,2023-05-10,8.0,2023-04-01,1,,1\nAFLT,2026-03-02,7.0,2026-01-01,1,,1\n", encoding="utf-8")
    monkeypatch.setattr(DIV, "SVOD", svod)
    seen = []
    real = DIV.read_svod
    monkeypatch.setattr(DIV, "read_svod", lambda mode, path=None: (seen.append((mode, D._GATE["open"])), real(mode, path))[1])
    return seen, {"propusk": tmp_path / "propuska.csv", "vorota": tmp_path / "vorota.csv", "outroot": tmp_path / "vorota", "loader": None, "loader3": synth_gate_market,
                  "kr": pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))}


@pytest.mark.parametrize("rule", ["dv", "exd"])
def test_gate_opens_circle11_pair_and_exd_twin_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, rule):
    s3, s4 = f"S3-H1-N50-MN-L-f0+lm63top2wNu+{rule}", f"S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu+{rule}"
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out, base = tmp_path / "vorota" / "1", "S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu"
    for n in (s3, s4, f"{s4}.zach", base):
        assert (out / f"{n}.parquet").exists(), n
    bd = pd.read_csv(tmp_path / "vorota_bd.csv")
    assert set(bd["S4_base"]) == {base} and len(bd) == 3
    if rule == "dv":
        dv, b0 = R.load_series(out / f"{s4}.parquet")[0], R.load_series(out / f"{base}.parquet")[0]
        assert np.array_equal(dv.P, b0.P) and abs(dv.G - b0.G).sum() > 0                          # `dv`: позиции основы, доходность — с зачислением


def test_open_pair_refuses_unknown_circle11_name(tmp_path):
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+lm63top2wNu+exd", "S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu+dv+x", propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
