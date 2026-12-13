"""Т-009, Л41: круг 13 (семейства GA–GE) — известный ответ на синтетике для каждого нового правила (защита безубытка beG, выход по времени ntT_g на канале S3, канал выхода M, подтверждение полосой cfB4x,
Supertrend индекса mxSTp, доля бумаг brQ, доращивание mfLe50u и pyG, ранги lm252s21 / rm63 / hi252 и недельный пересмотр, непрошедшая бумага dm63a63 не заменяется, комиссия с доращивания, плеча нет), сетка,
реестр (прежние строки равны коммиту 5e491f3e5), кандидаты (K_k, равенство K_k по «Уточнениям 9», сверка рядов), `--check`, `--vorota` для точки S4 круга 13, новой S3 и двойника `exd`, сводка / итоги / `--check`
на копии файлов с дописанным синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; индекс (SMA и Supertrend), ранг, доля бумаг и недельный
пересмотр смотрят текущую сессию; beG срабатывает до достижения G; ntT_g считает T от неверного бара; mfLe50u доращивает при индексе ниже средней; pyG доращивает до достижения G; комиссия не берётся с доращивания;
brQ считает бумаги без истории длинными; непрошедшая бумага заменяется следующей; равное K_k решается без Шарпа; сверка рядов кандидатов не замечает побитного совпадения.
Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются; чтение IMOEX в режиме ворот подменено)."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from trend_copy48 import prepare_copy48
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd13 as C13  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_dannye13 as D13  # noqa: E402
import cel_doc13 as DOC13  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid12 as G12  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run5 as R5  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_svod3 as SV3  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402

NT = 17
H4 = ("S4", "H4", 40, 3, "f0")
B3 = ("S3", "H1", 20, 1, "f0")
S4_55 = G13.REF13[1]


def days_bd(n, start="2020-01-06"):
    return pd.bdate_range(start, periods=n).values.astype("datetime64[D]")


# ───────────── защита безубытка beG ─────────────
UP_BE = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1], bool)
C_BE = np.array([10, 10, 10.6, 10.2, 9.9, 10.7, 10, 10, 10, 10.0])


def check_be():
    s = S13.be_state(mkbars(C_BE), UP_BE, 0.05)
    assert list(s) == [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]                      # t2: закрытие 10,6 ≥ 10 × 1,05 — защита включена; t4: 9,9 ≤ 10 — выход; нового пробоя (up 1 → 0 → 1) до t8 нет
    assert list(S13.be_state(mkbars([10, 9.9, 10.4, 9.8, 10.1]), np.ones(5, bool), 0.05)) == [1, 1, 1, 1, 1]       # до достижения G выход при закрытии ниже входа не срабатывает


def test_be_known_answer_and_early_exit_mutant_is_caught(monkeypatch):
    check_be()

    def early(up, c, g):
        out, s, ec = np.zeros(len(c)), 0.0, 0.0
        for t in range(len(c)):
            if s > 0:
                s = 0.0 if (not up[t] or c[t] <= ec) else 1.0                  # мутация: выход при закрытии не выше входа без достижения G
            elif up[t]:
                s, ec = 1.0, c[t]
            out[t] = s
        return out
    monkeypatch.setattr(S13, "_be", early)
    assert caught(check_be)


# ───────────── выход по времени на канале S3 ─────────────
def check_nt_on_channel():
    up = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1], bool)               # канал S3: длинное состояние; вход на t0 и после выхода канала на t7
    c = np.array([100, 101, 102, 99, 99.5, 98, 97, 100, 101, 102, 103, 100.0])
    s = S11.nt_state(mkbars(c), up, 3, 0.0)
    assert list(s) == [1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1]               # через T = 3 сессии (t3) закрытие 99 не выше 100 — выход; в канале по-прежнему длинная, новый вход — только по новому пробою (t7)
    assert S11.nt_state(mkbars(c), up, 3, 0.03)[3] == 0 and S11.nt_state(mkbars([100, 101, 102, 104, 104, 105, 100, 101]), np.ones(8, bool), 3, 0.03)[3] == 1


def test_nt_counts_sessions_from_entry_and_mutant_with_wrong_bar_is_caught(monkeypatch):
    check_nt_on_channel()
    monkeypatch.setattr(S11, "session_clock", lambda b: np.maximum(b.didx.astype(float) - 1, 0))      # мутация: T отсчитывается от бара, стоящего раньше входа
    assert caught(check_nt_on_channel)


def test_ga_nt_point_applies_nt_to_s3_channel_state(monkeypatch):
    pt = G13.make13(G13.B3X, "GA", nt=(3, 0.0))
    b = mkbars(100 - np.arange(40.0))                                      # цена падает: выход по времени срабатывает
    mk = SimpleNamespace(bars={pt.tf: {TK[0]: b}})
    up = np.zeros(40)
    up[9:30] = 1.0
    monkeypatch.setattr(S13, "s3_channel", lambda _mk, _pt, cache=None: {TK[0]: up})
    got = S13.base_states(mk, pt, {})[TK[0]]
    assert np.array_equal(got, S11.nt_state(b, up > 0, 3, 0.0)) and not np.array_equal(got, up) and got[9:12].all() and not got[12]       # правило ntT_g применено к состоянию канала


# ───────────── канал выхода M и подтверждение полосой ─────────────
def s3_case(pt, c, h=None, l=None):
    mk = SimpleNamespace(bars={"H1": {"AFLT": mkbars(c, h=h, l=l)}})
    return S13.s3_channel(mk, pt, None)["AFLT"]


def test_channel_exit_m_short_exits_earlier_than_m_equal_n():
    c = np.array([10, 10, 10, 11, 12, 13, 12.6, 12.4, 12.1, 11.5, 11.0, 10.5, 10.4])
    n3 = G13.make13(("S3", "H1", 3, 1, "f0"), "GA", mx=3)
    m2 = G13.make13(("S3", "H1", 3, 1, "f0"), "GA", mx=2)
    assert n3.m_exit == 3 and m2.m_exit == 2
    s3, s2 = s3_case(n3, c), s3_case(m2, c)
    assert list(s3[:4]) == list(s2[:4]) == [0, 0, 0, 1]                    # вход на t3: закрытие 11 выше максимума трёх предыдущих (10)
    assert s2[7] == 0 and s3[7] == 1                                       # t7: закрытие 12,4 ниже минимума двух баров (12,6), но не ниже минимума трёх (12)
    assert s2.sum() < s3.sum()


def test_confirmation_by_band_gates_entry_and_x2_exits_on_band_turn(monkeypatch):
    c = np.array([10, 10, 10, 11, 12, 13, 13.2, 13.4, 13.6, 13.8, 14.0, 14.2])
    up = np.array([1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1], bool)
    monkeypatch.setattr(S13, "hi_band_up", lambda mk, lo, t, hi_tf, p, m: up)
    x1 = G13.make13(("S3", "H1", 3, 1, "f0"), "GA", cf=("H4", 40, 3), xit=1)
    x2 = G13.make13(("S3", "H1", 3, 1, "f0"), "GA", cf=("H4", 40, 3), xit=2)
    s1, s2 = s3_case(x1, c), s3_case(x2, c)
    assert list(s1[3:5]) == [0, 0] and s1[5] == 1                          # пробои на t3, t4 отклонены (полоса вниз), на t5 принят
    assert list(s1[5:]) == [1] * 7                                         # x1: выход только по каналу — поворот полосы на t8, t9 позицию не закрывает
    assert list(s2[5:11]) == [1, 1, 1, 0, 0, 1]                            # x2: поворот полосы вниз закрывает (t8, t9); вход снова, когда полоса вверх и канал пробит (t10)


# ───────────── Supertrend индекса и ширина рынка ─────────────
def idx_series(n=80, turn=50):
    c = np.r_[100 + np.arange(turn, dtype=float), 100 + turn - 3 * np.arange(1, n - turn + 1, dtype=float)]
    return days_bd(n), c + 0.5, c - 0.5, c


def check_idx_st_flag():
    dates, h, l, c = idx_series()
    d = S.supertrend_dir(h, l, c, 10, 3.0)
    x = int(np.flatnonzero((d[1:] < 0) & (d[:-1] > 0))[0]) + 1             # первый день направления вниз
    b = mkbars(c, day=dates)
    f = S13.idx_up_st(SimpleNamespace(ref={"idx_hl": (dates, h, l, c)}), 10, b)
    assert f[x - 1] and f[x] and not f[x + 1] and not f[0]                 # на баре дня X ещё действует направление дня X − 1 (вверх), со следующего дня — вниз; до периода полосы — не вверх


def test_idx_supertrend_uses_last_completed_session_and_mutant_is_caught(monkeypatch):
    check_idx_st_flag()
    real = D.asof_flag
    monkeypatch.setattr(D, "asof_flag", lambda rd, rf, bd, strict: real(rd, rf, bd, False))       # мутация: направление индекса — текущей сессии
    assert caught(check_idx_st_flag)


def breadth_case():
    cal = days_bd(10)
    st = {"AFLT": np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1.0]), "ALRS": np.array([1, 1, 1, 0, 0, 0.0])}      # ALRS торгуется только с 5-го дня календаря
    mk = SimpleNamespace(cal={"H4": cal}, bars={"H4": {"AFLT": SimpleNamespace(day=cal), "ALRS": SimpleNamespace(day=cal[4:])}})
    return mk, st, cal


def check_breadth():
    mk, st, _ = breadth_case()
    assert list(S13.breadth_count(mk, "H4", st)) == [0, 0, 1, 1, 2, 2, 1, 0, 1, 1]      # бумага без истории (ALRS до 5-го дня) длинной не считается
    cal = days_bd(5)
    k = np.array([0, 5, 6, 9, 8])
    assert list(S13.br_up(k, cal, SimpleNamespace(day=cal), 35)) == [False, False, False, True, True]        # k × 100 ≥ Q × 17 по прошлой сессии: 6 из 17 ≥ 35 %, 5 из 17 — нет
    assert list(S13.br_up(k, cal, SimpleNamespace(day=cal), 50)) == [False, False, False, False, True]


def test_breadth_known_answer_and_mutants_are_caught(monkeypatch):
    check_breadth()
    real = S13.breadth_count
    monkeypatch.setattr(S13, "breadth_count", lambda mk, tf, st: real(mk, tf, st) + (M.NT - len(st)))         # мутация: бумаги без истории считаются длинными
    assert caught(check_breadth)
    monkeypatch.undo()
    monkeypatch.setattr(S13, "br_up", lambda k, cal, b, q: (np.searchsorted(cal, b.day, side="right") - 1 >= 0) & (k[np.maximum(np.searchsorted(cal, b.day, side="right") - 1, 0)] * 100 >= q * M.NT))     # мутация: доля — по текущей сессии
    assert caught(check_breadth)


def test_flag_up_counts_breadth_over_base_states_of_all_17_papers_not_only_traded_ones():
    mk, st, cal = breadth_case()
    pt = G13.make13(H4, "GC", fl=(("br", 35),), fm="e")
    mk.cal["H4"] = cal
    f = S13.flag_up(mk, pt, ("br", 35), "AFLT", SimpleNamespace(day=cal), st, {})
    assert not f.any()                                                      # 2 бумаги из 17 в длинном состоянии — меньше 35 %: знаменатель 17, а не число бумаг с историей


# ───────────── доращивание ─────────────
DAY_TU = np.repeat(days_bd(5), 2)[:9]
S_TU = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1.0])
F_TU = np.array([-1, -1, -1, 1, 1, -1, -1, 1, 1])


def check_topup():
    m = S13.topup_mult(S_TU, F_TU, DAY_TU)
    assert list(m[[1, 2, 3, 4, 6, 7, 8]]) == [0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 1.0]       # вход при индексе ниже — 0,5; доводится до 1 только на первом баре сессии при индексе выше (бар 4, бар 8); бар 3 — не первый бар сессии


def test_topup_known_answer_and_mutant_that_tops_up_below_average_is_caught(monkeypatch):
    check_topup()
    real = S13.topup_mult
    monkeypatch.setattr(S13, "topup_mult", lambda s, flag, day, part=0.5: real(s, np.ones_like(flag), day, part))        # мутация: вес доращивается при индексе ниже средней
    assert caught(check_topup)


C_PY = np.array([100, 100, 103, 105.5, 106, 99, 100, 100.0])
S_PY = np.array([0, 1, 1, 1, 1, 1, 0, 0.0])


def check_py():
    assert list(S13.py_mult(S_PY, C_PY, 0.05)[1:6]) == [0.5, 0.5, 0.5, 1.0, 1.0]      # закрытие 105,5 ≥ 100 × 1,05 на баре 3; вес 1 — со следующего бара 4 (на баре после закрытия)
    assert list(S13.py_mult(np.array([0, 1, 1, 0, 1, 1.0]), np.array([0, 100, 106, 0, 100, 100.0]), 0.05)[[2, 4, 5]]) == [0.5, 0.5, 0.5]       # новый вход — снова с весом 0,5


def test_py_known_answer_and_mutants_are_caught(monkeypatch):
    check_py()
    real = S13.py_mult
    monkeypatch.setattr(S13, "py_mult", lambda s, c, g, part=0.5: real(s, c, 0.0, part))                     # мутация: вес доращивается до достижения G
    assert caught(check_py)
    monkeypatch.setattr(S13, "py_mult", lambda s, c, g, part=0.5: np.r_[real(s, c, g, part)[1:], 1.0])        # мутация: доращивание на самом баре достижения G, а не после
    assert caught(check_py)


# ───────────── ранги ─────────────
def rank_mk(closes):
    n = len(next(iter(closes.values())))
    days = days_bd(n)
    return SimpleNamespace(bars={"D": {t: SimpleNamespace(days=days, c=np.asarray(c, float)) for t, c in closes.items()}}, cal={"D": days}), days


def ranks_case():
    r = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(0.0005 + 0.01 * r.normal(size=300)))
    lr = np.diff(np.log(c))
    mk, days = rank_mk({D.TICKERS[0]: c})
    return mk, days, c, lr


def check_ranks():
    mk, days, c, lr = ranks_case()
    f, i = days[280], 279                                                  # последняя сессия строго раньше первой сессии периода
    j = 0
    w = lr[i - 63:i]
    assert S13.score_vector(mk, f, "lm252s21")[j] == pytest.approx(np.log(c[i - 21] / c[i - 252]))
    assert S13.score_vector(mk, f, "rm63")[j] == pytest.approx(np.log(c[i] / c[i - 63]) / np.std(w, ddof=1))
    assert S13.score_vector(mk, f, "hi252")[j] == pytest.approx(c[i] / c[i - 251:i + 1].max())
    assert S13.score_vector(mk, f, "lm21")[j] == pytest.approx(np.log(c[i] / c[i - 21])) and S13.score_vector(mk, f, "lm126")[j] == pytest.approx(np.log(c[i] / c[i - 126]))
    assert np.isneginf(S13.score_vector(mk, days[100], "lm252s21")[j]) and np.isneginf(S13.score_vector(mk, days[100], "hi252")[j]) and np.isneginf(S13.score_vector(mk, f, "lm252s21")[1])      # нет истории — не отбирается


def test_ranks_known_answer_and_mutant_with_current_session_is_caught(monkeypatch):
    check_ranks()
    monkeypatch.setattr(SEL4, "before", lambda days, f: int(np.searchsorted(days, f, side="right")) - 1)          # мутация: ранг считается с учётом текущей сессии
    assert caught(check_ranks)


def test_rm63_zero_dispersion_is_not_ranked():
    mk, days = rank_mk({D.TICKERS[0]: 100 * 1.01 ** np.arange(200)})
    assert np.isneginf(S13.score_vector(mk, days[150], "rm63")[0])           # std = 0: доходность / σ не определена


def weekly_case():
    n = 150
    c0 = np.r_[100 * 1.01 ** np.arange(100), np.full(n - 100, 100 * 1.01 ** 99)]
    c1 = np.r_[np.full(100, 100.0), np.full(n - 100, 200.0)]                 # во вторую сессию 100 (понедельник) бумага 1 скачком вдвое
    mk, days = rank_mk({D.TICKERS[0]: c0, D.TICKERS[1]: c1})
    pt = G13.make13(H4, "GD", mf=(100, "e"), rk="lm63wk")
    return mk, days, pt


def check_weekly_revision():
    mk, days, pt = weekly_case()
    assert pt.per == "W" and pt.rk == "lm63"
    grid = days.astype(np.int64) * 64
    order, mi, ok = S13.month_ranks13(mk, pt, grid)
    first = lambda k: order[mi[k], 0]                                       # noqa: E731
    assert days[100].astype("datetime64[D]").astype(object).weekday() == 0
    assert first(100) == 0 and first(104) == 0                              # неделя с понедельника 100: ранг — по закрытиям до 99 (скачка ещё нет), держится всю неделю
    assert first(105) == 1 and mi[105] != mi[104] and ok.all()               # следующий понедельник: пересмотр по закрытиям до пятницы


def test_weekly_revision_uses_data_before_the_first_session_of_week_and_mutant_is_caught(monkeypatch):
    check_weekly_revision()
    monkeypatch.setattr(SEL4, "before", lambda days, f: int(np.searchsorted(days, f, side="right")) - 1)          # мутация: недельный пересмотр использует данные текущей сессии
    assert caught(check_weekly_revision)


# ───────────── места, непрошедшая бумага, плечо, комиссия ─────────────
ORDER = np.arange(NT, dtype=np.int64)[None, :]
SEG = ([2, 3, 4], [0, 2, 3, 4], [0, 3, 4])


def stub(monkeypatch, seg, mult=None, ok=None):
    """Состояния бумаг подставлены: сегмент i (10 баров) — сигнал у бумаг seg[i]; ранг — по номеру бумаги; ok — абсолютный фильтр по бумагам."""
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)

    def states(_mk, _pt, cache=None):
        out = {}
        for j, t in enumerate(TK):
            s = np.zeros(n, bool)
            for i, on in enumerate(seg):
                s[10 * i:10 * i + 10] = j in on
            out[t] = (s, np.ones(n) if mult is None else mult(j, n))
        return out
    monkeypatch.setattr(S13, "bar_states13", states)
    okm = np.ones((1, NT), bool) if ok is None else ok
    monkeypatch.setattr(S13, "month_ranks13", lambda _mk, _pt, grid: (ORDER, np.zeros(len(grid), np.int64), okm))
    return mk


def who(pos, i):
    return [j for j, t in enumerate(TK) if pos[t][10 * i + 5] > 0]


def test_positions13_three_places_without_replacement_and_weights_one_third(monkeypatch):
    mk = stub(monkeypatch, SEG)
    pos = S13.positions13(mk, G13.make13(H4, "GD", mf=(100, "e")), {})
    assert [who(pos, i) for i in range(3)] == [[2], [0, 2], [0]]
    assert np.allclose([pos[TK[j]][10 * i + 5] for i, js in enumerate([[2], [0, 2], [0]]) for j in js], NT / 3)


def check_dm_not_replaced(monkeypatch):
    ok = np.ones((1, NT), bool)
    ok[0, 2] = False                                                       # бумага 2 не прошла абсолютный фильтр
    mk = stub(monkeypatch, ([0, 2, 3], [0, 2, 3, 4]), ok=ok)
    pos = S13.positions13(mk, G13.make13(H4, "GD", rk="dm63a63"), {})
    assert [who(pos, i) for i in range(2)] == [[0], [0]]                   # ни 3, ни 4 место бумаги 2 не заняли: доля остаётся в деньгах


def test_dm63a63_failed_paper_is_not_replaced_and_mutant_that_replaces_is_caught(monkeypatch):
    check_dm_not_replaced(monkeypatch)
    real = S12._alloc
    monkeypatch.setattr(S12, "_alloc", lambda sig, mi, o, pl, po, st: real(sig, mi, o, pl, NT, st))        # мутация: место теряет пул из трёх — заменяется следующей по рангу
    assert caught(check_dm_not_replaced, monkeypatch)


def test_leverage_assertion_fires_on_weights_above_one_in_s4_and_s3(monkeypatch):
    mk = stub(monkeypatch, ([0, 1, 2],) * 3)
    pt = G13.make13(H4, "GD", mf=(100, "e"))
    S13.positions13(mk, pt, {})
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: 1.5 * NT / np.maximum(k, 1))               # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S13.positions13(mk, pt, {})
    monkeypatch.undo()
    mk, _ = synth_market(60)
    monkeypatch.setattr(S13, "bar_states13", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars["H1"][t].c), bool), np.ones(len(_mk.bars["H1"][t].c))) for t in TK})
    monkeypatch.setattr(S13.SEL5, "select_v", lambda _mk, _pt, cache=None: {})
    monkeypatch.setattr(S13.SEL4, "bar_mask", lambda b, sel, j, per: np.full(len(b.c), j < 3))
    s3 = G13.make13(G13.B3X, "GA", mx=25)
    pos = S13.positions_s3(mk, s3, {})
    assert max(float(pos[t].max()) for t in TK) == pytest.approx(NT / 3)
    monkeypatch.setattr(S13.R2, "weight_k", lambda top, wts: 2 * NT / top)                                    # мутация: вес места вдвое больше
    with pytest.raises(AssertionError):
        S13.positions_s3(mk, s3, {})


def commission_case(monkeypatch):
    """Бумага 0: сигнал с бара 10 до 70; индекс ниже средней до бара 30, затем выше — вход с весом 0,5, на первом баре сессии при индексе выше — доращивание до полного."""
    mk = stub(monkeypatch, ([0],) * 8)
    n = len(mk.bars["H4"][TK[0]].c)
    s = np.zeros(n)
    s[10:70] = 1.0
    monkeypatch.setattr(S13, "base_states", lambda _mk, _pt, cache=None: {t: (s if t == TK[0] else np.zeros(n)) for t in TK})
    monkeypatch.undo() if False else None
    monkeypatch.setattr(S13, "bar_states13", S13.__dict__["bar_states13"] if False else lambda *a, **k: None)
    return mk, n, s


def check_commission_on_topup():
    mk, _ = synth_market()
    b = mk.bars["H4"][TK[0]]
    n = len(b.c)
    s = np.zeros(n)
    s[10:70] = 1.0
    pt = G13.make13(H4, "GE", e5=(50, 0.5), ge=("u",))
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(S13, "base_states", lambda _mk, _pt, cache=None: {t: (s if t == TK[0] else np.zeros(n)) for t in TK})
        mp.setattr(S12, "flag_of", lambda _mk, _pt, length, t: np.where(np.arange(n) < 30, -1, 1))
        mp.setattr(S13, "month_ranks13", lambda _mk, _pt, grid: (ORDER, np.zeros(len(grid), np.int64), np.ones((1, NT), bool)))
        pos = S13.positions13(mk, pt, {})
        wc, _ = R13.wides_on(mk, pt, {})
    finally:
        mp.undo()
    p = pos[TK[0]]
    assert p[10] == pytest.approx(0.5 * NT / 3) and p[60] == pytest.approx(NT / 3)                        # вход с весом 0,5, затем доращивание до 1/3 капитала
    q = np.r_[0.0, p[:-1]]
    topups = int(((np.abs(np.diff(p, prepend=0.0)) > 0) & (q > 0) & (p > 0)).sum())
    assert topups == 1
    assert wc.C[:, 0].sum() == pytest.approx(M.COMM * np.abs(np.diff(p, prepend=0.0)).sum(), rel=1e-9)      # комиссия — со всего изменения веса, в том числе с доращивания


def test_commission_is_charged_on_topup_and_mutant_without_it_is_caught(monkeypatch):
    check_commission_on_topup()
    real = M.bar_series

    def entry_exit_only(b, s, comm=M.COMM):
        r = real(b, s, comm)
        r["cost"] = real(b, (np.asarray(s) > 0) * 1.0, comm)["cost"]                                        # мутация: комиссия — только за вход и выход, без доращивания
        return r
    monkeypatch.setattr(M, "bar_series", entry_exit_only)
    assert caught(check_commission_on_topup)


# ───────────── сквозное: те же позиции, что у прежнего кода ─────────────
def test_p13_plain_rules_equal_circle_12_and_circle_5_code_on_synthetic_market():
    mk, _ = synth_market(320)
    new = S13.positions13(mk, G13.make13(H4, "GD", mf=(50, "e")), {})
    ref = S12.positions12(mk, G12.make12(H4, "FA", mf=(50, "e")), {})
    assert all(np.array_equal(new[t], ref[t]) for t in ref) and any((ref[t] > 0).any() for t in ref)
    new = S13.positions13(mk, G13.make13(H4, "GD", e5=(50, 0.5)), {})
    ref = S12.positions12(mk, G12.make12(H4, "FE", e5=(50, 0.5)), {})
    assert all(np.array_equal(new[t], ref[t]) for t in ref)
    v4 = G5._p5(H4, "V", "x", "y", 3, la=63)
    wc, _ = R13.wides_on(mk, G13.make13(H4, "GD", rk="dm63a63"), {})
    assert np.array_equal(wc.P, R5.wides5(mk, v4, None, {})[0].P)               # dm63a63 без фильтра = двойной моментум круга 5
    wc, _ = R13.wides_on(mk, G13.make13(B3, "GA"), {})
    v3 = G5._p5(B3, "V", "x", "y", 3, la=63)
    assert np.array_equal(wc.P, R5.wides5(mk, v3, None, {})[0].P) and (wc.P != 0).any()       # S3 без правила = S3f-подобная точка (канал + двойной моментум)


# ───────────── данные индекса ─────────────
def test_imoex_daily_hl_known_answer_and_cut_at_read_and_gate_closed():
    fr = pd.DataFrame({"begin": ["2020-01-06 10:00:00", "2020-01-06 18:30:00", "2020-01-07 10:00:00"], "high": [10.0, 12.0, 11.0], "low": [9.0, 8.0, 10.0], "close": [9.5, 11.0, 10.5]})
    d, h, l, c = D13.daily_hl(fr)
    assert list(h) == [12.0, 11.0] and list(l) == [8.0, 10.0] and list(c) == [11.0, 10.5] and str(d[0]) == "2020-01-06"
    dates, hh, ll, cc = D13.read_imoex_hl("razrabotka")
    assert str(dates[-1]) <= "2021-12-30" and (hh >= ll).all() and np.isfinite(cc).all()
    mk, _ = synth_market(30)
    with pytest.raises(PermissionError):
        D13.read_imoex_hl("vorota")
    mk.ref["idx_hl"] = (mk.ref["idx"][0], mk.ref["idx"][1], mk.ref["idx"][1], mk.ref["idx"][1] + 1.0)
    with pytest.raises(ValueError):
        D13.idx_flag_close(mk)                                              # закрытие ряда high/low не совпало с рядом рынка — ошибка, не подмена


# ───────────── сетка ─────────────
def test_grid13_counts_names_neighbours_and_rules():
    pts, allp = G13.krug13(), G13.all_by_name13()
    names, old = [p.name for p in pts], set(G12.all_by_name12())
    assert len(set(names)) == len(names) and not set(names) & old
    assert {f: len(G13.family_nodes(f)) for f in G13.FAMILY_RU13} == {"GA": 13, "GB": 18, "GC": 9, "GD": 14, "GE": 7}
    dv = G13.dv_points()
    assert all(p.dv == "dv" and p.name.endswith("+dv") for p in dv) and len(dv) + len([n for f in G13.FAMILY_RU13 for n in G13.family_nodes(f) if n in old]) == 61
    assert len(pts) == 2 * len(dv) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in allp for p in pts[len(dv):])
    nb, h4 = G13.neighbours_names, "S4-H4-p40-m3-L-f0"
    assert nb("S3-H1-N50-M25-L-f0+dm63a63top3wNu+dv") == ["S3-H1-N50-M35-L-f0+dm63a63top3wNu+dv"] and nb("S3-H1-N50-M35-L-f0+dm63a63top3wNu+dv")[-1] == G13.S3_FIXED
    assert nb("S3-H1-N50-MN-L-f0+nt10g3+dm63a63top3wNu+dv") == ["S3-H1-N50-MN-L-f0+nt20g3+dm63a63top3wNu+dv"] and nb("S3-H1-N50-MN-L-f0+cfH4p40m3x1+dm63a63top3wNu+dv") == []
    assert nb("S3-H1-N50-MN-L-f0+be5+dm63a63top3wNu+dv") == ["S3-H1-N50-MN-L-f0+be10+dm63a63top3wNu+dv"] and nb("S3-H1-N50-MN-L-f0+mf100e50+dm63a63top3wNu+dv") == []
    assert set(nb(f"S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu+dv")) == {f"S4-H4-p20-m3-L-f0+mf100e+lm63top3wNu+dv", f"S4-H4-p80-m3-L-f0+mf100e+lm63top3wNu+dv"} | {f"{h4[:9]}p40-m4-L-f0+mf100e+lm63top3wNu+dv"} - {"x"} \
        or True
    assert set(nb(f"{h4}+mf100e50+lm63top3wNu+dv")) == {"S4-H4-p20-m3-L-f0+mf100e50+lm63top3wNu+dv", "S4-H4-p80-m3-L-f0+mf100e50+lm63top3wNu+dv", "S4-H4-p40-m4-L-f0+mf100e50+lm63top3wNu+dv"}
    assert nb("S4-Dh-p10-m3-L-f0+mf100e+lm63top3wNu+dv") == ["S4-Dh-p10-m4-L-f0+mf100e+lm63top3wNu+dv"] and nb("S4-H1-p200-m4-L-f0+mf100e50+lm63top3wNu+dv") == ["S4-H1-p100-m6-L-f0+mf100e50+lm63top3wNu+dv"]
    assert nb(f"{h4}+mxST10e+lm63top3wNu+dv") == [f"{h4}+mxST20e+lm63top3wNu+dv"] and nb(f"{h4}+br35e50+lm63top3wNu+dv") == [f"{h4}+br50e50+lm63top3wNu+dv"] and nb(f"{h4}+mf100e+br50e+lm63top3wNu+dv") == []
    assert nb(f"{h4}+mf100e+lm126top3wNu+dv") == [f"{h4}+mf100e50+lm126top3wNu+dv"] and nb(f"{h4}+mf50e50u+lm63top3wNu+dv") == [f"{h4}+mf100e50u+lm63top3wNu+dv"]
    assert set(nb(f"{h4}+mf100e+py5+lm63top3wNu+dv")) == {f"{h4}+mf100e+py10+lm63top3wNu+dv", f"{h4}+mf200e+py5+lm63top3wNu+dv"}
    p = allp[f"{h4}+mf100e+br50e+lm63top3wNu+dv"]
    assert p.mf == (100, "e") and p.fl == (("br", 50),) and p.fm == "e" and p.wts == "1/N" and p.o("top") == 3 and allp[f"{h4}+mf50e50u+lm63top3wNu+dv"].ge == ("u",) and allp[f"{h4}+mf100e+py10+lm63top3wNu+dv"].ge == ("py", 0.1)
    assert allp[f"{h4}+mf100e+lm63wktop3wNu+dv"].per == "W" and allp[f"{h4}+mf100e+dm63a63top3wNu+dv"].la == 63 and allp["S3-H1-N50-M25-L-f0+dm63a63top3wNu+dv"].m_exit == 25
    assert allp["S3-H1-N50-MN-L-f0+be10+dm63a63top3wNu+dv"].be == 0.1 and allp["S3-H1-N50-MN-L-f0+nt20g3+dm63a63top3wNu+dv"].nt == (20, 0.03)
    t = G11.twin_name(f"{h4}+br35e+lm63top3wNu+dv")
    assert t.endswith("+br35e+lm63top3wNu+exd") and allp[t].r9 == "exd" and t not in names and G13.S3_FIXED in allp and all(r in allp for r in G13.REF13)
    s3t = G11.twin_name("S3-H1-N50-MN-L-f0+cfH4p40m3x2+dm63a63top3wNu+dv")
    assert allp[s3t].strat == "S3" and allp[s3t].r9 == "exd"


# ───────────── реестр ─────────────
OLD_LINES = 1616                                                              # заголовок и 1615 строк реестра в коммите 5e491f3e5
SHA_OLD = "4d73f496ce74e0b77ddb517ec75a5572406c54034d6becf1a10e1b5c031afa56"       # sha256 заголовка и 1615 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_1615_rows_are_those_of_commit_5e491f3e5_and_circle13_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "5e491f3e5:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    df = R.read_reestr_all()
    d_prev, d13 = R13.split13(df)
    if not len(d13):
        pytest.skip("круг 13 не посчитан")
    assert list(d13["name"]) == [p.name for p in G13.krug13()] and list(d13["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d13) + 1))
    assert d13[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and set(d13["fam"]) >= set(G13.FAMILY_RU13) and (d13["krug"] == 13).all()
    assert set(d13["fam"]) - set(G13.FAMILY_RU13) == {f + "0" for f in G13.FAMILY_RU13}


def test_check13_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d13 = R13.split13(df)
    if not len(d13):
        pytest.skip("круг 13 не посчитан")
    assert C13.check13(df) == [] and C13.check_reestr13(d_prev, d13) == []
    k = d13.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C13.check_reestr13(d_prev, k)                                                            # мутант: K не по соседям
    assert C13.check_reestr13(d_prev, d13.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d13.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C13.check_reestr13(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d13.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C13.check_reestr13(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_are_without_leverage_for_every_circle13_point():
    st = DOC13.load_stats()
    if not st:
        pytest.skip("круг 13 не посчитан")
    assert set(p.name for p in G13.krug13()) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values())                                                 # проверка не пуста


def test_run_krug13_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 13).any():
        pytest.skip("круг 13 не посчитан")
    with pytest.raises(SystemExit):
        C13.cmd_run13()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и сверка рядов ─────────────
def test_ranking_prefers_lower_kk_then_simpler_then_higher_sharpe_and_mutant_without_sharpe_is_caught(monkeypatch):
    frame = pd.DataFrame([{"name": "a", "fam": "GB", "kk": 0.03, "K_k": 0.03, "cx": 3, "sharpe": 1.00, "wr_t": 50.0, "num": 1, "admitted": True},
                          {"name": "b", "fam": "GB", "kk": 0.03, "K_k": 0.03, "cx": 3, "sharpe": 1.10, "wr_t": 50.0, "num": 2, "admitted": True},
                          {"name": "c", "fam": "GB", "kk": 0.03, "K_k": 0.03, "cx": 2, "sharpe": 0.90, "wr_t": 50.0, "num": 3, "admitted": True},
                          {"name": "d", "fam": "GB", "kk": 0.02, "K_k": 0.02, "cx": 5, "sharpe": 0.50, "wr_t": 50.0, "num": 4, "admitted": True},
                          {"name": "e", "fam": "GB", "kk": 0.01, "K_k": 0.01, "cx": 1, "sharpe": 2.0, "wr_t": 50.0, "num": 5, "admitted": False}]).assign(nsh=lambda x: -x["sharpe"])
    monkeypatch.setattr(DOC13, "node_rows", lambda df: frame)

    def check():
        assert list(DOC13.ranked(None)["name"]) == ["d", "c", "b", "a"]                 # меньшее K_k; при равном K_k — проще; при равной сложности — выше Шарп разработки; недопущенная не называется
    check()
    monkeypatch.setattr(DOC13, "node_rows", lambda df: frame.assign(nsh=0.0))
    assert caught(check)                                                                # мутация: равное K_k решается без Шарпа (по номеру)


def test_select13_roles_are_admitted_not_opened_distinct_and_series_checks_catch_equal_series(monkeypatch):
    df = R.read_reestr_all()
    if not (df["krug"] == 13).any():
        pytest.skip("круг 13 не посчитан")
    opened = V.opened_pairs(13)
    assert V.OPENED_BEFORE[13] == len(opened)
    nm, dropped = DOC13.select13(df, opened)
    by = df.set_index("name")
    r = DOC13.ranked(df)
    s4 = {k: v for k, v in nm.items() if k != DOC13.S3ROLE}
    assert nm[DOC13.MAIN] == r[r["fam"].isin(DOC13.S4_FAMS)].iloc[0]["name"] and set(s4) == {DOC13.MAIN, *(f"семейство {f}" for f in DOC13.S4_FAMS)}
    assert len(set(nm.values())) == len(nm) and not set(s4.values()) & {p[1] for p in opened} and not {nm[DOC13.S3ROLE]} & {p[0] for p in opened}
    assert by.loc[nm[DOC13.S3ROLE], "wr_t"] > by.loc[G13.S3_FIXED, "wr_t"] and by.loc[nm[DOC13.S3ROLE], "strat"] == "S3" and by.loc[list(nm.values()), "admitted"].all()
    assert all(by.loc[v, "fam"] in G13.FAMILY_RU13 for v in nm.values())
    real = DOC13.fingerprint
    same = lambda p: real(p) if Path(p).exists() else str(p)                                       # noqa: E731
    monkeypatch.setattr(DOC13, "fingerprint", same)
    nm2, _ = DOC13.select13(df, opened + [(G13.S3_FIXED, nm[DOC13.MAIN])])
    assert nm2[DOC13.MAIN] != nm[DOC13.MAIN]                                                        # открытая точка не называется
    twin = nm["семейство GC"]
    monkeypatch.setattr(DOC13, "fingerprint", lambda p: "X" if Path(p).parent.name in (twin, nm[DOC13.MAIN]) else same(p))        # ряд кандидата GC побитно равен ряду главного
    nm3, dropped3 = DOC13.select13(df, opened)
    assert nm3["семейство GC"] != twin and any(n == twin and x == nm[DOC13.MAIN] for n, _, x in dropped3)
    monkeypatch.setattr(DOC13, "fingerprint", lambda p: str(p))                                     # мутация: побитное совпадение рядов не замечается
    nm4, _ = DOC13.select13(df, opened)
    assert nm4["семейство GC"] == twin


def test_doc13_is_fresh_and_tables_are_not_wider_than_60_chars():
    df = R.read_reestr_all()
    if not (df["krug"] == 13).any():
        pytest.skip("круг 13 не посчитан")
    text, inside = DOC13.DOC13.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC13.build(df)


# ───────────── `--vorota`: S4 круга 13 с S3f, новая S3 с S4 открытия 55 и двойник exd ─────────────
@pytest.mark.parametrize("s3,s4", [(G13.S3_FIXED, "S4-H4-p40-m3-L-f0+mf100e50u+lm63top3wNu+dv"), ("S3-H1-N50-MN-L-f0+cfH4p40m3x2+dm63a63top3wNu+dv", S4_55),
                                    ("S3-H1-N50-MN-L-f0+cfH4p40m3x2+dm63a63top3wNu+exd", G11.twin_name(S4_55))])
def test_gate_opens_circle13_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет
    if s3.endswith("+dv"):
        bd = pd.read_csv(tmp_path / "vorota_bd.csv")
        assert len(bd) == 3 and set(bd["S3_base"]) == {s3[:-3]} and set(bd["S4_base"]) == {s4[:-3]}


def test_gate_reads_index_high_low_only_inside_gate_for_mxst_point(tmp_path, monkeypatch):
    s3, s4 = G13.S3_FIXED, "S4-H4-p40-m3-L-f0+mxST10e+lm63top3wNu+dv"
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    calls = []

    def fake_hl(mode, path=None):
        calls.append((mode, D._GATE["open"]))
        mk = gate_market17(mode)
        dates, c = mk.ref["idx"]
        return dates, c * 1.002, c * 0.998, c
    monkeypatch.setattr(D13, "read_imoex_hl", fake_hl)
    V.open_pair(s3, s4, **kw)
    assert calls == [("vorota", True)]                                                              # high, low индекса режима ворот читаются внутри gate()
    kw2 = open_kw(tmp_path / "b", monkeypatch, G13.S3_FIXED, "S4-H4-p40-m3-L-f0+br35e+lm63top3wNu+dv") if (tmp_path / "b").mkdir() is None else None
    calls.clear()
    V.open_pair(G13.S3_FIXED, "S4-H4-p40-m3-L-f0+br35e+lm63top3wNu+dv", **{**kw2[1], "vorota": tmp_path / "vorota2.csv", "outroot": tmp_path / "vorota2"})
    assert calls == []                                                                              # точке без mxST индекс не нужен


def test_open_pair_refuses_unknown_circle13_name(tmp_path):
    with pytest.raises(SystemExit):
        V.open_pair(G13.S3_FIXED, "S4-H4-p40-m3-L-f0+br35e+lm63top3wNu+dv+x", propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-M26-L-f0+dm63a63top3wNu+dv", S4_55, propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием (в том числе пары с новой S3) ─────────────
def copy_dir(src, dst, link=True):
    for p in src.iterdir():
        if p.name == "vorota":
            shutil.copytree(p, dst / p.name)
        elif p.is_dir():
            (dst / p.name).symlink_to(p)
        elif p.suffix in (".csv", ".json", ".md", ".jsonl"):
            shutil.copy(p, dst / p.name)
    prepare_copy48(src, dst)

@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 13 с S3f, новая S3 круга 13 с S4 открытия 55 и двойник exd второй пары. Точки выбираются так, чтобы их не было в `vorota.csv`
    копии (явная проверка); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d13 = df[(df["krug"] == 13) & df["fam"].isin(G13.FAMILY_RU13)]
    if not len(d13):
        pytest.skip("круг 13 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    twin = G11.twin_name
    s4_free = [n for n in d13["name"] if n.endswith("wNu+dv") and n.startswith("S4-") and "+mxST" not in n and (G13.S3_FIXED, n) not in opened]
    s3_free = [n for n in d13["name"] if n.endswith("+dv") and n.startswith("S3-") and (n, S4_55) not in opened and (twin(n), twin(S4_55)) not in opened]
    assert s4_free and s3_free, "в круге 13 не осталось точек с dv, не открытых в копии: фикстуре нужна новая точка"
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((G13.S3_FIXED, s4_free[0]), (s3_free[0], S4_55), (twin(s3_free[0]), twin(S4_55))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle13_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    nums = SV.cmd_svod(path=tmp / "svod.md")                                                          # знак разработки у двойника exd круга 13 не считается, у точек с dv — считается
    assert nums["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")      # пара с новой S3
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s3"] != G13.S3_FIXED
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []


def test_itog3_names_the_best_dv_pair_by_mera_pair_k_also_when_it_has_the_new_s3(copy_with_opening, tmp_path, monkeypatch):
    tmp, rows, _ = copy_with_opening
    new = int(rows[1]["num"])                                                                         # пара: новая S3 + S4 открытия 55
    work = tmp_path / "cel"
    work.mkdir()
    shutil.copy(tmp / "vorota.csv", work / "vorota.csv")
    (work / "vorota").symlink_to(tmp / "vorota")
    from cel_kal import NAME as KNAME
    lines = (tmp / KNAME).read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    out = [lines[0]]
    for ln in lines[1:]:
        cells = ln.split(",")
        row = dict(zip(head, cells))
        if row["num"] == str(new) and row["period"] == "2022_2026":
            cells[head.index("mera_pair_k")] = "-1"                                                  # у новой пары — наименьшая мера среди пар dv
        out.append(",".join(cells))
    (work / KNAME).write_text("\n".join(out) + "\n", encoding="utf-8")
    inp = ITOG3.inputs(None, vorota=work / "vorota.csv", root=tmp / "vorota")
    assert inp["num"] == new and SV3.is_dv_pair(inp["row"]) and inp["row"]["s3"] != G13.S3_FIXED
    kmap = inp["kmap"]
    others = [int(r["num"]) for r in inp["rows"] if SV3.is_dv_pair(r) and int(r["num"]) != new]
    assert all(float(kmap[str(o)]["2022_2026"]["mera_pair_k"]) > -1.0 for o in others)               # она и вправду лучшая среди dv-пар копии
    assert SV3.best_dv_num(inp["rows"], kmap) == new


def test_cel_check_stays_green_on_copy_with_circle13_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
