"""Т-007, Л34: правила круга 11 (CEL_KARTOCHKA.md, «Т-007 … круг 11») — фильтр рынка `mfL` (режимы `h`, `e`), веса, обратные волатильности (`wiv63`, `wiv126`), две полосы Supertrend (`st2`, выходы `a`, `b`),
выход по времени при отсутствии движения (`ntT_g`). Только прошлое: индекс и σ — по данным ДО первой сессии периода (или до сессии бара), старшая полоса — по последнему ЗАКРЫТОМУ старшему бару.
Состояние s[t] — позиция после закрытия бара t (как в `cel_strat2`); отбор бумаг и веса применяются выше (`cel_run11`).

mf. Флаг — прежний фильтр `mkt` круга 1 (`cel_run2.filter_flag`: закрытие IMOEX последней ЗАВЕРШЁННОЙ сессии выше простой средней за L сессий по ту же сессию; SMA не определена — вне рынка).
  Режим `h` — это прежний код (`состояние × (флаг > 0)`): позиция есть, только пока индекс выше средней; ниже — выход на первом баре сессии, возврат — когда индекс снова выше и состояние длинное.
  Режим `e` — флаг только на входе: позиция, открытая при индексе выше средней, держится до выхода стратегии; вход при индексе ниже средней отброшен до следующего входа стратегии.
wiv. σ — стандартное отклонение (ddof = 1) дневных логарифмических доходностей закрытия за win сессий по прошлую сессию (последняя сессия строго раньше первой сессии периода); вес ∝ 1/σ, сумма весов по
  отбору (без отбора — по бумагам с σ) равна 1, пересчёт — в день пересмотра отбора (первая сессия месяца); бумага без σ (меньше win+1 закрытий или σ = 0) не участвует и не заменяется.
st2. Старшая полоса — Supertrend на старшем таймфрейме (`D` или `H4`), на баре младшего таймфрейма i берётся последний старший бар, закрывшийся не позже закрытия бара i.
nt. Единственная проверка: на последнем баре сессии, отстоящей от сессии входа на T сессий, закрытие не выше цены входа × (1 + g) — выход на этом закрытии; новый вход — только по новому перевороту вверх."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_strat2 as S2  # noqa: E402

njit = S.njit


# ───────────── фильтр рынка ─────────────
def mf_apply(s, flag, mode):
    """Состояние s (0 / 1 по барам) под фильтром рынка: flag > 0 — индекс последней завершённой сессии выше средней. `h` — позиция только при флаге; `e` — флаг смотрится на баре входа."""
    up = np.asarray(flag) > 0
    if mode == "h":
        return s * up
    ent = (s > 0) & (np.r_[0.0, s[:-1]] <= 0)
    ok = np.r_[False, up[ent]]
    return s * ok[np.cumsum(ent)]


def mf_states(mk, pt, st):
    """{бумага: состояние под фильтром рынка точки} по состояниям базы st; флаг — прежний `mkt` (`cel_run2.filter_flag`) с SMA длины L."""
    L, mode = pt.mf
    ns = SimpleNamespace(filt="mkt", sma=L, tf=pt.tf)
    return {t: mf_apply(s, R2.filter_flag(mk, ns, t, mk.bars[pt.tf][t]), mode) for t, s in st.items()}


# ───────────── две полосы ─────────────
def band_up(b, p, m):
    """Направление Supertrend вверх на барах b (то же определение, что у `cel_strat2.s4_arrays`)."""
    return S2.s4_arrays(b, p, m)[1]


def last_lo_of_hi(lo, hi, hi_tf):
    """Индекс последнего младшего бара каждого старшего бара: D — последний бар дня; H4 из H1 — блоки по 4 бара внутри дня (как `cel_dannye.to_h4`)."""
    if hi_tf == "D":
        i = np.searchsorted(lo.day, hi.days, side="right") - 1
        if (i < 0).any() or (lo.day[i] != hi.days).any():
            raise ValueError("старший дневной бар без баров младшего таймфрейма в тот же день")
        return i
    if hi_tf == "H1":                                                                # Л61: старший бар = младший (основа на часовых барах с каналом `uDN50`)
        return np.arange(len(lo.c))
    k = np.arange(len(lo.c)) - np.searchsorted(lo.day, lo.day, side="left")
    ends = np.r_[np.flatnonzero(k % 4 == 0)[1:] - 1, len(lo.c) - 1]
    if len(ends) != len(hi.c):
        raise ValueError("число блоков H4 не равно числу старших баров")
    return ends


def closed_index(last_lo, n):
    """Для каждого бара i младшего таймфрейма — индекс последнего старшего бара, закрывшегося не позже закрытия бара i (−1 — ещё нет)."""
    return np.searchsorted(last_lo, np.arange(n), side="right") - 1


def st2_arrays(up_lo, up_hi, ex):
    """(вход, удержание): вход — обе полосы вверх; выход `a` — любая повернула вниз; `b` — только младшая (старшая нужна лишь для входа)."""
    ent = up_lo & up_hi
    return ent, (ent if ex == "a" else up_lo)


def st2_state(lo, hi, hi_tf, lo_band, hi_band, ex):
    up_lo = band_up(lo, *lo_band)
    ci = closed_index(last_lo_of_hi(lo, hi, hi_tf), len(lo.c))
    uh = band_up(hi, *hi_band)
    up_hi = np.where(ci >= 0, uh[np.maximum(ci, 0)], False)
    ent, hold = st2_arrays(up_lo, up_hi, ex)
    return S2.run_engine(ent, hold, lo.c)


# ───────────── выход по времени ─────────────
def session_clock(b):
    """Номер сессии бара (T считается сессиями, не барами)."""
    return b.didx.astype(float)


@njit(cache=True)
def _nt_loop(up, c, clock, last, tmax, g):
    n = len(c)
    out = np.zeros(n)
    s, armed, ec, ecl = 0.0, True, 0.0, 0.0
    for t in range(n):
        if s > 0.0:
            if not up[t]:
                s = 0.0
            elif last[t] and clock[t] - ecl == tmax and c[t] <= ec * (1.0 + g):
                s = 0.0
                armed = False
        elif up[t] and armed:
            s, ec, ecl = 1.0, c[t], clock[t]
        if s == 0.0 and not up[t]:
            armed = True
        out[t] = s
    return out


def nt_state(b, up, tmax, g):
    last = np.r_[b.day[1:] != b.day[:-1], True]
    return _nt_loop(np.asarray(up, np.bool_), np.asarray(b.c, float), session_clock(b), last, float(tmax), float(g))


# ───────────── веса, обратные волатильности ─────────────
def _last_done(days, f):
    """Индекс последней сессии строго раньше первой сессии периода f."""
    return SEL4.before(days, f)


def sigma_scores(mk, f, win):
    """σ дневных логарифмических доходностей закрытия за win сессий по 17 бумагам (до сессии, предшествующей f); нет win+1 закрытий — NaN."""
    r = np.full(M.NT, np.nan)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i = _last_done(b.days, f)
        if i >= win:
            r[j] = float(np.std(np.diff(np.log(b.c[i - win:i + 1])), ddof=1))
    return r


def inv_sigma(sig):
    return 1.0 / sig


def normalise(x):
    return x / x.sum()


def iv_vector(sig, sel):
    """Веса отобранных бумаг (булев вектор sel): ∝ 1/σ, сумма 1; бумага без σ (NaN, ≤ 0) не участвует; никого нет — нули."""
    ok = sel & np.isfinite(sig) & (sig > 0)
    w = np.zeros(M.NT)
    if ok.any():
        w[ok] = normalise(inv_sigma(sig[ok]))
    return w


def iv_weights(mk, pt):
    """{ключ периода: вектор весов 17} точки с весами wiv (пересчёт в первую сессию месяца): отбор — N сильнейших за `pt.lm` сессий (без отбора — все бумаги с σ)."""
    n, out = pt.o("top"), {}
    for key, f in SEL4.first_sessions(mk.cal["D"], pt.per).items():
        sig = sigma_scores(mk, f, pt.iv)
        sel = SEL4.top_mask(SEL4.mom_scores(mk, f, pt.lm), n) if n else np.ones(M.NT, bool)
        out[key] = iv_vector(sig, sel)
    return out


def bar_weight(b, wts, j, per="M"):
    """Вес бумаги j на каждом баре: вектор весов периода бара (период без записи — 0)."""
    u, inv = np.unique(SEL4.period_key(b.day, per), return_inverse=True)
    return np.array([float(wts[x][j]) if x in wts else 0.0 for x in u])[inv]


# ───────────── состояние и позиции точки ─────────────
def state11(mk, pt, cache=None):
    """{бумага: состояние после правила точки (до отбора бумаг и весов)}: база (`cel_run4.states`) и фильтр рынка, либо две полосы, либо выход по времени."""
    if pt.st2 or pt.nt:
        key = ("p11", pt.strat, pt.tf, pt.a, pt.b, pt.st2, pt.nt)
        if cache is not None and key in cache:
            return cache[key]
        out = {}
        for t, b in mk.bars[pt.tf].items():
            if pt.st2:
                out[t] = st2_state(b, mk.bars[pt.st2[0]][t], pt.st2[0], (pt.a, pt.b), pt.st2[1:3], pt.st2[3])
            else:
                out[t] = nt_state(b, band_up(b, pt.a, pt.b), *pt.nt)
        if cache is not None:
            cache[key] = out
        return out
    st = R4.states(mk, pt, cache)
    return mf_states(mk, pt, st) if pt.mf else st


def positions11(mk, pt, cache=None):
    """Позиции по бумагам: состояние × маска отбора × вес (k = 17/N при равных весах; 17 × вес wiv — «среднее по 17»)."""
    st, n = state11(mk, pt, cache), pt.o("top")
    if not pt.iv and not n:
        return st
    if not pt.iv:
        sel, k = SEL4.select4(mk, pt), R2.weight_k(n, pt.wts)
        return {t: s * SEL4.bar_mask(mk.bars[pt.tf][t], sel, D.TICKERS.index(t), pt.per) * k for t, s in st.items()}
    w = iv_weights(mk, pt)
    return {t: s * bar_weight(mk.bars[pt.tf][t], w, D.TICKERS.index(t), pt.per) * M.NT for t, s in st.items()}


def scale_of(pt):
    """Масштаб Wide (просадка единичной позиции): равные веса — 17/N; wiv с отбором — среднее k = 17/N; wiv без отбора — 1."""
    n = pt.o("top")
    return M.NT / n if n else 1.0
