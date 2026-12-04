"""Связь «карточка → расчёт ступени» для лестниц HAR-J h = 1 и h = 5 (тесты `test_gl3v_harj_h{1,5}_svyaz.py`). Здесь:
(1) свой разбор приложения и таблиц карточки `docs/plany/harj/LESTNICA_SNIZU.md` (не `spec.parse_card` и не литералы кода);
(2) синтетическая панель, где соседние спецификации различимы (у бумаг свои уровни, J — доля RV с нулями, всплеск RV в 2019 для фильтра уровней);
(3) независимый эталон `ref_forecast`: свои признаки (окна по бумаге), МНК numpy.linalg.lstsq на масштабированных столбцах, σ̂²/2, фильтр, КЛ1 перебором по датам — без импорта
проверяемых пакетов `harj_h1` / `harj_h5` и без кода `t1` / `kal`; (4) перехват МНК проекта (`t1.fit.fit`), чтобы сверить регрессоры и число параметров каждой ступени с карточкой."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

CARD = Path(__file__).resolve().parents[1] / "docs/plany/harj/LESTNICA_SNIZU.md"
HEAD = ["lest", "n", "forma", "kal", "svob", "k", "skachki", "wm", "param", "ozhid"]
LATIN = {"1а": "1a", "1б": "1b", "1в": "1v"}
EPS, MIN_PAIRS = 1e-10, 60  # сторож ln и минимум закрытых пар КЛ1 — константы протокола (карточка 1.3; `kal/pit.py:11`)


@dataclass(frozen=True)
class Card:
    n: str
    forma: str
    kal: str
    svob: str
    k: int
    skachki: int
    wm: int
    param: int
    ozhid: str = ""  # «записано x» — ступень готова, «оценка a–b» — считается кодом

    @property
    def ready(self) -> bool:
        return self.ozhid.startswith("записано")


def card_appendix(lest: str) -> list:
    """Строки лестницы `lest` (h1 | h5) из блока `csv lestnica` приложения карточки."""
    blk = re.search(r"```csv lestnica\n(.*?)```", CARD.read_text(encoding="utf-8"), re.S).group(1).strip().splitlines()
    assert blk[0].split(";") == HEAD
    rows = [dict(zip(HEAD, ln.split(";"))) for ln in blk[1:]]
    return [Card(r["n"], r["forma"], r["kal"], r["svob"], int(r["k"]), int(r["skachki"]), int(r["wm"]), int(r["param"]), r["ozhid"]) for r in rows if r["lest"] == lest]


def card_prose(section: str) -> dict:
    """Таблица ступеней раздела 2.1 | 2.2 карточки: {n: (параметров, k)} — столбцы «Пар.» и «k» (независимо от приложения)."""
    txt = CARD.read_text(encoding="utf-8")
    body = re.search(rf"### {re.escape(section)}\..*?(?=\n#{{2,3}} )", txt, re.S).group(0)
    out = {}
    for ln in body.splitlines():
        c = [x.strip() for x in ln.split("|")]
        if len(c) > 8 and re.fullmatch(r"1[абв]|[2-6]", c[1]):
            out[LATIN.get(c[1], c[1])] = (int(c[5]), int(c[7]))
    return out


# ---- синтетическая панель ----------------------------------------------------------------------------------------------------------------------------------------
def make_panel(n_tickers=17, start="2014-07-01", end="2019-12-31", tail="2020-02-14", seed=11, spike=None) -> pd.DataFrame:
    """Панель шкалы О: date, ticker, rv, jump, jump_annualized, jump_lag*, цели y{h}, tp{h} (посчитаны до обрезки по `end`, как в `data.load`). rv — лог-AR(1) к уровню бумаги
    (уровни разные ⇒ свободные члены бумаг различимы), J — доля RV с 18 % нулей; spike = (номер бумаги, дата, множитель): всплеск RV на 3 дня."""
    days, rng = pd.bdate_range(start, tail), np.random.default_rng(seed)
    mu, z = rng.normal(0, 0.6, n_tickers), np.zeros((len(days), n_tickers))
    for j in range(1, len(days)):
        z[j] = mu + 0.9 * (z[j - 1] - mu) + rng.normal(0, 0.35, n_tickers)
    rv = 1e-4 * np.exp(z)
    if spike:
        k = int(np.searchsorted(days, pd.Timestamp(spike[1])))
        rv[k:k + 3, spike[0]] *= spike[2]
    jump = np.where(rng.random(rv.shape) < 0.18, 0.0, rv * rng.uniform(0.02, 0.3, rv.shape))
    out = []
    for i in range(n_tickers):
        d = pd.DataFrame({"date": days, "ticker": f"T{i:02d}", "rv": rv[:, i], "jump": jump[:, i]})
        d["jump_annualized"] = d["jump"] * 15.8
        for c, s in (("jump_lag1", 1), ("jump_lag5", 5), ("jump_lag22", 22)):
            d[c] = d["jump"].shift(s).fillna(0.0)
        out.append(d)
    p = data._add_targets(pd.concat(out, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True))
    return p[p["date"] <= pd.Timestamp(end)].reset_index(drop=True)


# ---- независимый эталон ------------------------------------------------------------------------------------------------------------------------------------------
def _win(a: np.ndarray, n: int) -> np.ndarray:
    """Среднее n последних значений, кончающихся текущим (nan, пока окно не полное)."""
    out = np.full(len(a), np.nan)
    out[n - 1:] = np.lib.stride_tricks.sliding_window_view(a, n).mean(axis=1)
    return out


def features(p: pd.DataFrame) -> tuple:
    """(d, w, m, J, ok): окна RV по бумаге кончаются днём t (тайминг d0), J — столбец `jump`; ok — полные окна."""
    d, w, m = (np.full(len(p), np.nan) for _ in range(3))
    for ix in p.groupby("ticker", sort=False).indices.values():
        r = p["rv"].to_numpy(float)[ix]
        d[ix], w[ix], m[ix] = r, _win(r, 5), _win(r, 22)
    return d, w, m, p["jump"].to_numpy(float), np.isfinite(d) & np.isfinite(w) & np.isfinite(m)


def design(p: pd.DataFrame, forma: str, wm: int) -> tuple:
    """Регрессоры ступени: ln — ln d, ln w, ln m (или ln d, ln w + ln m при wm = 1), ln J; lvl / sqrt — d, w, m, J в уровнях / корнях. Возвращает (X, ok)."""
    d, w, m, J, ok = features(p)
    if forma == "ln":
        L = lambda a: np.log(np.maximum(a, EPS))  # noqa: E731
        return np.column_stack(([L(d), L(w) + L(m)] if wm else [L(d), L(w), L(m)]) + [L(J)]), ok
    assert not wm, "общий наклон w + m определён только у ln"
    f = np.sqrt if forma == "sqrt" else (lambda a: a)
    return np.column_stack([f(d), f(w), f(m), f(J)]), ok


def target(forma: str, y: np.ndarray) -> np.ndarray:
    return {"lvl": y, "sqrt": np.sqrt(y), "ln": np.log(y + EPS)}[forma]


def _z(X: np.ndarray, tk: np.ndarray, ts: np.ndarray, svob: str) -> np.ndarray:
    return np.hstack([X, (tk[:, None] == ts[None, :]).astype(float) if svob == "fe" else np.ones((len(X), 1))])


def ols(X, yt, tk, svob) -> tuple:
    """МНК lstsq на масштабированных столбцах: (коэффициенты в исходном масштабе, бумаги, σ̂² = RSS / (n − p), p = столбцы + свободные члены)."""
    ts = np.unique(tk)
    Z = _z(X, tk, ts, svob)
    s = np.abs(Z).max(axis=0)
    b = np.linalg.lstsq(Z / s, yt, rcond=None)[0] / s
    return b, ts, float(((yt - Z @ b) ** 2).sum() / (len(yt) - Z.shape[1]))


def kl1_factor(fr: pd.DataFrame, extra_days: int = 0) -> np.ndarray:
    """c_d перебором по датам: e = ln(y / F) по парам (по всем бумагам кадра) с t⁺ ≤ d (+ extra_days — подложенная утечка); c = exp(var(e, ddof = 1) / 2), закрытых пар < 60 — c = 1."""
    e, tp = np.log(fr["rv"].to_numpy(float) / fr["f"].to_numpy(float)), pd.to_datetime(fr["tp"]).to_numpy("datetime64[ns]")
    date = pd.to_datetime(fr["date"]).to_numpy("datetime64[ns]")
    c = np.ones(len(fr))
    for d in np.unique(date):
        m = tp <= d + np.timedelta64(extra_days, "D")
        if m.sum() >= MIN_PAIRS:
            c[date == d] = np.exp(np.var(e[m], ddof=1) / 2)
    return c


def ref_forecast(p: pd.DataFrame, h: int, years, forma: str, kal: str, svob: str, k: int, wm: int = 0, *, kl_extra_days: int = 0, double_sig: bool = False) -> tuple:
    """Эталонный ряд ступени (date, ticker, rv, tp, f, repl) на годах `years` и след обучения {якорь: (X, ytrain)}. Якорь a = 2017 + k·⌊(y − 2017)/k⌋; обучение — пары с годом даты < a − 1
    и полными окнами; фильтр 1а / 1б — [min, max] цели своего якоря, замена средним. kal: none | sig (F = exp(ŷ + σ̂²/2)) | KL1 (F = c_d · exp(ŷ)). Подложенные ошибки: kl_extra_days, double_sig."""
    X, ok = design(p, forma, wm)
    y, tk, year = p[f"y{h}"].to_numpy(float), p["ticker"].to_numpy(), p["date"].dt.year.to_numpy()
    have, fit, trace, rows = np.isfinite(y), {}, {}, []
    for yy in years:
        a = yy if yy < 2017 else 2017 + k * ((min(yy, 2025) - 2017) // k)
        te = (year == yy) & ok & have
        if not te.any():
            continue
        if a not in fit:
            tr = (year < a - 1) & ok & have
            yt = target(forma, y[tr])
            fit[a], trace[a] = ols(X[tr], yt, tk[tr], svob) + ((yt.min(), yt.max(), yt.mean()),), (X[tr], yt)
        b, ts, s2, (lo, hi, mu) = fit[a]
        zhat = _z(X[te], tk[te], ts, svob) @ b
        if forma == "ln":
            f, repl = np.exp(zhat + (s2 / 2 if kal == "sig" else 0.0)), np.zeros(te.sum(), bool)
        else:
            repl = ~np.isfinite(zhat) | (zhat < lo) | (zhat > hi)
            zhat = np.where(repl, mu, zhat)
            f = zhat if forma == "lvl" else zhat ** 2
        rows.append(pd.DataFrame({"date": p["date"].to_numpy()[te], "ticker": tk[te], "rv": y[te], "tp": p[f"tp{h}"].to_numpy()[te], "f": f, "repl": repl,
                                  "s2x": s2 if double_sig else 0.0}))
    fr = pd.concat(rows, ignore_index=True)
    if kal == "KL1":
        fr["f"] = fr["f"] * kl1_factor(fr, kl_extra_days) * np.exp(fr["s2x"] / 2)
    return fr.drop(columns="s2x"), trace


def guarded(fn) -> object:
    """Результат расчёта ступени или пойманное исключение: падение расчёта одной ступени (подложенная правка) не стирает диагностику остальных."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 — исключение отдаётся тесту ступени и поднимается там
        return e


def got(r) -> object:
    if isinstance(r, Exception):
        raise r
    return r


YEARS = [2017, 2018, 2019]  # годы прогноза синтетики: якоря 2017 и 2019 (k = 2) или 2017, 2018, 2019 (k = 1)


def ref_of(p: pd.DataFrame, h: int, c: Card, **override) -> tuple:
    """Эталон ступени по строке карточки; `override` — поля, которые подменяют (двойники для проверки различимости)."""
    args = {"forma": c.forma, "kal": c.kal, "svob": c.svob, "k": c.k, "wm": c.wm} | override
    return ref_forecast(p, h, YEARS, **args)


def check_design(c: Card, calls: list, trace: dict) -> None:
    """Что расчёт ступени подал в МНК = строка карточки: число якорей (k), столбцы X и цель равны эталону, число параметров = наклоны + скачки + свободные члены + 1 у калибровки."""
    assert len(calls) == len(trace) and len(calls) > 0, (c.n, len(calls), sorted(trace))
    for call, (a, (Xr, yr)) in zip(calls, sorted(trace.items())):
        X = call["X"]
        assert X.shape == Xr.shape and X.shape[1] == (2 if c.wm else 3) + c.skachki, (c.n, a, X.shape, Xr.shape)
        np.testing.assert_allclose(X, Xr, rtol=1e-9, atol=1e-15, err_msg=f"{c.n}, якорь {a}: регрессоры не равны спецификации карточки")
        np.testing.assert_allclose(call["y"], yr, rtol=1e-9, atol=0, err_msg=f"{c.n}, якорь {a}: цель обучения")
        assert call["het"] == c.svob, (c.n, call["het"], c.svob)
        assert X.shape[1] + FitSpy.n_intercepts(call) + (c.kal != "none") == c.param, (c.n, a, X.shape[1], FitSpy.n_intercepts(call), c.kal, c.param)


def check_series(fr: pd.DataFrame, ref: pd.DataFrame, n: str) -> None:
    """Ряд ступени равен эталону карточки до 1e-9 (относительно), факт, t⁺ и флаг замены совпадают."""
    m = align(fr, ref)
    np.testing.assert_allclose(m["f"].to_numpy(), m["f_r"].to_numpy(), rtol=1e-9, atol=0, err_msg=f"ступень {n}: прогноз ≠ эталон по спецификации карточки")
    np.testing.assert_allclose(m["rv"].to_numpy(), m["rv_r"].to_numpy(), rtol=1e-12, atol=0)
    assert (pd.to_datetime(m["tp"]) == pd.to_datetime(m["tp_r"])).all() and (m["repl"].to_numpy() == m["repl_r"].to_numpy()).all()


def gaps(p: pd.DataFrame, h: int, cards: list) -> dict:
    """Различимость: max |F / F' − 1| между эталонами соседних ступеней и между ступенью и её двойниками с одной подложенной правкой (общий наклон w + m, другое k, другой свободный член,
    другая калибровка, КЛ1 с лишним днём, двойная поправка σ̂²/2 + КЛ1). Малое число — тест на этой синтетике подложенную правку не заметит."""
    base = {c.n: ref_of(p, h, c)[0]["f"].to_numpy() for c in cards}
    out = {f"{a.n}|{b.n}": max_rel(base[a.n], base[b.n]) for a, b in zip(cards, cards[1:])}
    for c in cards:
        alt = {"k": {1: 2, 2: 1}[c.k], "svob": {"pool": "fe", "fe": "pool"}[c.svob]}
        if c.forma == "ln":
            alt |= {"wm": 1 - c.wm, "kal": {"none": "sig", "sig": "none", "KL1": "sig"}[c.kal]}
        for key, val in alt.items():
            out[f"{c.n}:{key}={val}"] = max_rel(base[c.n], ref_of(p, h, c, **{key: val})[0]["f"].to_numpy())
        if c.kal == "KL1":  # разница считается на строках 2018+, когда закрытых пар сильно больше 60: порог «60 пар» различимость не создаёт
            late = (ref_of(p, h, c)[0]["date"] >= "2018-01-01").to_numpy()
            for name, ov in (("КЛ1 t⁺ ≤ d+1", {"kl_extra_days": 1}), ("КЛ1 + σ̂²/2", {"double_sig": True})):
                out[f"{c.n}:{name}"] = max_rel(base[c.n][late], ref_of(p, h, c, **ov)[0]["f"].to_numpy()[late])
    return out


def align(mine: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Ряд кода и эталон по ключу (date, ticker); число строк и ключи обязаны совпасть."""
    m = mine.merge(ref, on=["date", "ticker"], suffixes=("", "_r"), validate="one_to_one")
    assert len(m) == len(mine) == len(ref) > 1000, (len(m), len(mine), len(ref))
    return m


def max_rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a / b - 1.0)))


# ---- перехват МНК проекта -----------------------------------------------------------------------------------------------------------------------------------------
class FitSpy:
    """Записывает каждый вызов `t1.fit.fit` (матрица, цель, бумаги, свободный член, модель) — это то, что расчёт ступени реально подал в МНК."""

    def __init__(self, monkeypatch) -> None:
        from models_v2.gl3v.t1 import fit as F  # noqa: PLC0415

        self.calls, orig = [], F.fit

        def wrap(*a, **kw):
            mod = orig(*a, **kw)
            X, yt, tk, het = a[0], a[1], a[2], (a[3] if len(a) > 3 else kw.get("het", "pool"))
            self.calls.append({"X": np.array(X), "y": np.array(yt), "tk": np.array(tk), "het": het, "mod": mod})
            return mod
        monkeypatch.setattr(F, "fit", wrap)

    @staticmethod
    def n_intercepts(call: dict) -> int:
        return len(call["mod"]["t"]) if call["het"] == "fe" else 1
