"""Т-004, Л20: отбор бумаг (семейство E) и составная точка G. Только прошлое: отбор месяца делается в первую сессию месяца по данным ДО предыдущей сессии включительно
(`_i_before` — последний день строго раньше первой сессии месяца); бары месяца отбор не видят.

E1: N бумаг с наибольшей доходностью за 126 сессий (дневные закрытия); остальные в месяце вне рынка. Веса 1/17 либо 1/N (k = 17/N на бумагу, сумма весов ≤ 1).
E2: бумага торгуется в месяце, если сумма дневных доходностей стратегии по ней после комиссии за последние W сессий (до предыдущей сессии) больше нуля;
    если истории меньше W (2014 — начало данных) — окно усекается до имеющейся.
G: на каждую бумагу — точка «только длинные» круга 1 с наименьшей мерой бумаги (четыре показателя по ряду одной бумаги) на окне разработки; выбор сохраняется в
   `cel/g_vybor.json`; на воротах ничего не выбирается — параметры берутся из файла.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_strat as S  # noqa: E402

TOP_WIN = 126


def _i_before(days, day):
    """Индекс последнего дня строго раньше `day` (−1, если нет)."""
    return int(np.searchsorted(days, day, side="left")) - 1


def month_key(days):
    return np.asarray(days).astype("datetime64[M]").astype(np.int64)


def first_sessions(cal):
    """{ключ месяца: первая сессия месяца} по календарю дней (объединение дней бумаг)."""
    k = month_key(cal)
    first = np.r_[True, k[1:] != k[:-1]]
    return dict(zip(k[first], cal[first]))


def top_select(mk, n, win=TOP_WIN):
    """{месяц: булев вектор 17} — n бумаг с наибольшей доходностью за win сессий по закрытиям до предыдущей сессии (ниже win+1 закрытий бумага не участвует)."""
    out = {}
    for key, f in first_sessions(mk.cal["D"]).items():
        r = np.full(M.NT, -np.inf)
        for j, t in enumerate(D.TICKERS):
            b = mk.bars["D"].get(t)
            if b is None:
                continue
            i = _i_before(b.days, f)
            if i >= win:
                r[j] = np.log(b.c[i] / b.c[i - win])
        order = np.argsort(-r, kind="stable")[:n]
        sel = np.zeros(M.NT, bool)
        sel[order[np.isfinite(r[order])]] = True
        out[key] = sel
    return out


def prof_select(mk, nets, w):
    """{месяц: булев вектор 17}: сумма дневных net-доходностей стратегии (nets[бумага] = (дни, net)) за последние w сессий до предыдущей > 0."""
    out = {}
    for key, f in first_sessions(mk.cal["D"]).items():
        sel = np.zeros(M.NT, bool)
        for j, t in enumerate(D.TICKERS):
            if t in nets:
                days, net = nets[t]
                i = _i_before(days, f)
                sel[j] = i >= 0 and float(net[max(0, i - w + 1):i + 1].sum()) > 0.0
        out[key] = sel
    return out


def bar_mask(b, sel, j):
    """Булева маска баров бумаги j: бумага отобрана в месяце бара (месяц без отбора — не отобрана)."""
    k = month_key(b.day)
    u, inv = np.unique(k, return_inverse=True)
    return np.array([bool(sel[x][j]) if x in sel else False for x in u])[inv]


# ───────────── G: составная точка ─────────────
def long_points(strat):
    """Точки круга 1 «только длинные» стратегии: S3 — 78, S4 — 72."""
    return [p for p in G.points(strat) if not p.shorts]


def ticker_mera(strat, st):
    """Мера бумаги по четырём показателям (как у портфеля): st — строка `M.ticker_rows`."""
    v = {"sharpe": st["sharpe_trading"], "ret": st["ann_ret_pct"], "dd": -st["max_dd_pct"], "wr": st["win_rate"]}
    return max(M.lags(strat, v).values())


DEV_END = D.LAST["razrabotka"]


def select_g(mk, strat, rows_fn, cache=None):
    """Выбор по бумагам: {бумага: имя точки} с наименьшей мерой бумаги на окне `rows_fn(wide)` (булев вектор дней); дни позже DEV_END (30.12.2021) в выбор не входят
    никогда — охрана внутри функции."""
    best = {}
    for pt in long_points(strat):
        ser = {t: M.bar_series(b, S.signal(b, pt, cache)) for t, b in mk.bars[pt.tf].items()}
        w = M.to_wide(mk, pt.tf, ser, "close")
        rows = rows_fn(w) & (w.dates <= np.datetime64(DEV_END, "D"))
        tr = M.ticker_rows(w, rows, D.TICKERS)
        for r in tr.itertuples():
            m = ticker_mera(strat, {"sharpe_trading": r.sharpe_trading, "ann_ret_pct": r.ann_ret_pct, "max_dd_pct": r.max_dd_pct, "win_rate": r.win_rate})
            key = (round(m, 9), pt.complexity())
            if r.ticker not in best or key < best[r.ticker][0]:
                best[r.ticker] = (key, pt.name)
    return {t: v[1] for t, v in best.items()}


def wides_g(mk, strat, choice):
    """Составной ряд: каждая бумага — по своей точке из `choice`; календарь — объединение дней нужных таймфреймов."""
    pts = G.by_name()
    ser, cal = {}, []
    for t, name in choice.items():
        pt = pts[name]
        b = mk.bars[pt.tf][t]
        ser[t] = (pt.tf, M.bar_series(b, S.signal(b, pt)))
        cal.append(b.days)
    cal = np.unique(np.concatenate(cal))
    out = []
    for ex in ("close", "next"):
        P, Gm, C, E = (np.zeros((len(cal), M.NT)) for _ in range(4))
        Mk = np.zeros((len(cal), M.NT), bool)
        for j, t in enumerate(D.TICKERS):
            if t not in ser:
                continue
            tf, sr = ser[t]
            ci = np.searchsorted(cal, mk.bars[tf][t].days)
            P[ci, j], Gm[ci, j], C[ci, j], E[ci, j], Mk[ci, j] = sr["pos"], sr["g_" + ex], sr["cost"], sr["entries"], True
        out.append(M.Wide(dates=cal, P=P, G=Gm, C=C, Ct=C, E=E, M=Mk))
    return out[0], out[1]


GFILE = Path(__file__).resolve().parents[2] / "docs" / "plany" / "trend" / "cel" / "g_vybor.json"


def save_g(path, choice_by_strat, info):
    Path(path).write_text(json.dumps({"выбор": choice_by_strat, **info}, ensure_ascii=False, indent=1), encoding="utf-8")


def load_g(path=GFILE):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"отказ: нет файла выбора G {p} (его делает `cel.py --run krug2` на разработке)")
    return json.loads(p.read_text(encoding="utf-8"))["выбор"]
