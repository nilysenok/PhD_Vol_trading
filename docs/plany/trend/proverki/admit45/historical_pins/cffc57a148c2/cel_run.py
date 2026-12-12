"""Т-004, Л19: счёт точки (оба исполнения), счёт круга 1 на разработке, реестр, сохранение и чтение дневных рядов точек."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_strat as S  # noqa: E402

CEL = D.ROOT / "docs" / "plany" / "trend" / "cel"
REESTR = CEL / "reestr.csv"
END = D.LAST["razrabotka"]
WIN = {"full": (D.EVAL_START, END), "h1": (D.EVAL_START, pd.Timestamp("2018-12-31")), "h2": (pd.Timestamp("2019-01-01"), END)}
IND_RU = ("sharpe", "ret", "expo", "tpy", "dd", "wr")
COLS = (["num", "name", "strat", "tf", "params", "sides", "filt", "a", "b"] + list(IND_RU) + ["sharpe_next", "ret_next", "sharpe_h1", "sharpe_h2"]
        + ["lag_sharpe", "lag_ret", "lag_dd", "lag_wr", "mera", "K", "admitted"])


def series_of(mk, pt, cache=None):
    return {t: M.bar_series(b, S.signal(b, pt, cache)) for t, b in mk.bars[pt.tf].items()}


def wides(mk, pt, cache=None):
    ser = series_of(mk, pt, cache)
    return M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")


def eval_wides(wc, wn, kr, strat, win=WIN):
    """Показатели точки по двум исполнениям и окнам win: close (шесть), next (Шарп, доходность), Шарп по половинам, отставания, мера."""
    r = {k: M.rows_of(wc, *v) for k, v in win.items()}
    v = M.indicators(wc, r["full"], kr, D.TICKERS)
    vn = M.indicators(wn, r["full"], kr, D.TICKERS)
    lg = M.lags(strat, v)
    nan = float("nan")
    return {**v, "sharpe_next": vn["sharpe"], "ret_next": vn["ret"], "sharpe_h1": M.sharpe(wc, r["h1"], kr) if "h1" in r else nan,
            "sharpe_h2": M.sharpe(wc, r["h2"], kr) if "h2" in r else nan, **{"lag_" + k: x for k, x in lg.items()}, "mera": max(lg.values())}


def run_point(mk, pt, kr, cache=None):
    wc, wn = wides(mk, pt, cache)
    return eval_wides(wc, wn, kr, pt.strat)


def krug1(mk, kr, log=print):
    """Счёт 300 точек; K по соседям; допуск. Возвращает таблицу в порядке номеров (реестр дописывает вызывающий)."""
    pts = G.krug1()
    cache, rows, t0 = {}, [], time.time()
    for i, pt in enumerate(pts, start=1):
        r = run_point(mk, pt, kr, cache)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf, "params": pt.params, "sides": "LS" if pt.shorts else "L",
                     "filt": pt.filt, "a": pt.a, "b": pt.b, **r})
        if i % 25 == 0:
            log(f"  {i}/{len(pts)}  {time.time() - t0:.0f} с")
    df = pd.DataFrame(rows)
    return add_k(df)


def add_k(df):
    """K и допуск по таблице точек (K — по соседям из сетки; соседи ищутся по имени)."""
    mera = dict(zip(df["name"], df["mera"]))
    pts = G.by_name()
    k = M.k_values(mera, {n: [x.name for x in G.neighbours(pts[n])] for n in df["name"]})
    df = df.assign(K=df["name"].map(k))
    df["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in df.itertuples()]
    return df[COLS]


def best(df, strat, where=None):
    """Лучшая по K допущенная точка стратегии (при равенстве K — проще: меньше условий, затем меньший номер); where — булева маска по df."""
    d = df[(df["strat"] == strat) & df["admitted"]]
    if where is not None:
        d = d[where.loc[d.index]]
    if not len(d):
        return None
    pts = G.by_name()
    d = d.assign(kk=d["K"].round(9), cx=[pts[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])
    return d.iloc[0]


ROLES = ("главный", "контраст (а): дневные", "контраст (б): длинные и короткие, без фильтра")


def role_masks(df):
    return {ROLES[0]: None, ROLES[1]: df["tf"] == "D", ROLES[2]: (df["sides"] == "LS") & (df["filt"] == "f0")}


def named(df):
    """Названные правилом карточки варианты: главный (лучшие по K S3 и S4), контраст (а) — среди дневных, (б) — среди «длинные и короткие, без фильтра».
    Контраст, совпавший с главным, не называется. Значение: {роль: (имя S3, имя S4)}; роль без допущенных точек у S3 или S4 — отсутствует."""
    out = {}
    for role, where in role_masks(df).items():
        b3, b4 = best(df, "S3", where), best(df, "S4", where)
        if b3 is not None and b4 is not None and not (role != ROLES[0] and (b3["name"], b4["name"]) == out.get(ROLES[0])):
            out[role] = (b3["name"], b4["name"])
    return out


def absent_reason(df, role):
    """Почему роли нет в `named`: нет допущенных точек в семействе (числа по S3, S4) либо пара совпала с главным."""
    w = role_masks(df)[role]
    n = [int(((df["strat"] == s) & df["admitted"] & (w if w is not None else True)).sum()) for s in ("S3", "S4")]
    return f"в семействе нет допущенных точек (допущено S3: {n[0]}, S4: {n[1]})" if min(n) == 0 else "пара совпала с главным"


def top_names(df, strat, k=10):
    d = df[(df["strat"] == strat) & df["admitted"]].copy()
    pts = G.by_name()
    d = d.assign(kk=d["K"].round(9), cx=[pts[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])
    return list(d["name"].head(k))


def append_reestr(df, path=REESTR):
    """Только дописывание: имя, уже записанное в реестр, не перезаписывается."""
    path = Path(path)
    if path.exists():
        dup = set(pd.read_csv(path)["name"]) & set(df["name"])
        if dup:
            raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    path.parent.mkdir(parents=True, exist_ok=True)
    df[COLS].to_csv(path, mode="a" if path.exists() else "w", header=not path.exists(), index=False, float_format="%.10g")


LAST_KRUG_FROZEN = 8     # `last_krug=None` — круги 1–8: на этом срезе заморожены документы и тесты кругов 1–8 (Л30: строки круга 9 их не меняют); круг 9 — `last_krug=9`


NA_TOKENS = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NULL", "NaN", "None", "n/a", "nan", "null"]    # пропуски pandas по умолчанию без «NA»


def read_reestr(path=REESTR, last_krug=7):
    """Реестр точек. По умолчанию — круги 1–7 (на этом срезе заморожены документы кругов 1–7, итог CEL_ITOG.md и их тесты: строки кругов 8–9 их не меняют); `last_krug=None` — круги 1–8
    (`LAST_KRUG_FROZEN`; до Л30 — все строки, а их было 1050 — столько и проверяют тесты кругов 1–8); все строки, включая круг 9, — `last_krug=9`."""
    df = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=NA_TOKENS)       # Л48: «NA» — семейство круга 19, а не пропуск
    last_krug = LAST_KRUG_FROZEN if last_krug is None else last_krug
    if "krug" in df:
        df = df[df["krug"].fillna(1) <= last_krug].reset_index(drop=True)
    return df


def read_reestr_all(path=REESTR):
    """Реестр всех кругов: номер последнего круга берётся из файла (константой не ставится)."""
    return read_reestr(path, last_krug=int(pd.read_csv(path, usecols=["krug"])["krug"].max()))


def save_series(path, wc, wn, win=WIN["full"]):
    """Дневной ряд точки (окно win, только дни бумаги): date, ticker, pos, g_close, g_next, cost, entries — parquet."""
    r = M.rows_of(wc, *win)
    parts = []
    for j, t in enumerate(D.TICKERS):
        m = r & wc.M[:, j]
        if m.any():
            parts.append(pd.DataFrame({"date": wc.dates[m].astype("datetime64[ns]"), "ticker": t, "pos": wc.P[m, j], "g_close": wc.G[m, j],
                                       "g_next": wn.G[m, j], "cost": wc.C[m, j], "entries": wc.E[m, j]}))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = pd.concat(parts, ignore_index=True)
    if wc.scale != 1.0:                                                       # круг 3, веса 1/N: масштаб позиции нужен для просадки единичной позиции
        out["scale"] = wc.scale
    out.to_parquet(path, index=False)


def load_series(path):
    """Обратно в пару Wide (close, next) на календаре сохранённых дней."""
    q = pd.read_parquet(path)
    dates = np.array(sorted(q["date"].unique()), dtype="datetime64[D]")
    nd = len(dates)
    P, Gc, Gn, C, E = (np.zeros((nd, M.NT)) for _ in range(5))
    Mk = np.zeros((nd, M.NT), dtype=bool)
    for j, t in enumerate(D.TICKERS):
        g = q[q["ticker"] == t]
        if not len(g):
            continue
        ci = np.searchsorted(dates, g["date"].values.astype("datetime64[D]"))
        P[ci, j], Gc[ci, j], Gn[ci, j], C[ci, j], E[ci, j], Mk[ci, j] = g["pos"], g["g_close"], g["g_next"], g["cost"], g["entries"], True
    sc = float(q["scale"].iloc[0]) if "scale" in q else 1.0
    wc = M.Wide(dates=dates, P=P, G=Gc, C=C, Ct=C, E=E, M=Mk, scale=sc)
    return wc, M.Wide(dates=dates, P=P, G=Gn, C=C, Ct=C, E=E, M=Mk, scale=sc)
