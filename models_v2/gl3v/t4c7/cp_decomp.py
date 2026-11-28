"""Цикл 7 гибрида, K7-5b: разложение RV сессии бумаги на рыночную c, собственную p и непокрытую u (C7_CARD_h5 разд. 3; REK1 5.5).

f_k — PC1 остальных 16 бумаг (`cp_load.factor`, нагрузки по 120 сессиям < s); β — МНК r_i на f по тем же барам.
c = Σ_k (β f_k)², p = Σ_k (r_k − β f_k)² по покрытым барам (фактор определён и ≥ 10 покрытых);
u = Σ r² по непокрытым барам + 2Σ β f_k(r_k − β f_k) (перекрёстный член) + (RV_О − Σ r² основной сессии: ночь, вечерние бары).
u считается напрямую, а не как остаток: тождество c + p + u = RV_О (шкала О, raw ln²) — проверяемое (Г5.1).
Сессия бумаги с < 42 барами или без фактора/покрытия — строка NaN, ok = False (в стандартизованной шкале NaN → 0, Д4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c7 import cp_load as L

MIN_COV, WIN_SHARE, MIN_OTH, S_CLIP = 10, 22, 12, (0.01, 0.99)


def parts(r: np.ndarray, f: np.ndarray, beta: float, rvo: float) -> dict:
    """r, f (53,) -> c, p, u, n_cov. NaN в f — бар не покрыт."""
    ok = np.isfinite(r)
    cov = ok & np.isfinite(f)
    fit = beta * f[cov]
    e = r[cov] - fit
    c, p, cross = float(np.sum(fit * fit)), float(np.sum(e * e)), float(2 * np.sum(fit * e))
    unc = float(np.square(r[ok & ~cov]).sum())
    night = float(rvo - np.square(r[ok]).sum())
    return dict(c=c, p=p, u=unc + cross + night, n_cov=int(cov.sum()))


def session_row(pn: L.Panel, s: int, i: int, fc: dict | None = None) -> dict:
    """Строка (бумага i, сессия s)."""
    nan = dict(c=np.nan, p=np.nan, u=np.nan, n_cov=0, ok=False)
    n_oth = int((pn.nb[s, pn.others(i)] >= L.MIN_BARS).sum())
    row = dict(date=pn.dates[s], ticker=pn.tickers[i], rv=pn.rvo[s, i], n_bars=int(pn.nb[s, i]), n_oth=n_oth)
    if pn.nb[s, i] < L.MIN_BARS or not np.isfinite(pn.rvo[s, i]):
        return {**row, **nan}
    fc = L.factor(pn, s, i) if fc is None else fc
    if fc is None:
        return {**row, **nan}
    q = parts(pn.R[s, :, i], L.day_factor(pn, s, fc), fc["beta"], pn.rvo[s, i])
    if q["n_cov"] < MIN_COV:
        return {**row, **nan}
    return {**row, **q, "ok": True}


def decompose(pn: L.Panel, tickers=None, sessions=None) -> pd.DataFrame:
    """Таблица (дата × бумага): rv, c, p, u, n_cov, n_oth, ok, ident_err = c + p + u − rv (абсолютная и относительная)."""
    idx = range(len(pn.tickers)) if tickers is None else [pn.tickers.index(t) for t in tickers]
    ss = range(len(pn.dates)) if sessions is None else sessions
    df = pd.DataFrame([session_row(pn, s, i) for i in idx for s in ss])
    df["ident_err"] = df["c"] + df["p"] + df["u"] - df["rv"]
    df["ident_rel"] = df["ident_err"].abs() / df["rv"]
    return df


def shares(df: pd.DataFrame, win: int = WIN_SHARE) -> pd.DataFrame:
    """Для каждой бумаги по 22 строкам календаря d − 21…d (включая d, не позже): c̄, p̄, ŝ_c = Σc/Σ(c + p), обрезка [0,01; 0,99].

    Окно строгое: все 22 строки ok, иначе NaN. Окно кончается днём d — будущее не входит.
    """
    out = []
    for _, g in df.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        c, p = g["c"].where(g["ok"]), g["p"].where(g["ok"])
        sc, sp = c.rolling(win, min_periods=win).sum(), p.rolling(win, min_periods=win).sum()
        out.append(g.assign(c_bar=sc / win, p_bar=sp / win, s_c=(sc / (sc + sp)).clip(*S_CLIP)))
    return pd.concat(out).sort_index()


def gate51(df: pd.DataFrame) -> dict:
    """Г5.1: максимальное отклонение тождества и доля дней, где у фактора < 12 других бумаг с полным днём."""
    ok = df[df["ok"]]
    return dict(n_rows=len(df), n_ok=len(ok), share_ok=len(ok) / max(len(df), 1), max_abs=float(ok["ident_err"].abs().max()),
                max_rel=float(ok["ident_rel"].max()), share_few=float((df["n_oth"] < MIN_OTH)[df["n_bars"] >= L.MIN_BARS].mean()))


def main(scope: str = "dev") -> None:
    """Г5.1 на панели scope: печать тождества, доли неполного фактора, средних долей; таблица — новым файлом `C7_cp_parts_<scope>.parquet`."""
    pn = L.load(scope)
    df = shares(decompose(pn))
    g = gate51(df)
    print("Г5.1", scope, {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in g.items()}, "дат", len(pn.dates))
    print(mean_shares(df).round(4).to_string())
    out = L.OUT.with_name(f"C7_cp_parts_{scope}.parquet")
    if not out.exists():
        df.to_parquet(out, index=False)


def mean_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Средние доли c/RV, p/RV, u/RV по бумагам (ok-дни); средняя доля — среднее долей по дням."""
    ok = df[df["ok"]].assign(fc=lambda x: x.c / x.rv, fp=lambda x: x.p / x.rv, fu=lambda x: x.u / x.rv)
    return ok.groupby("ticker")[["fc", "fp", "fu"]].mean().join(ok.groupby("ticker").size().rename("n"))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
