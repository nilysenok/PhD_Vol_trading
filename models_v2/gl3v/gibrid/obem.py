"""Дневной объём основной сессии и состояние «всплеск объёма торгов» (К20, часть В; Z32).

Источник — 10-минутные свечи ISS проекта `PhD_Vol_trading_gl3v/data/iss_check/bars_10m/{T}.parquet` (begin 10:00…18:30, основная сессия [10:00; 18:40) по отчёту отбора; только чтение), 17 бумаг; читаются строки 2015-01-01…2026-02-03 (фильтр по дате — до чтения содержимого).
Дневной объём бумаги — сумма `volume` баров основной сессии дня; торговые дни бумаги — дни с барами. Подстановок нет: день без 22 предыдущих торговых дней бумаги — u не определён, ячейка 0 (Д4).
u_d = ln(объём d / медиана объёма 22 предыдущих торговых дней бумаги; день d в окно не входит). Всплеск: u_d строго выше расширяющегося квантиля 0,90 значений u по всем бумагам и датам до d включительно (линейная интерполяция, как `numpy.quantile`).
Контроль: признак бумаги, циклически сдвинутый на 250 её торговых дат (`np.roll`). Мутации — функции-крючки: `obem_dnya` ((г) — объём дня d + 1), `okno_mediany` ((б) — окно с днём d), `kvantili` ((а) — по всей выборке).
`python3 -m models_v2.gl3v.gibrid.obem` — проверяет условие карточки (охват, sha256, сверка с сохранённым объёмом), пишет `data/regen/gl3v_gibrid/obem/*` и `docs/plany/gibrid/krug_17/USLOVIE_V.csv`, `SDVIG_V.csv`.
"""
from __future__ import annotations

import bisect
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import puti

TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
BARY = puti.UP / "PhD_Vol_trading_gl3v/data/iss_check/bars_10m"
BARY_POLNYE = puti.UP / "PhD_Vol_trading_gl3v/data/iss_check/bars_10m_full"
MATRICA = puti.UP / "PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet"
OUT_D, OUT_T = puti.REPO / "data/regen/gl3v_gibrid/obem", puti.REPO / "docs/plany/gibrid/krug_17"
NACHALO, KONEC = pd.Timestamp("2015-01-01"), pd.Timestamp("2026-02-03")
SESSIYA = (600, 1120)  # минуты от полуночи: begin ∈ [10:00; 18:40)
OKNO, KVANTIL, SDVIG_KONTROL, PODMENA = 22, 0.90, 250, 3.7


def _fajl(t: str, papka=BARY, kolonki=("begin", "volume")) -> pd.DataFrame:
    """Бары бумаги с begin в [NACHALO; KONEC] — фильтр применяется при чтении файла."""
    d = pq.read_table(papka / f"{t}.parquet", columns=list(kolonki), filters=[("begin", ">=", NACHALO), ("begin", "<", KONEC + pd.Timedelta(days=1))]).to_pandas()
    return d.assign(date=d["begin"].dt.normalize(), minuta=d["begin"].dt.hour * 60 + d["begin"].dt.minute)


def dnevnoj_obem() -> pd.DataFrame:
    """ticker, date, vol (сумма объёма баров основной сессии), n_barov; по бумаге и дате."""
    out = []
    for t in TICKERS:
        d = _fajl(t)
        d = d[(d["minuta"] >= SESSIYA[0]) & (d["minuta"] < SESSIYA[1])]
        if not (d["volume"] >= 0).all():
            raise ValueError(f"{t}: объём бара отрицателен или не число")
        out.append(d.groupby("date").agg(vol=("volume", "sum"), n_barov=("volume", "size")).reset_index().assign(ticker=t).astype({"vol": float}))
    return pd.concat(out, ignore_index=True)[["ticker", "date", "vol", "n_barov"]].sort_values(["ticker", "date"]).reset_index(drop=True)


def obem_dnya(v: pd.Series) -> pd.Series:
    """Объём, относимый ко дню d (ряд бумаги по её торговым дням); мутация (г) — объём следующего дня."""
    return v


def okno_mediany(v: pd.Series) -> pd.Series:
    """Медиана объёма 22 предыдущих торговых дней бумаги на день d (d не входит; меньше 22 дней — NaN); мутация (б) — окно включает d."""
    return v.shift(1).rolling(OKNO, min_periods=OKNO).median()


def u_ryad(V: pd.DataFrame) -> pd.DataFrame:
    """ticker, date, vol, u = ln(объём / медиана) по рядам бумаг (V отсортирован по бумаге и дате); пустой объём или медиана ≤ 0 — NaN."""
    out = []
    for t, g in V.groupby("ticker", sort=True):
        v = g["vol"].reset_index(drop=True).astype(float)
        x, med = obem_dnya(v), okno_mediany(v)
        ok = (x > 0) & (med > 0)
        out.append(g.assign(u=np.where(ok, np.log(np.where(ok, x, 1.0) / np.where(ok, med, 1.0)), np.nan)))
    return pd.concat(out, ignore_index=True)


def kvantil_otsortirovannogo(a: list, p: float = KVANTIL) -> float:
    """Квантиль p отсортированного списка (линейная интерполяция по позиции p·(n − 1), как `numpy.quantile`)."""
    pos = p * (len(a) - 1)
    lo = int(np.floor(pos))
    return a[lo] + (pos - lo) * (a[min(lo + 1, len(a) - 1)] - a[lo])


def kvantili(U: pd.DataFrame, p: float = KVANTIL) -> pd.Series:
    """Квантиль p значений u по всем бумагам и датам до d включительно — на каждую дату d (индекс — даты); значений ещё нет — NaN."""
    pul, q = [], {}
    for d, g in U.groupby("date", sort=True):
        for x in g["u"].to_numpy(float):
            if np.isfinite(x):
                bisect.insort(pul, float(x))
        q[d] = kvantil_otsortirovannogo(pul, p) if pul else np.nan
    return pd.Series(q)


def priznak(V: pd.DataFrame) -> pd.DataFrame:
    """ticker, date, vol, u, q, vsplesk (1 — u > q), vsplesk_k (контроль: признак бумаги сдвинут на 250 её дат циклически); u или q не определены — 0."""
    U = u_ryad(V)
    U["q"] = U["date"].map(kvantili(U))
    U["vsplesk"] = (U["u"] > U["q"]).astype(int)
    U["vsplesk_k"] = U.groupby("ticker")["vsplesk"].transform(lambda s: np.roll(s.to_numpy(), SDVIG_KONTROL))
    return U


def podmenit_posle(V: pd.DataFrame, d, k: float = PODMENA) -> pd.DataFrame:
    """Копия объёма: все значения с датой > d умножены на k (проверка «u на d не использует данных позже d»)."""
    W = V.copy()
    W.loc[W["date"] > pd.Timestamp(d), "vol"] *= k
    return W


def sdvig_utechka(V: pd.DataFrame, daty) -> float:
    """Макс. |Δ| u, q и признака на строках date ≤ d при подмене объёма после d (по каждой дате из `daty`); должно быть 0. Контроль (`vsplesk_k`) циклический и зависит от длины ряда — не сравнивается."""
    a, m = priznak(V), 0.0
    for d in daty:
        b, ok = priznak(podmenit_posle(V, d)), (a["date"] <= pd.Timestamp(d)).to_numpy()
        for c in ("u", "q", "vsplesk"):
            x, y = a[c].to_numpy(float)[ok], b[c].to_numpy(float)[ok]
            m = max(m, float(np.max(np.where(np.isnan(x) & np.isnan(y), 0.0, np.nan_to_num(np.abs(x - y), nan=np.inf)))))
    return m


def _stolbec_matricy(kolonki) -> pd.DataFrame:
    return pq.read_table(MATRICA, columns=list(kolonki), filters=[("date", ">=", NACHALO), ("date", "<=", KONEC)]).to_pandas()


def uslovie(V: pd.DataFrame) -> pd.DataFrame:
    """Условие карточки по бумагам: охват и доля строк панели (matrica_234_period2, 2015…03.02.2026), для которых есть объём основной сессии; sha256 файла; короткие дни (< 40 баров)."""
    M = _stolbec_matricy(["ticker", "date"])
    rows = []
    for t in TICKERS:
        v, m = V[V["ticker"] == t], M[M["ticker"] == t]
        rows.append(dict(ticker=t, data_s=str(v["date"].min().date()), data_po=str(v["date"].max().date()), dnej=len(v), dnej_obem_nol=int((v["vol"] <= 0).sum()), strok_paneli=len(m),
                         strok_s_obemom=int(m.merge(v[v["vol"] > 0][["date"]], on="date")["date"].size), dnej_menee_40_barov=int((v["n_barov"] < 40).sum()), baro_min=int(v["n_barov"].min()), sha256=puti.sha256(BARY / f"{t}.parquet")))
    return pd.DataFrame(rows)


def sverka_hranimogo(V: pd.DataFrame) -> pd.DataFrame:
    """Сверка с объёмом `volume` хранимых признаков (из которых считалась RV): сумма volume баров [09:50; 18:50) полного файла свечей против хранимой — доля тикер-дней с совпадением до 1e-9, по годам (до 21.06.2020 — окно хранимых признаков; после — в хранимых есть вечерняя сессия), и доля объёма основной сессии [10:00; 18:40) в хранимом."""
    M = _stolbec_matricy(["ticker", "date", "volume"])
    W = []
    for t in TICKERS:
        d = _fajl(t, BARY_POLNYE)
        d = d[(d["minuta"] >= 590) & (d["minuta"] < 1130)]
        W.append(d.groupby("date")["volume"].sum().rename("vol_okno").reset_index().assign(ticker=t))
    x = M.merge(pd.concat(W), on=["ticker", "date"], how="left").merge(V[["ticker", "date", "vol"]], on=["ticker", "date"], how="left")
    x["god"] = x["date"].dt.year
    g = x.groupby("god").apply(lambda z: pd.Series(dict(tikerdnej=len(z), sovpalo_okno_0950_1850=float((np.abs(z["vol_okno"] / z["volume"] - 1) < 1e-9).mean()), mediana_osn_k_hranimomu=float((z["vol"] / z["volume"]).median()))))
    return g.reset_index()


def sdvig_korrelyacii(U: pd.DataFrame) -> pd.DataFrame:
    """Д1: корреляция u_d с ln RV дня d + s бумаги (RV — хранимые признаки), s = −2…+1 (ряд бумаги по торговым дням); последний известный день — s = 0."""
    M = _stolbec_matricy(["ticker", "date", "rv"]).sort_values(["ticker", "date"])
    M["ln"] = np.log(M["rv"].where(M["rv"] > 0))
    x = U[["ticker", "date", "u"]].merge(M[["ticker", "date", "ln"]], on=["ticker", "date"], how="left").sort_values(["ticker", "date"])
    rows = []
    for s in (-2, -1, 0, 1):
        y = x.groupby("ticker")["ln"].shift(-s)
        ok = x["u"].notna() & y.notna()
        rows.append(dict(sdvig=s, n=int(ok.sum()), korrelyaciya=float(np.corrcoef(x["u"][ok], y[ok])[0, 1])))
    r = pd.DataFrame(rows)
    return r.assign(maksimum=r["korrelyaciya"].abs() == r["korrelyaciya"].abs().max())


def main(argv: list) -> int:
    OUT_D.mkdir(parents=True, exist_ok=True)
    OUT_T.mkdir(parents=True, exist_ok=True)
    V = dnevnoj_obem()
    u = uslovie(V)
    ok = bool((u["strok_paneli"] == u["strok_s_obemom"]).all() and (u["dnej_obem_nol"] == 0).all() and len(u) == len(TICKERS))
    print(u.drop(columns="sha256").to_string(index=False))
    print("УСЛОВИЕ КАРТОЧКИ:", "ВЫПОЛНЕНО" if ok else "НЕ ВЫПОЛНЕНО")
    P = priznak(V)
    s = sdvig_korrelyacii(P)
    print(s.to_string(index=False))
    print("подмена объёма после d, макс. |Δ|:", sdvig_utechka(V, ["2019-09-13", "2022-01-24", "2025-04-15"]))
    if argv[1:] == ["--zapis"]:
        V.to_parquet(OUT_D / "OBEM_DNEVNOJ.parquet", index=False)
        P.to_parquet(OUT_D / "PRIZNAK_OB.parquet", index=False)
        u.to_csv(OUT_T / "USLOVIE_V.csv", index=False)
        sverka_hranimogo(V).to_csv(OUT_T / "SVERKA_OBEM_V.csv", index=False)
        s.to_csv(OUT_T / "SDVIG_V.csv", index=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
