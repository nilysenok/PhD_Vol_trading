"""Р8-K1, инвентарь дивидендных данных репозитория (без QLIKE).

  python3 -W ignore docs/otchety/gl3v/T4/K1/diag/inv.py [--write]

Печатает и (--write) пишет `../INV_TICK.csv` (бумага × год 2015–2025), `../INV_EVENTS_DEV.csv` (события dev со сверкой по цене),
`../INV_UNMATCHED_DEV.csv` (крупнейшие отрицательные ночные разрывы dev без события свода), `../INV.json` (итоги).
Источники: свод Д8 (`div_sverka_svod.csv`), файлы сверки (через `scripts/div_svod.chitat`), исходные таблицы dohod 2015–2016 и
2017–2021, `data/events.csv` (div_last_cum), `data/corporate_actions.csv`. Цены — бары M10 dev.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import k1lib as K
from scripts import div_svod as DS

YEARS = range(2015, 2026)


def source_table() -> pd.DataFrame:
    """Строки сверки (круг 2 перекрывает круг 1) с отсечкой чтения; ключ (ticker, record_date, dps)."""
    rows = [r for r in DS.chitat() if r["record_date"] and pd.Timestamp(r["record_date"]) < K.SVOD_READ_END]
    s = pd.DataFrame(rows)
    s["record_date"] = pd.to_datetime(s["record_date"])
    s["dps"] = pd.to_numeric(s["dps_rub"], errors="coerce")
    s["ann1"] = pd.to_datetime(s["announce_date"].replace("", np.nan), errors="coerce")
    s["ann2"] = pd.to_datetime(s["announce_date_2"].replace("", np.nan), errors="coerce")
    return s


def by_ticker_year(sv: pd.DataFrame, us: pd.DataFrame) -> pd.DataFrame:
    sv = sv.assign(year=sv["record_date"].dt.year)
    us = us.assign(year=us["record_date"].dt.year)
    rows = []
    for t in K.D.TICKERS:
        for y in YEARS:
            a = sv[(sv["ticker"] == t) & (sv["year"] == y)]
            u = us[(us["ticker"] == t) & (us["year"] == y)]
            rows.append(dict(ticker=t, year=y, svod=len(a), usable=len(u), korr0=int((a["godna_korr"] == 0).sum()),
                             no_ann=int(a["announce_pit"].isna().sum()), reasons=";".join(sorted(set(a.loc[a["godna_korr"] == 0, "prichina"].fillna("").astype(str))))))
    return pd.DataFrame(rows)


def raw_missing(us: pd.DataFrame) -> pd.DataFrame:
    """Строки исходных таблиц dohod 2015–2016 и 2017–2021 (dps > 0), которых нет среди годных событий (ключ бумага + реестр)."""
    out = []
    for f in ("2026-10-28_dividendy_2015_2016.csv", "2026-10-27_dividendy_2017_2021.csv"):
        r = pd.read_csv(K.ROOT / "docs/issledovaniya" / f, parse_dates=["record_date"])
        r = r[r["dps_rub"] > 0]
        key = set(zip(us["ticker"], us["record_date"]))
        miss = r[[(a, b) not in key for a, b in zip(r["ticker"], r["record_date"])]]
        out.append(miss.assign(src=f)[["ticker", "record_date", "dps_rub", "src"]])
    return pd.concat(out, ignore_index=True)


def events_dev_checked() -> pd.DataFrame:
    """События dev с датой гэпа: лаг объявления в сессиях, g = ln(1 − DPS/P), ночной разрыв на дату гэпа и соседних (±1)."""
    ev = K.events_dev()
    cal = K.calendar()
    on = K.overnight().set_index(["ticker", "date"])
    cl = K.closes().set_index(["ticker", "date"])["close"]
    rows = []
    for r in ev.itertuples(index=False):
        j = int(np.searchsorted(cal, np.datetime64(r.gap)))
        ia = int(np.searchsorted(cal, np.datetime64(r.announce_pit), side="left"))
        prev = pd.Timestamp(cal[j - 1])
        p = cl.get((r.ticker, prev), np.nan)
        g = np.log1p(-r.dps / p) if np.isfinite(p) and r.dps < p else np.nan
        x = {k: on["r_on"].get((r.ticker, pd.Timestamp(cal[j + k])), np.nan) if 0 <= j + k < len(cal) else np.nan for k in (-1, 0, 1)}
        rows.append(dict(ticker=r.ticker, record_date=r.record_date.date(), gap=r.gap.date(), announce_pit=r.announce_pit.date(), dps=r.dps,
                         lag_sessions=j - ia, p_prev=p, g=g, r_on_m1=x[-1], r_on_0=x[0], r_on_p1=x[1]))
    d = pd.DataFrame(rows)
    d["ratio_on_g"] = d["r_on_0"] / d["g"]
    d["best_shift"] = d[["r_on_m1", "r_on_0", "r_on_p1"]].apply(lambda s: int(np.nanargmin(s.to_numpy(float))) - 1 if s.notna().any() else np.nan, axis=1)
    return d


def unmatched(evd: pd.DataFrame) -> pd.DataFrame:
    """Отрицательные ночные разрывы dev ≤ −3 % без события свода в ±1 сессию; по бумаге — до 5 крупнейших."""
    on = K.overnight()
    on = on[(on["date"] >= "2017-01-01") & (on["date"] <= K.DEV_END)]
    cal = K.calendar()
    near = set()
    for r in evd.itertuples(index=False):
        j = int(np.searchsorted(cal, np.datetime64(pd.Timestamp(r.gap))))
        for k in (-1, 0, 1):
            if 0 <= j + k < len(cal):
                near.add((r.ticker, pd.Timestamp(cal[j + k])))
    m = on[[(a, b) not in near for a, b in zip(on["ticker"], on["date"])] & (on["r_on"] <= -0.03)]
    return m.sort_values("r_on").groupby("ticker").head(5).sort_values(["ticker", "r_on"]).reset_index(drop=True)


def main(a: list) -> None:
    if any(x != "--write" for x in a):
        raise SystemExit(__doc__)
    sv, us = K.svod_all(), K.events_usable()
    src = source_table()
    tab = by_ticker_year(sv, us)
    miss = raw_missing(us)
    evd = events_dev_checked()
    un = unmatched(evd)
    # качество источников годных строк: тип второго источника, совпадение дат объявления
    key = src.drop_duplicates(["ticker", "record_date", "dps"], keep="last")
    j = us.merge(key[["ticker", "record_date", "dps", "tip_istochnika", "verified", "ann1", "ann2"]], on=["ticker", "record_date", "dps"], how="left")
    j["period"] = np.where(j["record_date"] <= K.DEV_END, "dev", "2022+")
    q = j.groupby("period").agg(n=("ticker", "size"), pervichnoe=("tip_istochnika", lambda s: int((s == "pervichnoe").sum())),
                                vtoroy=("tip_istochnika", lambda s: int((s == "vtoroy").sum())), tip_net=("tip_istochnika", lambda s: int(s.isna().sum())),
                                ann_two=("ann2", lambda s: int(s.notna().sum())),
                                ann_equal=("ann1", lambda s: int((s == j.loc[s.index, "ann2"]).sum())))
    j = j.merge(key[["ticker", "record_date", "dps", "source2_url"]], on=["ticker", "record_date", "dps"], how="left")
    hosts = j["source2_url"].fillna("").map(lambda s: {h.split("/")[0].removeprefix("www.") for h in s.replace(";", " ").replace("|", " ").replace("https://", " ").replace("http://", " ").split() if "." in h})
    j["only_aggr"] = [bool(hs) and hs <= DS.AGREGATORY for hs in hosts]
    j["src2_klass"] = np.where(j["tip_istochnika"].fillna("").str.startswith("pervichnoe") | j["tip_istochnika"].fillna("").str.contains("emitent"), "первичный",
                               np.where(j["only_aggr"], "только агрегаторы", "неагрегатор"))
    src2 = {p: {str(k): int(v) for k, v in g["src2_klass"].value_counts().items()} for p, g in j.groupby("period")}
    j.assign(record_date=j["record_date"].dt.date)[["ticker", "record_date", "dps", "period", "tip_istochnika", "verified", "src2_klass", "source2_url"]].to_csv(K.OUT / "INV_SOURCES.csv", index=False) if a else None
    tips = {p: {str(k): int(v) for k, v in g["tip_istochnika"].fillna("нет").value_counts().items()} for p, g in j.groupby("period")}
    ver = {p: {str(k): int(v) for k, v in g["verified"].fillna("нет").value_counts().items()} for p, g in j.groupby("period")}
    ev_cnt = pd.read_csv(K.ROOT / "data/events.csv")
    res = dict(
        svod_rows=int(len(sv)), usable=int(len(us)), usable_dev_record=int((us["record_date"] <= K.DEV_END).sum()),
        usable_2015_2016=int(((us["record_date"] >= "2015-01-01") & (us["record_date"] <= "2016-12-31")).sum()),
        usable_2017_2021=int(((us["record_date"] >= "2017-01-01") & (us["record_date"] <= K.DEV_END)).sum()),
        usable_2022_2025=int(((us["record_date"] >= "2022-01-01") & (us["record_date"] <= "2025-12-31")).sum()),
        events_dev_gap=int(len(evd)), raw_missing=miss.assign(record_date=miss["record_date"].dt.date.astype(str)).to_dict("records"),
        quality=q.reset_index().to_dict("records"), tip_istochnika=tips, verified=ver, src2_klass=src2,
        lag_sessions=dict(min=int(evd["lag_sessions"].min()), p10=float(evd["lag_sessions"].quantile(0.1)), median=float(evd["lag_sessions"].median()),
                          lt5=int((evd["lag_sessions"] < 5).sum()), lt22=int((evd["lag_sessions"] < 22).sum())),
        price_check=dict(n=int(evd["g"].notna().sum()), ratio_median=float(evd["ratio_on_g"].median()),
                         ratio_q10=float(evd["ratio_on_g"].quantile(0.1)), ratio_q90=float(evd["ratio_on_g"].quantile(0.9)),
                         best_shift_counts={str(k): int(v) for k, v in evd["best_shift"].value_counts().sort_index().items()},
                         ratio_lt_03=int((evd["ratio_on_g"] < 0.3).sum()), ratio_gt_2=int((evd["ratio_on_g"] > 2).sum())),
        unmatched_n=int(len(un)), events_csv_div=int(ev_cnt["tip"].astype(str).str.contains("div").sum()),
    )
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(tab.pivot(index="ticker", columns="year", values="usable").to_string())
    print(evd.sort_values("ratio_on_g").head(12).to_string())
    print(un.to_string())
    if a:
        tab.to_csv(K.OUT / "INV_TICK.csv", index=False)
        evd.to_csv(K.OUT / "INV_EVENTS_DEV.csv", index=False, float_format="%.6g")
        un.to_csv(K.OUT / "INV_UNMATCHED_DEV.csv", index=False, float_format="%.6g")
        (K.OUT / "INV.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
