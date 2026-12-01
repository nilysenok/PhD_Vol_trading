"""Р8c-CAL: инвентарь календарных событий репозитория (кроме дивидендов) → `INV_CAL.csv`, `INV_SAT_SHORT.csv`, `INV_CAL.json`; stdout.

Только чтение `data/calendar/*.csv`, `data/events.csv`, `data/corporate_actions.csv`, баров dev (< 2022). Даты >= 2026-03-02 отбрасываются при чтении.
Для каждого источника: что, строк (≤ 2026-03-01), по годам 2015–2025, бумаг из 17, поле PIT и медианный лаг «известно → событие» (будних дней),
строк dev h1 с t⁺ = событие (из `MECH_CAL.csv`, механизм в столбце `mech`). Отсутствующие источники — строками `есть = нет`.
Запуск: OMP_NUM_THREADS=2 CAL_CACHE=<каталог> python3 -W ignore docs/otchety/gl3v/T4/CAL/diag/inv.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import callib as C  # noqa: E402
import mechs as MX  # noqa: E402

YEARS = range(2015, 2026)


def lag_bd(known, date) -> float:
    k = pd.to_datetime(known).to_numpy("datetime64[D]")
    d = pd.to_datetime(date).to_numpy("datetime64[D]")
    ok = ~(np.isnat(k) | np.isnat(d))
    return float(np.median(np.busday_count(k[ok], d[ok]))) if ok.any() else float("nan")


def row(src, kind, what, dates, tickers=None, pit="", known=None, mech="", note=""):
    d = pd.to_datetime(pd.Series(dates)).dropna()
    d = d[d < C.READ_END]
    by = d.dt.year.value_counts()
    r = dict(source=src, kind=kind, what=what, est="да" if len(d) else "нет", n_rows=int(len(d)),
             first=str(d.min().date()) if len(d) else "", last=str(d.max().date()) if len(d) else "",
             **{f"y{y}": int(by.get(y, 0)) for y in YEARS},
             tickers_of_17=(int(len(set(tickers) & set(C.D.TICKERS))) if tickers is not None else (17 if len(d) else 0)),
             pit=pit, pit_lag_bd_median=(lag_bd(known, dates) if known is not None else float("nan")), mech=mech, note=note)
    r["coverage"] = f"{r['first']}…{r['last']}, бумаг {r['tickers_of_17']}/17" if len(d) else "нет данных"
    return r


def main():
    rows = []
    ex = C.exchange_days()
    ses = pd.to_datetime(C.sessions())
    rows.append(row("data/calendar/torgovye_dni_moex.csv", "календарь", "торговые дни фондового рынка MOEX", ex, pit="нет поля; умолчание — календарь года известен на d (как HG1 C9, gap_date K1)", mech="BRK2, BRK4, PRE, SAT",
                    note=f"dev: дней календаря {int(((ex >= '2017-01-01') & (ex <= '2021-12-31')).sum())}, сессий панели {int(((ses >= '2017-01-01') & (ses <= '2021-12-31')).sum())}, "
                         f"в панели не в календаре {len(set(ses) - set(ex))}, в календаре не в панели (2017–2021) {len(set(ex[(ex >= '2017-01-03') & (ex <= '2021-12-30')]) - set(ses))}"))
    sat = ses[ses.weekday == 5]
    rows.append(row("сессии панели (data.load)", "расписание", "рабочие субботы (сессия в субботу)", sat, pit="умолчание — известны на d (постановление о переносе выходных)", mech="SAT", note="даты: " + " ".join(str(x.date()) for x in sat)))
    k = MX.brk_days(ses.to_numpy("datetime64[ns]"))
    rows.append(row("сессии панели", "расписание", "перерыв ≥ 4 календарных дней перед сессией", ses[k >= 4], pit="как календарь", mech="BRK4 (BRK4NY, BRK4O)"))
    rows.append(row("сессии панели", "расписание", "перерыв 2 календарных дня перед сессией", ses[k == 2], pit="как календарь", mech="BRK2"))
    db = C.day_bars()
    db["date"] = pd.to_datetime(db["date"])
    med = db.groupby("date")["n_main"].median()
    short = med[(med < 50) & med.index.isin(ses)]
    rows.append(row("бары M10 dev (bars_10m_full)", "расписание", "сокращённая основная сессия (медиана баров 10:00–18:40 по бумагам < 50 из 53)", short.index,
                    pit="нет: число баров — реализация; расписание сокращённых сессий в репозитории не хранится", mech="—",
                    note="даты: " + " ".join(f"{d.date()}({int(v)})" for d, v in short.items())))
    e = C.events()
    for tip, what, mech in (("forts_expiraciya", "экспирация фьючерсов", ""), ("imoex_peresmotr", "пересмотр базы IMOEX (вступление в силу)", "REB, REB_1"),
                            ("imoex_free_float", "изменение free float бумаги в IMOEX", "REBT, REBT_1"), ("imoex_vklyuchenie", "включение бумаги в IMOEX", "REBT"),
                            ("imoex_iskluchenie", "исключение бумаги из IMOEX", "REBT"), ("cbr_zasedanie_klyuchevaya_stavka", "заседание ЦБ (events.csv)", "CBR (по cbr.csv)")):
        x = e[e["tip"] == tip]
        if tip == "forts_expiraciya":
            xi = x[x["ticker"] == "IMOEX"]
            rows.append(row("data/events.csv", tip, "экспирация индексного фьючерса MIX (IMOEX)", xi["date"], pit="data_obyavleniya (начало обращения контракта)", known=xi["ann"], mech="EXPI, EXPI1"))
            xr = x[x["ticker"] == "RTSI"]
            rows.append(row("data/events.csv", tip, "экспирация фьючерса RTS (RTSI)", xr["date"], pit="data_obyavleniya", known=xr["ann"], mech="= EXPI (те же даты)" if set(xr["date"]) == set(xi["date"]) else "EXPI (даты отличаются)"))
            xs = x[x["ticker"].isin(C.D.TICKERS)]
            per = xs["ticker"].value_counts().to_dict()
            rows.append(row("data/events.csv", tip, "экспирация фьючерса на акцию", xs["date"], tickers=xs["ticker"].unique(), pit="data_obyavleniya", known=xs["ann"], mech="EXPS",
                            note="по бумагам: " + " ".join(f"{t}:{per.get(t, 0)}" for t in C.D.TICKERS)))
            continue
        tk = x["ticker"].unique() if tip.startswith("imoex_") and tip != "imoex_peresmotr" else None
        rows.append(row("data/events.csv", tip, what, x["date"], tickers=tk, pit="data_obyavleniya", known=x["ann"], mech=mech,
                        note=("по бумагам: " + " ".join(f"{t}:{n}" for t, n in x["ticker"].value_counts().items())) if tk is not None else ""))
    x = e[e["tip"] == "div_last_cum"]
    rows.append(row("data/events.csv", "div_last_cum", "последний день с дивидендом (PHOR и др.)", x["date"], tickers=x["ticker"].unique(), pit="data_obyavleniya", known=x["ann"], mech="— (дивиденды — K1)", note="вне листа: дивиденды"))
    for name, what, mech in (("expirations", "квартальная экспирация Si/RTS/MIX (третий четверг), known_from/known_to (№ 94)", "EXPI_CAL"),
                             ("imoex_rebal", "ребалансировка IMOEX по правилу (третья пятница)", "= REB"), ("imoex_rebal_official", "ребалансировка IMOEX, официальный календарь (с 2018)", "= REB"),
                             ("cbr", "заседания ЦБ по ключевой ставке (план / внеплановые)", "CBR"), ("fomc", "заседания FOMC", "FOMC1"), ("cpi_us", "публикации CPI США", "CPIUS"),
                             ("cpi_ru", "публикации ИПЦ России", "—"), ("dividends_actual", "дивиденды (факт)", "— (K1, свод Д8)"), ("dividends_expected", "дивиденды (ожидаемые)", "— (K1)")):
        c = C.cal_file(name)
        note = ""
        if name == "cbr":
            note = f"внеплановых {int((c['vneplan'] == 1).sum())} (known_from = дата)"
        if name == "expirations":
            xi = set(e[(e["tip"] == "forts_expiraciya") & (e["ticker"] == "IMOEX")]["date"])
            dv = set(c["date"][(c["date"] >= "2017-01-01") & (c["date"] <= "2021-12-31")])
            note = f"dev 2017–2021: совпадает с events.csv IMOEX {len(dv & xi)} из {len(dv)}; строк с known_to {int(c['known_to'].notna().sum())}"
        if name == "imoex_rebal_official":
            rp = set(e[e["tip"] == "imoex_peresmotr"]["date"])
            note = f"совпадает с events.csv imoex_peresmotr: {len(set(c['date']) & rp)} из {len(c)}"
        rows.append(row(f"data/calendar/{name}.csv", "календарь", what, c["date"], pit="known_from" + (" / known_to" if "known_to" in c else ""),
                        known=c["known_from"] if "known_from" in c else None, mech=mech, note=note))
    cs = pd.read_csv(C.CAL / "calendar_sources.csv")
    rows.append(row("data/calendar/calendar_sources.csv", "мета", "источник и дата публикации календарей (по файлу и году)", pd.to_datetime(cs["year"].astype(str) + "-01-01"),
                    pit="calendar_published (у ЦБ, FOMC, CPI США — «не видна → 1 января»)", mech="known_from файлов cbr/fomc/cpi_us", note="файлы: " + " ".join(sorted(cs["file"].unique()))))
    ca = pd.read_csv(C.ROOT / "data/corporate_actions.csv")
    rows.append(row("data/corporate_actions.csv", "корп. действия", "консолидации, сплиты, гэпы 2022–2025", pd.to_datetime(ca["date"]), tickers=ca["ticker"].unique(), pit="нет (status)", mech="— (единицы K1)",
                    note="; ".join(f"{a.ticker} {a.date} {str(a.kind)[:40]}" for a in ca.itertuples())))
    for what in ("отчётность эмитентов (МСФО/РСБУ, даты публикации)", "годовые собрания акционеров (ГОСА)", "месячные экспирации опционов на акции", "ребалансировка MSCI/FTSE",
                 "внеплановые остановки торгов с датой объявления", "аукционы ОФЗ, решения ОПЕК+, публикации ИПЦ РФ (файл пуст)"):
        rows.append(row("нет в репозитории", "нет", what, [], pit="—", mech="—", note="умолчание: не подключать (Ж-324 п. 1, (131)); вопрос класса A не нужен — см. ARH_CAL разд. 1"))
    inv = pd.DataFrame(rows)
    inv.to_csv(C.OUT / "INV_CAL.csv", index=False)
    pd.DataFrame({"date": short.index, "median_n_main": short.values}).to_csv(C.OUT / "INV_SAT_SHORT.csv", index=False)
    meta = dict(read_end=str(C.READ_END.date()), max_date_read=str(max(pd.to_datetime(inv["last"][inv["last"] != ""])).date()),
                dev_saturdays=[str(x.date()) for x in sat], dev_short=[str(x.date()) for x in short.index],
                inputs_sha16={p: C.sha16(C.ROOT / p) for p in ["data/events.csv", "data/calendar/expirations.csv", "data/calendar/cbr.csv", "data/calendar/fomc.csv", "data/calendar/cpi_us.csv",
                                                                 "data/calendar/imoex_rebal_official.csv", "data/calendar/torgovye_dni_moex.csv"]} | {f"T4K1H{h}.K1": C.sha16(C.base_path(h)) for h in C.HS})
    (C.OUT / "INV_CAL.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(inv[["source", "what", "n_rows", "first", "last", "tickers_of_17", "pit_lag_bd_median", "mech"]].to_string(index=False))
    print(inv[["what"] + [f"y{y}" for y in YEARS]].to_string(index=False))
    for r in inv.itertuples():
        if r.note:
            print("•", r.what, "—", r.note[:400])
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
