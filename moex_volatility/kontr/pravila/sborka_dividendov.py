"""K16: сборка `dividendy.csv` из свода дивидендов основного проекта. Только чтение основной копии.

`python3 -m moex_volatility.kontr.pravila.sborka_dividendov --osnovnaya <каталог основного проекта> [--out dividendy.csv]`

Источник строк — `docs/issledovaniya/div_sverka_svod.csv` основного проекта (свод по Д8: `godna_korr = 1` — реестр и сумма подтверждены вторым источником),
17 бумаг, дата реестра раньше 2026-03-02. Последний день с дивидендом (`last_cum_date`):
- реестр не позже последнего дня календаря торгов MOEX основного проекта (`data/calendar/torgovye_dni_moex.csv`, 2014-08-26 … 2024-12-30) —
  T+2 (реестр до 2023-07-31) или T+1 (с 2023-07-31) по этому календарю: торговый день на 2 (1) раньше последнего торгового дня <= реестра
  (как `fastbt/dividendy.last_cum`; реестр в выходной — предыдущий торговый день). На 2014-08-26 … 2021-12-30 календарь совпадает с датами
  дневных баров разработки (проверяется при сборке: расхождение — ошибка);
- реестр позже — столбец `last_cum_date` файла `2026-10-29_dividendy_2025_2026.csv` основного проекта (T+1, календарь ISS IMOEX), по ключу
  (бумага, реестр); не найдено — ошибка. Столбец `last_cum_date` файлов 2022–2024 основного проекта не используется: он разошёлся с календарём
  MOEX у трёх выплат ТАТН с реестром 10.01.2022, 10.01.2023, 09.01.2024 (файл считал январские дни нерабочими, календарь MOEX содержит торги).
Цены VTBR в данных умножены на 5000 за всю историю (DANNYE.md, п. 7), поэтому дивиденды VTBR с реестром до 2024-07-15 (консолидация) умножаются на
5000: `dps_v_cenah` = `dps_rub` × `mnozhitel_ceny`. Строки с датой ≥ 2026-03-02 не читаются дальше фильтра.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye_tf, variant

GRANICA = pd.Timestamp("2026-03-02")
KONSOLIDACIYA_VTBR = pd.Timestamp("2024-07-15")
T1_OT = pd.Timestamp("2023-07-31")
POLYA = ["ticker", "record_date", "last_cum_date", "dps_rub", "mnozhitel_ceny", "dps_v_cenah", "godna_korr", "last_cum_istochnik"]
FAJL_2025 = "2026-10-29_dividendy_2025_2026.csv"
KALENDAR = Path("data") / "calendar" / "torgovye_dni_moex.csv"


def kalendar_barov():
    """Торговые дни разработки: объединение дат дневных баров 17 бумаг (datetime64[D], по возрастанию)."""
    bary = dannye_tf.zagruzit("1d", "razrabotka")
    return np.array(sorted(set().union(*[set(pd.DatetimeIndex(d["datetime"]).normalize()) for d in bary.values()])), dtype="datetime64[D]")


def kalendar_moex(osnovnaya, bary=None):
    """Календарь торговых дней MOEX основного проекта; на пересечении с барами разработки обязан совпадать с ними."""
    kal = pd.read_csv(Path(osnovnaya) / KALENDAR)["date"].values.astype("datetime64[D]")
    bary = kalendar_barov() if bary is None else bary
    lo, hi = max(bary[0], kal[0]), bary[-1]
    a, b = set(bary[(bary >= lo) & (bary <= hi)]), set(kal[(kal >= lo) & (kal <= hi)])
    if a != b:
        raise ValueError(f"календарь MOEX и даты баров разработки расходятся: {sorted(a ^ b)[:10]}")
    return kal


def last_cum(kal, reestr):
    """T+2 (реестр до 2023-07-31) / T+1: торговый день на лаг раньше последнего торгового дня <= реестра. None — реестр раньше начала календаря."""
    lag = 1 if pd.Timestamp(reestr) >= T1_OT else 2
    i = int(np.searchsorted(kal, np.datetime64(reestr, "D"), side="right")) - 1
    return None if i < lag else pd.Timestamp(kal[i - lag])


def sobrat(osnovnaya, kal=None):
    osn = Path(osnovnaya) / "docs" / "issledovaniya"
    svod = pd.read_csv(osn / "div_sverka_svod.csv", dtype=str)
    svod = svod[svod["ticker"].isin(variant.BUMAGI) & (pd.to_datetime(svod["record_date"]) < GRANICA)].copy()
    kal = kalendar_moex(osnovnaya) if kal is None else kal
    klyuch = {}
    with open(osn / FAJL_2025, newline="", encoding="utf-8") as fh:        # в source_url бывают запятые без кавычек: берутся три первых столбца
        rd = csv.reader(fh)
        assert next(rd)[:3] == ["ticker", "record_date", "last_cum_date"]
        for row in rd:
            if row and row[1] and pd.Timestamp(row[1]) < GRANICA:
                klyuch.setdefault((row[0], row[1]), set()).add(row[2])
    out = []
    for r in svod.sort_values(["ticker", "record_date"]).itertuples(index=False):
        reestr = pd.Timestamp(r.record_date)
        if reestr <= pd.Timestamp(kal[-1]):
            lc, ist = last_cum(kal, reestr), "T+2/T+1 по календарю торгов MOEX"
            if lc is None:
                raise ValueError(f"{r.ticker} {r.record_date}: реестр раньше начала календаря")
        else:
            nayd = klyuch.get((r.ticker, r.record_date), set())
            if len(nayd) != 1:
                raise ValueError(f"{r.ticker} {r.record_date}: last_cum_date в файле {FAJL_2025}: {sorted(nayd)}")
            lc, ist = pd.Timestamp(next(iter(nayd))), "файл основного проекта 2025-2026 (календарь ISS IMOEX)"
        mn = 5000 if (r.ticker == "VTBR" and reestr < KONSOLIDACIYA_VTBR) else 1
        out.append({"ticker": r.ticker, "record_date": r.record_date, "last_cum_date": lc.strftime("%Y-%m-%d"), "dps_rub": r.dps_rub,
                    "mnozhitel_ceny": mn, "dps_v_cenah": f"{float(r.dps_rub) * mn:.10g}", "godna_korr": r.godna_korr, "last_cum_istochnik": ist})
    df = pd.DataFrame(out, columns=POLYA)
    assert (pd.to_datetime(df["record_date"]) < GRANICA).all() and (pd.to_datetime(df["last_cum_date"]) < GRANICA).all()
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--osnovnaya", required=True)
    ap.add_argument("--out", default=str(Path(__file__).with_name("dividendy.csv")))
    a = ap.parse_args(argv)
    df = sobrat(a.osnovnaya)
    df.to_csv(a.out, index=False, lineterminator="\n")
    print(f"{a.out}: {len(df)} строк, годных (godna_korr=1) {int((df['godna_korr'] == '1').sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
