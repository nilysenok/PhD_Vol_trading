"""Вопрос 5: что входит в 39 488 ключей FIX h1 и чем они отличаются от 39 471 и 39 236.

Источники: ключи FIX — `data/regen/gl3v/T4/T4C4K.full_h1.parquet` (столбцы date, ticker, tp); GJRZ — `M7/M7-GJRZ-full_h1.parquet`;
печатный ряд — `moex_volatility/results/final/data/predictions_walkforward/har_h1_annual.parquet`. Читаются даты прогноза <= 2025-12-31.
Выход: RASH/Q05_KEYS_SOSTAV.csv (по бумагам), Q05_KEYS_YEAR.csv (по годам); rc 0 — все утверждения подтверждены.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

WF = C.ROOT / "moex_volatility/results/final/data/predictions_walkforward/har_h1_annual.parquet"
k = C.keys_fix()
fails = []


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


k["weekend"] = k["date"].dt.dayofweek >= 5
tick = k.groupby("ticker").agg(строк=("date", "size"), первая=("date", "min"), последняя=("date", "max"), выходных=("weekend", "sum"),
                               tp_2026=("tp", lambda s: int((s.dt.year >= 2026).sum()))).reset_index()
year = k.groupby(k["date"].dt.year).agg(строк=("date", "size"), выходных=("weekend", "sum"), дат=("date", "nunique")).reset_index(names="год")
sess = k[~k["weekend"]].groupby("ticker").size()
tick["без выходных"] = tick["ticker"].map(sess)
print(tick.to_string(index=False)); print(year.to_string(index=False))
check(len(k) == 39488 and k["ticker"].nunique() == 17, f"ключей FIX {len(k)}, бумаг {k['ticker'].nunique()}")
check(k["date"].min() == pd.Timestamp("2017-01-03") and k["date"].max() == pd.Timestamp("2025-12-30"),
      f"даты прогноза {k['date'].min().date()} … {k['date'].max().date()} (2016 — прогрев, не входит)")
late = k[k["tp"].dt.year >= 2026]
check(len(late) == 17 and late["date"].nunique() == 1 and str(late["tp"].iloc[0].date()) == "2026-01-05",
      f"t+ в 2026: {len(late)} строк, дата прогноза {late['date'].iloc[0].date()}, t+ {late['tp'].iloc[0].date()}; 39488 - 17 = {len(k) - len(late)} = 39 471")
check(int(k["weekend"].sum()) == 1197 and int((k["tp"].dt.dayofweek >= 5).sum()) == 1197, f"строк с датой прогноза в выходной (сессии выходного дня): {int(k['weekend'].sum())}; без них {int((~k['weekend']).sum())}")
# GJRZ: 39 236
g = C.read(C.R / "M7/M7-GJRZ-full_h1.parquet", ["date", "ticker"])
m = k.merge(g, on=["date", "ticker"], how="outer", indicator=True)
lo, ro = m[m["_merge"] == "left_only"], m[m["_merge"] == "right_only"]
check(len(lo) == 252 and set(lo["ticker"]) == {"MTLR"} and lo["date"].dt.year.eq(2017).all() and lo["date"].nunique() == 252,
      f"GJRZ без {len(lo)} ключей FIX: бумага {sorted(set(lo['ticker']))}, год {sorted(set(lo['date'].dt.year))}; общих {int((m['_merge'] == 'both').sum())} = 39 236")
check(len(ro) == 4, f"у GJRZ 4 лишних ключа вне FIX (дата выходного, нет tp): {[(str(d.date()), t) for d, t in zip(ro['date'], ro['ticker'])]}")
# печатный ряд: те же ключи?
w = pd.read_parquet(WF, columns=["date", "ticker"])
w["date"] = pd.to_datetime(w["date"])
wk = w[w["date"] <= C.LAST]
wf = pd.read_parquet(WF, columns=["date", "ticker", "rv_actual"])
wf["date"] = pd.to_datetime(wf["date"])
wf = wf[wf["date"] <= C.LAST]
mw = wf.merge(k[["date", "ticker"]], on=["date", "ticker"], how="left", indicator=True)
extra = mw[mw["_merge"] == "left_only"]
check(len(wf) == 39492 and len(extra) == 4 and (extra["rv_actual"] == 0).all() and len(wf) - len(extra) == 39488,
      f"печатный ряд HAR-J h1 (date <= 2025): {len(wf)} строк; не вошли в FIX {len(extra)} строк с RV = 0 (QLIKE не определён): "
      f"{[(str(d.date()), t) for d, t in zip(extra['date'], extra['ticker'])]}; остальные {len(wf) - len(extra)} совпали с FIX")
check(len(w) - len(wf) == 442, f"строк печатного файла с датой 2026 (до {w['date'].max().date()}): {len(w) - len(wf)} (в 39 488 не входят; оценка 2026 в старой программе — отдельно)")
# наборы ключей h = 5 и 22: тоже 39 488, но исключённые строки RV(h) = 0 — другие
sets = {}
for h in (1, 5, 22):
    t = C.read(C.R / f"T1/T1-FULL-FINAL_h{h}.parquet", ["date", "ticker", "y", "t_plus"])
    t = t[(t["date"] >= "2017-01-01") & (t["y"] > 0)]
    sets[h] = t
    zero = C.read(C.R / f"T1/T1-FULL-FINAL_h{h}.parquet", ["date", "ticker", "y"])
    zero = zero[(zero["date"] >= "2017-01-01") & (zero["y"] <= 0)]
    tp26 = int((pd.to_datetime(t["t_plus"]).dt.year >= 2026).sum())
    print(f"h={h}: ключей {len(t)}, строк с RV(h) = 0 исключено {len(zero)}: {sorted((str(d.date()), x) for d, x in zip(zero['date'], zero['ticker']))}; t+ в 2026: {tp26}")
    check(len(t) == 39488 and tp26 == {1: 17, 5: 85, 22: 374}[h], f"h={h}: 39 488 ключей, t+ в 2026 = {tp26} (толкование (60): 17 / 85 / 374)")
same = [h for h in (5, 22) if set(zip(sets[h]["date"], sets[h]["ticker"])) == set(zip(sets[1]["date"], sets[1]["ticker"]))]
print("наборы ключей h5, h22 совпадают с набором h1:", same or "нет (число то же, 39 488; различаются 4 исключённые строки RV = 0)")
tick.to_csv(C.OUT / "Q05_KEYS_SOSTAV.csv", index=False)
year.to_csv(C.OUT / "Q05_KEYS_YEAR.csv", index=False)
print("записано Q05_KEYS_SOSTAV.csv, Q05_KEYS_YEAR.csv")
print("FAIL " + "; ".join(fails) if fails else "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
sys.exit(1 if fails else 0)
