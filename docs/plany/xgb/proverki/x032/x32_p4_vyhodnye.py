"""X032-П п. 4 и (г): запрет поправки по выходным - список дат своим кодом.
Даты прогноза панели (features_all.parquet, date <= 30.12.2025 - как в матрице пакета; rv любой), 2017-2025, у которых weekday >= 5; число бумаг со строкой; строки года;
сверка с zakrytie/VYHODNYE.csv, с `repl` рядов ryady_x026 (версия: repl = True там, где поправка деревьев отключена) на h 1, 5, 22 и с календарём data/calendar/torgovye_dni_moex.csv.
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p4_vyhodnye.py"""
import sys

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

DAYS = {5: "суббота", 6: "воскресенье"}


def main() -> int:
    bad = 0
    p = L.panel()
    p = p[(p["date"] >= "2017-01-01") & (p["date"] <= "2025-12-30")]
    yearrows = p.groupby(p["date"].dt.year).size()
    w = p[p["date"].dt.weekday >= 5]
    mine = w.groupby("date")["ticker"].nunique()
    print("строк панели 2017-2025:", len(p), "; дат выходных:", len(mine), "; строк:", int(w.shape[0]), "; всех строк по годам:", yearrows.to_dict())
    ref = L.read_semi(L.ZAK + "/VYHODNYE.csv")
    rd = {r["data"]: r for r in ref if r["tip"] == "data"}
    rg = {int(r["god"]): r for r in ref if r["tip"] == "god"}
    print("в файле: дат", len(rd), "; сводок года", len(rg))
    for d, n in mine.items():
        s = d.strftime("%Y-%m-%d")
        r = rd.get(s)
        if r is None:
            print("нет в файле:", s)
            bad += 1
        elif int(float(r["bumag"])) != n or r["den"] != DAYS[d.weekday()]:
            print("расходится:", s, n, DAYS[d.weekday()], r["bumag"], r["den"])
            bad += 1
    extra = set(rd) - {d.strftime("%Y-%m-%d") for d in mine.index}
    print("лишние даты в файле:", sorted(extra))
    bad += len(extra)
    # сводка по годам
    for y in range(2017, 2026):
        sub = w[w["date"].dt.year == y]
        nd, ns = sub["date"].nunique(), len(sub)
        r = rg.get(y)
        if r is None:
            if nd:
                print("нет сводки года", y)
                bad += 1
            continue
        ok = int(r["dat"]) == nd and int(r["strok"]) == ns and int(float(r["strok_goda"])) == int(yearrows[y]) and abs(float(r["dolya_pct"]) - 100 * ns / yearrows[y]) < 5e-3
        print(y, "дат", nd, "строк", ns, "строк года", int(yearrows[y]), "доля %", round(100 * ns / yearrows[y], 3), "файл:", r["dat"], r["strok"], r["strok_goda"], r["dolya_pct"], "ok" if ok else "РАСХОЖДЕНИЕ")
        bad += not ok
    tot = rg.get("все") or None
    print("итоговая строка сводки:", [r for r in ref if r["tip"] == "god" and not r["god"].isdigit()])
    # сверка с repl версии на трёх горизонтах
    for h in L.HS:
        x = pd.read_parquet(f"{L.ROOT}/data/regen/gl3v/XGBTIK/ryady_x026/XGB_X026_h{h}.parquet")
        x["date"] = pd.to_datetime(x["date"])
        rp = x[x["repl"].astype(bool)]
        wk = x[x["date"].dt.weekday >= 5]
        same = set(zip(rp["ticker"], rp["date"])) == set(zip(w["ticker"], w["date"]))
        print(f"h{h}: строк ряда {len(x)}; repl=True {len(rp)}; строк ряда с датой-выходным {len(wk)}; repl-множество == выходные панели: {same}")
        bad += (not same) or len(rp) != len(w) or len(wk) != len(w)
    # календарь
    cal = pd.read_csv(L.ROOT + "/data/calendar/torgovye_dni_moex.csv", parse_dates=["date"])
    cw = cal[(cal["date"].dt.weekday >= 5) & (cal["date"] >= "2017-01-01")]
    print("календарь: последняя дата", cal["date"].max().date(), "; выходные даты календаря с 2017:", [d.strftime("%Y-%m-%d") for d in cw["date"]])
    cal_set = {d for d in cw["date"]}
    wd = sorted(set(w["date"]))
    for d in wd:
        s = d.strftime("%Y-%m-%d")
        label = rd[s]["pometka"]
        want = "рабочая суббота (перенос)" if d in cal_set else "торги выходного дня"
        if label != want:
            print("пометка:", s, label, "ожидалась", want)
            bad += 1
    # суббота без воскресенья в 2025
    sats = [d for d in wd if d.weekday() == 5 and d.year == 2025]
    lone = [d.date() for d in sats if (d + pd.Timedelta(days=1)) not in set(wd)]
    print("субботы 2025 без воскресной сессии:", lone)
    # предыдущие/следующие рабочие дни вокруг 2025-11-01 по панели
    around = sorted(set(p["date"][(p["date"] >= "2025-10-30") & (p["date"] <= "2025-11-05")]))
    print("даты панели вокруг 01.11.2025:", [d.strftime("%a %d.%m") for d in around])
    print("расхождений:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
