"""REB G3: версии. (а) рекомендованная версия каждой модели×h — ровно одна, М17 full пересчитан и совпал со снимком;
(б) остальные версии снимка — пересчёт, расхождения перечислены; (в) версии столбца «итоговый» таблиц 3.1–3.5
(тест 2019) против рекомендованных R12 (TAB/T2019/T2019_IDS.csv) и разность М17 2019."""
import sys

import pandas as pd

import reb_ctx as X
import reb_lib as L


def main():
    snap = L.snapshot()
    ids = pd.read_csv(L.GL + "TAB/T2019/T2019_IDS.csv", dtype=str)
    bad_rec, bad_extra, skipped, notes = [], [], [], []
    n_rec = n_all = 0
    for h in L.HS:
        for m in ["HAR-J", "XGBoost", "LightGBM"]:
            recs = [v for v in snap["fix"][str(h)]["versions"] if v["model"] == m and v["recommended"]]
            if len(recs) != 1:
                bad_rec.append((m, h, "рекомендованных версий %d" % len(recs)))
        for v in snap["fix"][str(h)]["versions"]:
            try:
                lf = L.loss_frame(L.load_version(h, v))
            except ValueError as e:
                skipped.append((v["series_id"], h, str(e)[:70]))
                continue
            n_all += 1
            d = L.m17(lf) - v["m17_full_cal"]
            if v["recommended"]:
                n_rec += 1
                if abs(d) > 5e-5:
                    bad_rec.append((v["model"], h, v["series_id"], "разность %.5f" % d))
            elif abs(d) > 5e-5:
                bad_extra.append((v["model"], h, v["series_id"], v["kl"], "разность %.5f" % d))
    x = X.compute()
    ver = []
    for (m, h), (ue, ur) in sorted(x.uid.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if m not in ("HAR-J", "XGBoost", "LightGBM"):
            continue
        rv = L.rec_version(h, m)
        row = ids[(ids["id"] == ur) & (ids["h"].astype(int) == h)]
        used = row["series_id"].iloc[0] if len(row) else "?"
        rel = row["release"].iloc[0] if len(row) else "?"
        rc19 = x.t19_a[(m, h)][1][0]
        mine = x.t19_rec12[(m, h)][0]
        ver.append((m, h, used, rel, rv["series_id"], round(rc19, 4), round(mine, 4), round(mine - rc19, 4)))
    vd = pd.DataFrame(ver, columns=["модель", "h", "версия в таблицах теста 2019", "релиз", "рекомендованная R12",
                                    "М17 2019 итоговый (таблица)", "М17 2019 рекомендованной R12", "разность"])
    mism = vd[vd["версия в таблицах теста 2019"] != vd["рекомендованная R12"]]
    print("версий пересчитано %d, рекомендованных %d (ожидалось 9), расхождений у рекомендованных %d; "
          "прочих версий с расхождением %d; не пересчитано (схема) %d" % (n_all, n_rec, len(bad_rec), len(bad_extra), len(skipped)))
    for b in bad_rec:
        print("РЕК:", b)
    for b in bad_extra:
        print("прочая:", b)
    for s in skipped:
        print("схема не поддержана:", s)
    print("\nверсии столбца «итоговый» таблиц 3.1–3.5 (тест 2019) против рекомендованных R12: различаются у %d из 9" % len(mism))
    print(vd.to_string())
    if "--write" in sys.argv:
        vd.to_csv(L.REB + "VERSIONS_T2019.csv", index=False, encoding="utf-8")
    sys.exit(1 if bad_rec else 0)


if __name__ == "__main__":
    main()
