"""REB: оригинал (печать диссертации) против воспроизведения — по ячейкам TAB_CELLS, на пересобранных значениях.
Правило: совпало, если пересобранное, округлённое до числа знаков печати, равно напечатанному оригиналу (допуск 0,5 единицы последнего знака + 1e-9)."""
import sys

import pandas as pd

import reb_cmp as K
import reb_lib as L


def main():
    cells = pd.read_csv(L.GL + "TAB/TAB_CELLS.csv", dtype=str, keep_default_na=False)
    mine = pd.read_csv(L.REB + "REB_CELLS.csv", dtype=str, keep_default_na=False)
    mine = mine[(mine["file"] == "TAB_CELLS.csv") & (mine["field"] == "воспроизведено")]
    mine = mine.set_index(["table", "row", "col"])
    rows = []
    for _, r in cells.iterrows():
        key = (r["таблица"], r["строка"], r["столбец"])
        orig = r["диссертация_печать"]
        if key not in mine.index:
            continue
        m = mine.loc[key]
        if isinstance(m, pd.DataFrame):
            m = m.iloc[0]
        try:
            v = float(m["rebuilt"])
        except ValueError:
            continue
        po = K.parse_num(orig)
        if po is None:
            continue
        c = K.cmp_abs(orig, v)
        pct = "%" in orig
        rows.append((r["таблица"], r["строка"], r["столбец"], orig, v, c["ok"], r["статус_воспроизведения"]))
    d = pd.DataFrame(rows, columns=["таблица", "строка", "столбец", "оригинал", "воспроизведено (пересбор)", "оригинал воспроизведён", "статус выпуска"])
    print("ячеек с числом в оригинале %d; воспроизведено %d; не воспроизведено %d" % (len(d), int(d["оригинал воспроизведён"].sum()), int((~d["оригинал воспроизведён"]).sum())))
    print(d[~d["оригинал воспроизведён"]].to_string())
    t9 = d[d["таблица"] == "3.9"]
    print("таблица 3.9: %d из %d воспроизведены" % (int(t9["оригинал воспроизведён"].sum()), len(t9)))
    if "--write" in sys.argv:
        d.to_csv(L.REB + "ORIG_VS_REPRO.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
