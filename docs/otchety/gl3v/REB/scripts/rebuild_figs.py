"""REB G5: числа рисунков 3.1–3.9 (FIG_ITOG_3.*.csv) против пересобранного; PNG — наличие, размер > 0, три панели.
Запуск: python3 .../REB/scripts/rebuild_figs.py --check"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

import reb_cmp as K
import reb_ctx as X
import reb_lib as L

FIG = L.GL + "FIG/"
CLS = {"Гибридная": ["Гибрид"], "Бустинг": ["XGBoost", "LightGBM"], "RNN": ["LSTM", "GRU"],
       "Классическая": ["HAR-J", "GJR-GARCH"]}
NM = {"Гибридная": "Гибрид", "GARCH-GJR": "GJR-GARCH", "GJR-GARCH": "GJR-GARCH"}


def panels_ok(path):
    im = np.asarray(Image.open(path).convert("L"), dtype=float)
    w = im.shape[1]
    bg = np.median(im)
    res = []
    for i in range(3):
        seg = im[:, i * w // 3:(i + 1) * w // 3]
        res.append(float(np.mean(np.abs(seg - bg) > 8)))
    return res


def rebuild(x):
    rows = []
    rc = lambda m, h: x.t19_a[(m, h)][1][0]
    ex = lambda m, h: x.t19_a[(m, h)][0][0]
    old = lambda m, h: x.old_t19[(m, h)][0]
    for n in range(1, 10):
        f = FIG + "FIG_ITOG_3.%d.csv" % n
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        for _, r in df.iterrows():
            s, xx = r["ряд"], int(r["x"])
            fin = rep = None
            if n <= 4 or n == 6:
                m = NM.get(s, s)
                fin, rep = rc(m, xx), old(m, xx)
            elif n == 5:
                ms = CLS[s]
                fin = float(np.mean([round(rc(m, xx), 4) for m in ms]))
                rep = float(np.mean([round(old(m, xx), 4) for m in ms]))
            else:
                h = {7: 1, 8: 5, 9: 22}[n]
                m = NM.get(s, s)
                com = x.yr_com[(m, h, xx)][0]
                fin = com if com is not None else x.yr_own[(m, h, xx)][0]
                rep = x.old_year[(m, h, xx)][0]
                rep2 = x.old_year_m17[(m, h, xx)]
                if (not K.cmp_abs(r["воспроизведённая"], rep)["ok"]) and K.cmp_abs(r["воспроизведённая"], rep2)["ok"]:
                    rep = rep2
                full = x.m17_com[(m, h)]
                c = K.cmp_abs(r["полная_М17_табл_3.6"], full)
                rows.append((n, s, xx, "полная М17 табл. 3.6", r["полная_М17_табл_3.6"], full, c))
            rows.append((n, s, xx, "итоговая", r["итоговая"], fin, K.cmp_abs(r["итоговая"], fin)))
            rows.append((n, s, xx, "воспроизведённая", r["воспроизведённая"], rep, K.cmp_abs(r["воспроизведённая"], rep)))
    return rows


def main():
    x = X.compute()
    rows = rebuild(x)
    bad = [r for r in rows if r[6] is None or not r[6]["ok"]]
    out = []
    for r in rows:
        out.append({"рисунок": r[0], "ряд": r[1], "x": r[2], "поле": r[3], "напечатано": r[4], "пересобрано": r[5],
                    "разность": None if r[6] is None else r[6]["diff"],
                    "статус": "совпало" if (r[6] is not None and r[6]["ok"]) else "расхождение"})
    if "--check" in sys.argv:
        pd.DataFrame(out).to_csv(L.REB + "REB_FIG_CELLS.csv", index=False, encoding="utf-8")
    png = 0
    for n in range(1, 10):
        p = FIG + "FIG_ITOG_3.%d.png" % n
        if os.path.exists(p) and os.path.getsize(p) > 0:
            pn = panels_ok(p)
            if all(v > 0.01 for v in pn):
                png += 1
            else:
                print("PNG", n, "панели", pn)
        else:
            print("PNG", n, "нет")
    print("рисунков 9, чисел %d, расхождений %d, PNG %d из 9" % (len(rows), len(bad), png))
    for r in bad[:20]:
        print(r)


if __name__ == "__main__":
    main()
