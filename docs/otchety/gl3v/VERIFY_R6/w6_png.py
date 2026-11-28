"""Р5-VER6: третья панель PNG рисунков 3.7–3.9 («итоговая») построена по FIG_ITOG_3.N.csv.
Метод без модулей авторов: калибровка осей по линиям сетки (значения делений прочитаны с рисунка), затем для каждой из 36 точек
(модель, год) ищется пиксель цвета модели в столбце года на ожидаемой по CSV высоте (допуск 5 пикселей ≈ радиус маркера).
Сверяются не пиксели, а положение точек данных. Точка, закрытая маркером другой модели при тех же высотах, считается «перекрыта».
Запуск: python3 -W ignore w6_png.py"""
import sys

import numpy as np
import pandas as pd
from matplotlib import image as mi

import w1_core as C

TICKS = {7: [0.2, 0.4, 0.6, 0.8, 1.0, 1.2], 8: [1, 2, 3, 4, 5], 9: [1, 2, 3, 4, 5]}
COL = {"Гибрид": (27, 158, 55), "XGBoost": (33, 102, 172), "LightGBM": (103, 169, 207), "HAR-J": (153, 153, 153)}
X0, X1, Y0, Y1 = 1130, 1632, 72, 402
TOL = 5


def groups(idx):
    out, cur = [], []
    for i in idx:
        if cur and i - cur[-1] > 1:
            out.append(np.mean(cur))
            cur = []
        cur.append(i)
    if cur:
        out.append(np.mean(cur))
    return out


tot = fail = occl = 0
for n in (7, 8, 9):
    im = (mi.imread(C.FIG / f"FIG_ITOG_3.{n}.png")[:, :, :3] * 255).round().astype(int)
    d = pd.read_csv(C.FIG / f"FIG_ITOG_3.{n}.csv")
    if "--mutant" in sys.argv:   # подложенная ошибка: XGBoost 2022 сдвинут на 0,3 — проверка должна упасть
        d.loc[(d["ряд"] == "XGBoost") & (d.x == 2022), "итоговая"] += 0.3
    sub = im[Y0:Y1, X0:X1]
    spread = sub.max(axis=2) - sub.min(axis=2)
    light = (sub.min(axis=2) >= 215) & (sub.max(axis=2) <= 246) & (spread < 8)
    rows = [Y0 + r for r in groups(np.where(light.sum(axis=1) > 0.35 * (X1 - X0))[0])]
    cols = [X0 + c for c in groups(np.where(light.sum(axis=0) > 0.35 * (Y1 - Y0))[0])]
    assert len(rows) == len(TICKS[n]) and len(cols) == 9, (n, rows, cols)
    tv = TICKS[n][::-1]   # верхняя линия сетки — наибольшее деление
    ay, by = np.polyfit(rows, tv, 1)
    res_y = np.abs(np.polyval([ay, by], rows) - tv).max()
    px_per_unit = 1 / abs(ay)
    # пиксель -> значение: v = ay*row + by ; значение -> строка:
    row_of = lambda v: (v - by) / ay
    print(f"рис. 3.{n}: линий сетки по y {len(rows)}, по x {len(cols)} (годы 2017–2025); невязка калибровки {res_y:.4f} ед.; {px_per_unit:.1f} пикс. на единицу")
    found = fails = occ = 0
    for _, r in d.iterrows():
        k = int(r["x"]) - 2017
        yexp = row_of(r["итоговая"])
        c0 = int(round(cols[k]))
        strip = im[:, c0 - 3:c0 + 4]
        col = np.array(COL[r["ряд"]])
        m = (np.abs(strip - col).max(axis=2) <= 14)
        m[:Y0 - 1] = False
        m[Y1 + 1:] = False
        if c0 > 1520:
            m[Y0:150, :] = False   # легенда в правом верхнем углу панели не учитывается
        ys = np.where(m.any(axis=1))[0]
        hit = len(ys) > 0 and np.min(np.abs(ys - yexp)) <= TOL
        tot += 1
        if hit:
            found += 1
            continue
        # перекрыта маркером другой модели?
        over = any(abs(row_of(o["итоговая"]) - yexp) <= 8 for _, o in d[(d.x == r["x"]) & (d["ряд"] != r["ряд"])].iterrows())
        if over:
            occ += 1
            occl += 1
        else:
            fails += 1
            fail += 1
            print("   НЕ НАЙДЕНА", r["ряд"], r["x"], r["итоговая"], "ожидаемая строка", round(yexp, 1), "найдено строк цвета:", ys.tolist()[:6])
    print(f"   точек {len(d)}: найдено {found}, перекрыто {occ}, не найдено {fails}")
print("итого точек", tot, "не найдено", fail, "перекрыто", occl)
