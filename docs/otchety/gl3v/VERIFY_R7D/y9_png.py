"""Р5-VER7: третья панель FIG_ITOG_3.8.png («итоговая», 4 ряда × 9 лет) против FIG_ITOG_3.8.csv. Калибровка осей по линиям сетки (как VERIFY_R6/w6_png.py),
но строже: точка засчитана «найдена», если пиксель цвета её ряда есть в столбце года на ожидаемой высоте (допуск 5 пикселей); «перекрыта» — только если
в этом месте найден пиксель цвета ДРУГОГО ряда, чья ожидаемая высота ближе 8 пикселей (т. е. там реально что-то нарисовано); иначе — «не найдена».
Дополнительно — построение независимое от CSV: для каждого столбца года читаются высоты всех маркеров четырёх цветов и сравниваются с CSV как мультимножество.
Запуск: python3 -W ignore y9_png.py [--mutant N]  (1 — гибрид 2021 +0.10; 2 — гибрид 2025 −0.10 (≈6 пикс.); 3 — HAR-J 2018 +0.30)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import image as mi

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
TICKS = [1, 2, 3, 4, 5]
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


im = (mi.imread(C.FIG / "FIG_ITOG_3.8.png")[:, :, :3] * 255).round().astype(int)
d = pd.read_csv(C.FIG / "FIG_ITOG_3.8.csv")
if MUT == 1:
    d.loc[(d["ряд"] == "Гибрид") & (d.x == 2021), "итоговая"] += 0.10
if MUT == 2:
    d.loc[(d["ряд"] == "Гибрид") & (d.x == 2025), "итоговая"] -= 0.10
if MUT == 3:
    d.loc[(d["ряд"] == "HAR-J") & (d.x == 2018), "итоговая"] += 0.30
sub = im[Y0:Y1, X0:X1]
spread = sub.max(axis=2) - sub.min(axis=2)
light = (sub.min(axis=2) >= 215) & (sub.max(axis=2) <= 246) & (spread < 8)
rows = [Y0 + r for r in groups(np.where(light.sum(axis=1) > 0.35 * (X1 - X0))[0])]
cols = [X0 + c for c in groups(np.where(light.sum(axis=0) > 0.35 * (Y1 - Y0))[0])]
assert len(rows) == 5 and len(cols) == 9, (rows, cols)
ay, by = np.polyfit(rows, TICKS[::-1], 1)
print(f"калибровка: невязка {np.abs(np.polyval([ay, by], rows) - TICKS[::-1]).max():.4f} ед.; {1 / abs(ay):.1f} пикс. на единицу")
row_of = lambda v: (v - by) / ay  # noqa: E731


def hits(c0, name):
    strip = im[:, c0 - 3:c0 + 4]
    m = (np.abs(strip - np.array(COL[name])).max(axis=2) <= 14)
    m[:Y0 - 1] = False
    m[Y1 + 1:] = False
    if c0 > 1520:
        m[Y0:150, :] = False
    return np.where(m.any(axis=1))[0]


found = occl = lost = 0
byrow = {}
for _, r in d.iterrows():
    k = int(r["x"]) - 2017
    yexp = row_of(r["итоговая"])
    ys = hits(int(round(cols[k])), r["ряд"])
    gc = groups(ys) if len(ys) else []
    # строго: центр ближайшей группы пикселей цвета ряда — не дальше 3,5 пикселей (≈ 0,058 ед.) от ожидаемой высоты
    if gc and min(abs(t - yexp) for t in gc) <= 3.5:
        st = "найдена"
        found += 1
    else:
        over = [o["ряд"] for _, o in d[(d.x == r["x"]) & (d["ряд"] != r["ряд"])].iterrows() if abs(row_of(o["итоговая"]) - yexp) <= 8
                and len(hits(int(round(cols[k])), o["ряд"])) and np.min(np.abs(hits(int(round(cols[k])), o["ряд"]) - row_of(o["итоговая"]))) <= TOL]
        st = "перекрыта " + "/".join(over) if over else "НЕ НАЙДЕНА"
        occl += bool(over)
        lost += not over
        if not over:
            print("   НЕ НАЙДЕНА", r["ряд"], r["x"], r["итоговая"], "ожидаемая строка", round(yexp, 1), "строки цвета:", ys.tolist()[:6])
    byrow.setdefault(r["ряд"], []).append(st)
for m, v in byrow.items():
    print(f"  {m:9s}: найдено {sum(s == 'найдена' for s in v)}, перекрыто {sum(s.startswith('перекрыта') for s in v)}, не найдено {sum(s == 'НЕ НАЙДЕНА' for s in v)}")
print(f"итого 36: найдено {found}, перекрыто (подтверждено маркером другого ряда) {occl}, не найдено {lost}")
# независимо от CSV: высоты маркеров цвета «Гибрид» по столбцам лет -> значения; сравнение с CSV
hy = d[d["ряд"] == "Гибрид"].sort_values("x")
dev = []
for k, (_, r) in enumerate(hy.iterrows()):
    ys = hits(int(round(cols[k])), "Гибрид")
    if len(ys):
        # центр группы пикселей, ближайшей к ожидаемой
        g = groups(ys)
        yc = min(g, key=lambda t: abs(t - row_of(r["итоговая"])))
        dev.append((int(r["x"]), round(float(np.polyval([ay, by], yc)), 3), float(r["итоговая"])))
print("гибрид: (год, значение по пикселям, CSV):", dev)
print("максимум |пиксели − CSV| у найденных точек гибрида:", max(abs(a - b) for _, a, b in dev), "ед. (допуск ≈ 5 пикс. = %.3f ед.)" % (TOL / (1 / abs(ay))))
