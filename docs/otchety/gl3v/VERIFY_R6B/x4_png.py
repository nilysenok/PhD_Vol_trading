"""Р5-VER6B: третья панель («Итоговая») PNG рисунков 3.1, 3.2, 3.4, 3.5, 3.6 построена по CSV: высоты столбцов.
Метод (без модулей авторов): калибровка оси y по линиям сетки (значения делений прочитаны с рисунка) и нулю (нижняя ось);
по нижней строке панели находятся столбцы (подряд идущие пиксели одного цвета), слева направо; высота столбца — непрерывный отрезок цвета вверх от оси.
Порядок столбцов: по x, внутри x — порядок серий легенды. Допуск — 1.5 пикселя + 0.5 пикселя на округление.
Запуск: python3 -W ignore x4_png.py [--mutant]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import image as mi

H = Path(__file__).resolve().parent
FIG = H.parent / "FIG"
X0, X1, Y0, Y1 = 1130, 1632, 72, 402
TICKS = {1: [0.1, 0.2, 0.3, 0.4, 0.5], 2: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 4: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
         5: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 6: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}
ORDER = {5: ["Гибридная", "Бустинг", "RNN", "Классическая"],
         6: ["HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU"]}
MUT = "--mutant" in sys.argv


def groups(idx):
    out, cur = [], []
    for i in idx:
        if cur and i - cur[-1] > 1:
            out.append(float(np.mean(cur)))
            cur = []
        cur.append(i)
    if cur:
        out.append(float(np.mean(cur)))
    return out


tot = bad = 0
for n in (1, 2, 4, 5, 6):
    im = (mi.imread(FIG / f"FIG_ITOG_3.{n}.png")[:, :, :3] * 255).round().astype(int)
    d = pd.read_csv(FIG / f"FIG_ITOG_3.{n}.csv")
    if MUT:   # подложенная ошибка: первая точка сдвинута на 0.03
        d.loc[d.index[0], "итоговая"] += 0.03
    order = ORDER.get(n, list(dict.fromkeys(d["ряд"])))
    d = d.assign(o=d["ряд"].map({m: i for i, m in enumerate(order)})).sort_values(["x", "o"]).reset_index(drop=True)
    sub = im[Y0:Y1, X0:X1]
    spread = sub.max(axis=2) - sub.min(axis=2)
    light = (sub.min(axis=2) >= 215) & (sub.max(axis=2) <= 246) & (spread < 8)
    # линии сетки: строки, светлые в левой или правой полосе поля панели (вне столбцов и легенды)
    left, right = light[:, 2:16].mean(axis=1) >= 0.5, light[:, -16:-2].mean(axis=1) >= 0.5
    sure = [Y0 + r for r in groups(np.where(left & right)[0])]   # легенда закрывает только одну из полос
    cand = [Y0 + r for r in groups(np.where(left | right)[0])]
    # ось: нижняя чёрная линия панели (значение 0)
    dark = (im[:, X0 + 5:X1 - 5].max(axis=2) <= 40).sum(axis=1)
    base = max(i for i in range(Y0, Y1 + 12) if dark[i] > 0.8 * (X1 - X0 - 10))
    step = float(np.mean(np.diff(sure[::-1]))) if len(sure) > 1 else None
    step = abs(step) if step else None
    assert step, (n, sure)
    rows = []
    for k in range(1, len(TICKS[n]) + 1):   # k-я линия сетки над осью: ближайшая светлая строка в пределах 2 пикселей
        e = base - k * step
        hit = [c for c in cand if abs(c - e) <= 2]
        assert hit, (n, k, e, cand)
        rows.append(min(hit, key=lambda c: abs(c - e)))
    rows = rows[::-1]
    tv = TICKS[n][::-1]
    ay, by = np.polyfit(rows + [base], tv + [0.0], 1)
    res = np.abs(np.polyval([ay, by], rows + [base]) - (tv + [0.0])).max()
    # столбцы по строке над осью
    r0 = base - 3
    px = im[r0, X0:X1]
    runs, cur = [], None
    for i, p in enumerate(px):
        white = p.min() >= 238
        if white:
            cur = None
            continue
        if cur is not None and np.abs(p - cur[2]).max() <= 6:
            cur[1] = i
        else:
            cur = [i, i, p]
            runs.append(cur)
    merged = []   # вертикальная линия сетки поверх столбца (1–3 пикселя другого цвета) делит его на части: склеиваем
    for r in runs:
        if len(merged) >= 2 and merged[-1][1] - merged[-1][0] <= 2 and np.abs(merged[-2][2] - r[2]).max() <= 6 and r[0] - merged[-2][1] <= 4:
            merged[-2][1] = r[1]
            merged.pop()
        else:
            merged.append(r)
    runs = [r for r in merged if r[1] - r[0] >= 4]
    assert len(runs) == len(d), (n, len(runs), len(d))
    ok = 0
    for (a, b, c), (_, r) in zip(runs, d.iterrows()):
        cc = X0 + a + max(2, (b - a) // 4)   # на четверти ширины: вертикальная линия сетки проходит по центру группы
        colr = im[r0, cc]
        top, gap = r0, 0
        while top - 1 > Y0 and gap <= 2:   # горизонтальная линия сетки поверх столбца — до 2 строк другого цвета подряд
            if np.abs(im[top - 1, cc] - colr).max() <= 10:
                gap = 0
            else:
                gap += 1
            top -= 1
        top += gap   # последние строки с зазором не относятся к столбцу
        val = ay * (top - 0.5) + by    # верхний край столбца
        tot += 1
        if abs(val - r["итоговая"]) <= 1.5 * abs(ay) + 0.0005:
            ok += 1
        else:
            bad += 1
            print("   РАСХ", n, r["ряд"], r["x"], "CSV", r["итоговая"], "по рисунку", round(val, 4))
    print(f"рис. 3.{n}: линий сетки {len(rows)}, невязка калибровки {res:.4f}, {1 / abs(ay):.0f} пикс. на единицу; столбцов {len(d)}: совпало {ok}")
print("итого столбцов", tot, "не совпало", bad)
