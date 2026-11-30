"""G5 (продолжение): асимметричное согласование h5 → h22 БЕЗ обучаемых параметров (dev h22, потолок/просмотр (71)).

Довод v3 ASY: обучаемая асимметрия зависит от того, есть ли кризис в пуле (пул 2018–2020 — κ₊ ≈ 0,15, κ₋ ≈ 0,9;
пул 2021 c 2020 — κ₊ 0,56, κ₋ 0). Поэтому здесь асимметрия задана заранее, из асимметрии QLIKE (занижение дороже):
ln F = ln M22 + κ₊·max(ℓ5, 0) + ⅓·min(ℓ5, 0), ℓ5 = ln(P5½/M22); κ₊ ∈ {⅓ (= HS22), ½, ⅔, 1}; то же для ℓ1 = ln(HH½/M22).
Печатаются все варианты (просмотр; выбор константы по этой таблице был бы подгонкой — в карточку идёт один вариант,
объявленный до счёта по доводу, а не по таблице).
"""
import sys

import numpy as np
import v0_common as V

f = V.frame()
y = f["y"].to_numpy()
M, HS, P5, H1 = (f[c].to_numpy() for c in ("M22", "HS22", "P5", "H1"))
l5, l1 = P5 - M, H1 - M
ser = {}
for kp in (0.5, 2 / 3, 1.0):
    ser[f"A5 κ₊={kp:.2f}"] = M + kp * np.maximum(l5, 0) + np.minimum(l5, 0) / 3
for kp in (1 / 6, 1 / 3):
    ser[f"HS22 + {kp:.2f}·max(ℓ1,0)"] = HS + kp * np.maximum(l1, 0)
ser["max(HS22, P5½)"] = np.maximum(HS, P5)
ser["max(M22, P5½)"] = np.maximum(M, P5)
print(V.HEAD)
for nm, v in ser.items():
    print(V.fmt(V.row(f, y, HS, v, 22, nm, "HS22")))
print("\nдоля строк ℓ5 > 0:", round(float(np.mean(l5 > 0)), 3), "; по годам:",
      {int(yr): round(float(np.mean(l5[(f['year'] == yr).to_numpy()] > 0)), 3) for yr in sorted(f["year"].unique())})
print("OK v3c")
sys.exit(0)
