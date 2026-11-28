"""Р5-VER6: разведка PNG рисунков: размер, рамки осей, сетка, основные цвета (только чтение)."""
import sys

import numpy as np
from matplotlib import image as mi

import w1_core as C

n = sys.argv[1] if len(sys.argv) > 1 else "7"
im = mi.imread(C.FIG / f"FIG_ITOG_3.{n}.png")[:, :, :3]
H, W, _ = im.shape
print("размер", W, "x", H)
dark = (im.sum(axis=2) < 0.6)
cols = np.where(dark.sum(axis=0) > 0.4 * H * 0.6)[0]
print("тёмные длинные вертикали (рамки):", cols.tolist())
rows = np.where(dark.sum(axis=1) > 0.25 * W)[0]
print("тёмные длинные горизонтали:", rows.tolist())
q = (im * 255).round().astype(int)
flat = q.reshape(-1, 3)
sat = flat.max(axis=1) - flat.min(axis=1)
col = flat[sat > 40]
u, c = np.unique(col, axis=0, return_counts=True)
o = np.argsort(-c)[:10]
print("основные цвета:", [(tuple(u[i]), int(c[i])) for i in o])
