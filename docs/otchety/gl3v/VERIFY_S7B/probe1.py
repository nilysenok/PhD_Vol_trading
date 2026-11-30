"""Проба состава входов h1 (служебный файл проверяющего)."""
import json

from vxlib import *  # noqa: F401,F403

cx = make_ctx(1)
meta = json.loads((RG / "T2/T2S5.S1_h1_dev_s42.json").read_text())
f = meta["features"]
print(len(cx.cols), len(f), len(set(f)), len(set(cx.cols)))
print("в мете, нет в матрице:", sorted(set(f) - set(cx.cols))[:10])
print("в матрице, нет в мете:", sorted(set(cx.cols) - set(f))[:10])
print("порядок совпадает на общих:", [c for c in cx.cols if c in set(f)] == f)
print(cx.X.shape, cx.n, cx.n_inf)
