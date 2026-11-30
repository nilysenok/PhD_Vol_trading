"""INV_P22, шаг 6: известный ответ на синтетике — требование карточки «P22 при w = 1 = M22» (вложение пула) против применённого пути `t4c7.walk._ln_a`.
Тело — то же, что тест в INV_P22.md разд. 6; здесь запускается как скрипт (файл теста не создаётся). Печатает результат проверки.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/inv/i6_nest.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import i0_load  # noqa: E402,F401  (путь к корню)
from models_v2.gl3v.t4c7 import walk as W  # noqa: E402
from models_v2.gl3v.t4c7.lin import LinDesign, LinParams, Rows  # noqa: E402
from models_v2.gl3v.t4c8 import anc2 as A2  # noqa: E402


def anchor_at_w1_equals_pool():
    rng = np.random.default_rng(0)
    n = 400
    tk = np.repeat([0, 1], n // 2)
    ll = rng.normal(-8.0, 0.3, n)                       # ln L
    lx = ll + 0.2 + rng.normal(0.0, 0.1, n)             # ln X: уровень X выше L на 0,2 (как X/L h22 на пуле 2017–2019)
    ell = A2.ell_of(ll, A2.pool(lx, ll))                # ℓ = ln M − ln L = ½(ln X − ln L)
    rows = Rows(tk, ell, np.zeros((n, 0)), ll, np.exp(ll))
    T, R = np.arange(0, n, 2), np.arange(1, n, 2)
    par = LinParams(np.array([0, 1]), np.zeros(2), 1.0, np.zeros(0), {0: (np.zeros(0), np.ones(0)), 1: (np.zeros(0), np.ones(0))})
    lna, _, _ = W._ln_a(LinDesign(), par, rows.take(T), rows.take(R))
    return float(np.abs((ll[R] + lna) - A2.pool(lx, ll)[R]).max())


dev = anchor_at_w1_equals_pool()
print(f"max |ln F_якорь(w = 1) − ln M22| = {dev:.4f}  ->  {'ПАДАЕТ (вложения нет)' if dev > 1e-12 else 'проходит'}")
