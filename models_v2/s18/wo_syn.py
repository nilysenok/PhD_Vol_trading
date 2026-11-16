"""W4-O (Ж-279 п. 9; карточка `docs/otchety/harj_struct/W4/O/CARD.md`, разд. «Проверки до счёта»): синтетические миры с известным ответом. Реальные F и RV не читаются — только календарь D_M (d, t⁺).
Статус: DEVELOPMENT. Миры `world(kind, seed)` -> (inp, y, alpha_star): inp — тот же словарь, что `wo_data.load` (d, tp, fa, fk, h, X, Xc, ok, okc).
Общее: ln F_A — AR(1) (φ 0,97, шаг 0,25); до строки ACT = 649 (как у реальной пары: K и A до 2020-08-03 — копии S-RCK) h = 0, ok = False; y^A, ln σ̂_K — AR(1) φ 0,9 N(0, 1);
ln Z ~ N(−SZ²/2, SZ²), SZ = 0,3 (E Z = 1); SH = 0,3 — с. о. h.
- `same` — одинаковые каналы: F_K = F_A (h ≡ 0). Ответ: все ряды = F_A побитно.
- `none` — нет условной пользы: h ~ AR(1) φ 0,8, с. о. SH; Y = F_A·e^{a*h}·Z, a* = 0,4 постоянно. Ответ: постоянный вес — около 0,4; состояние не помогает.
- `none0` — второй канал бесполезен: то же при a* = 0. Ответ: обучаемые ряды не хуже A больше чем на цену шума.
- `cond` — известная условная польза с разной ценой ошибок: состояние S = 1[y^A > 0].
  S = 1: h ~ N(0, SH²), Y = F_A·e^{h}·Z (K верен в среднем, α* = 1);
  S = 0: h = 0,15 + 0,1·|N(0, 1)| > 0; Y/F_A = 1,02·e^{h} с вероятностью 0,6 (K выигрывает день, немного) и 0,25 с вероятностью 0,4 (K проигрывает много):
  E[Y/F_A | h] = 0,612·e^{h} + 0,1 < 1 при h < 0,386 ⇒ α*(h) = clip(ln E[Y/F_A | h] / h, 0, 1) = 0 почти всюду, хотя K выигрывает 60 % дней (метка «победитель» выбрала бы K).
`alpha_star` — оракул ожидаемой QLIKE (по известному распределению, не по факту дня). `label_freq(world)` — доля дней с выигрышем K в S = 0 (для проверки «метка ≠ потеря»)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import wo_data as OD

ACT, SZ, SH = 649, 0.3, 0.3


def calendar() -> tuple:
    x = pd.read_parquet(OD.PA, columns=["d", "t_plus"])
    return pd.DatetimeIndex(x["d"]), x["t_plus"].to_numpy("datetime64[ns]")


def _ar(rng, n, phi, s) -> np.ndarray:
    e, out = rng.standard_normal(n), np.zeros(n)
    out[0] = e[0] * s / np.sqrt(1 - phi * phi)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + s * e[i]
    return out


def world(kind: str, seed: int = 0, cal: tuple | None = None) -> tuple:
    d, tp = cal if cal is not None else calendar()
    n = len(d)
    rng = np.random.default_rng([seed, {"same": 1, "none": 2, "none0": 3, "cond": 4}[kind]])
    fa = np.exp(0.4 + _ar(rng, n, 0.97, 0.25))
    ya, ls = _ar(rng, n, 0.9, np.sqrt(1 - 0.81)), _ar(rng, n, 0.9, np.sqrt(1 - 0.81))
    act = np.arange(n) >= ACT
    z = np.exp(rng.normal(-0.5 * SZ * SZ, SZ, n))
    if kind == "same":
        h, ast = np.zeros(n), np.zeros(n)
        y = fa * z
    elif kind in ("none", "none0"):
        a0 = 0.4 if kind == "none" else 0.0
        h = np.where(act, _ar(rng, n, 0.8, SH * 0.6), 0.0)
        ast = np.where(act, a0, 0.0)
        y = fa * np.exp(a0 * h) * z
    elif kind == "cond":
        S = ya > 0
        h1 = rng.normal(0.0, SH, n)
        h0 = 0.15 + 0.1 * np.abs(rng.standard_normal(n))
        h = np.where(act, np.where(S, h1, h0), 0.0)
        two = np.where(rng.random(n) < 0.6, 1.02 * np.exp(h0), 0.25)
        y = np.where(S, fa * np.exp(h) * z, fa * two)
        er = 0.612 * np.exp(h0) + 0.1
        ast = np.where(act, np.where(S, 1.0, np.clip(np.log(er) / h0, 0.0, 1.0)), 0.0)
    else:
        raise SystemExit("мир %r ∉ same, none, none0, cond" % kind)
    fk = fa * np.exp(h)
    h = np.log(fk) - np.log(fa)          # тем же выражением, что wo_data
    ls = np.where(act, ls, np.nan)
    X = np.column_stack([h, ya, ls])
    Xc = OD.shift_back(X)
    inp = dict(d=d, tp=tp, fa=fa, fk=fk, h=h, X=X, Xc=Xc, ok=np.isfinite(X).all(1), okc=np.isfinite(Xc).all(1))
    return inp, y, ast


def label_freq(inp: dict, y: np.ndarray) -> float:
    """Доля дней S = 0 (активных), где K выиграл у A по QLIKE (Δ_t(α = 1) < 0)."""
    act = np.isfinite(inp["X"]).all(1) & (inp["X"][:, 1] <= 0)
    dl = (inp["h"] + y / inp["fa"] * (np.exp(-inp["h"]) - 1.0))[act]
    return float(np.mean(dl < 0))
