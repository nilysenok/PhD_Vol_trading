"""S-B10-IMPL-1 (Ж-260; `S_B10_SPEC.md`, разд. 1.1, 3.2, 10.2): слои конечного прогноза Б10 — доверие X1 над выпущенными C, сдвиг логита доверия b по состояниям, календарная поправка W5 над выпущенным X1.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Код слоёв прежний, импорт без правок (`de_e1_state.run`, `x1_w5_gap.walk`, `v4_ntp_state.combine`). Только расчёт: файлов нет.
Публичное API:
- `calib(pi_base, s, b_day) -> π̃` (numpy): π̃ = π^base при b_{s_d} = 0 (ветка, побитно), иначе expit(logit π^base + b_{s_d}); b_day — (n, 2) или (2,) (одинаков для всех дней).
- `layers(x, c, gap, b_day) -> DataFrame`: d, t_plus, rv, C, pi_base, pi, X1, F, beta_gap, refit_date (+ `B` = B_mix окна, нужен `state`). π^base = `E1.run(rv, B, c, s, d, t⁺)["pi"]` (b в рекурсию не входит); π̃ = calib; X1 = combine(B, c, π̃); F = `W5.walk(d, t⁺, rv, X1, gap)`.
  c — выпущенный C на датах x (дни ≥ D месяца переоценки — заполнитель C⁰ не влияет на префикс); b_day — b месяца каждого дня.
- `state(lay, gap) -> RL.Lv`: π = π^base, ln B, βg = β·1[gap = 1, refit_date ≠ NaT] (собственное состояние ряда; архивные `x1.pi`, `w5g.beta` не читаются)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s11.v4_ntp_state import combine
from models_v2.s15 import de_e1_state as E1
from models_v2.s16 import x1_w5_gap as W5
from models_v2.s18 import r_loss as RL


def calib(pi_base, s, b_day) -> np.ndarray:
    pi = np.asarray(pi_base, float)
    b = np.broadcast_to(np.asarray(b_day, float), (len(pi), 2))[np.arange(len(pi)), np.asarray(s, int)]
    with np.errstate(divide="ignore"):
        shifted = expit(logit(pi) + b)
    return np.where(b == 0.0, pi, shifted)


def layers(x: pd.DataFrame, c, gap, b_day) -> pd.DataFrame:
    c, rv, B, s = np.asarray(c, float), x["rv"].to_numpy(float), x["M"].to_numpy(float), x["s"].to_numpy(int)
    r = E1.run(rv, B, c, s, x["d"].to_numpy(), x["t_plus"].to_numpy())
    pi = calib(r["pi"], s, b_day)
    x1 = combine(B, c, pi)
    w = W5.walk(x["d"], x["t_plus"], x["rv"], x1, gap, base_name="X1")
    return pd.DataFrame(dict(d=x["d"].to_numpy(), t_plus=x["t_plus"].to_numpy(), rv=rv, C=c, pi_base=r["pi"], pi=pi, X1=x1, F=w["F"].to_numpy(),
                             beta_gap=w["beta"].to_numpy(), refit_date=w["refit_date"].to_numpy(), B=B))


def state(lay: pd.DataFrame, gap) -> RL.Lv:
    on = (np.asarray(gap) == 1) & lay["refit_date"].notna().to_numpy()
    return RL.Lv(lay["pi_base"].to_numpy(float), np.log(lay["B"].to_numpy(float)), np.where(on, lay["beta_gap"].to_numpy(float), 0.0), np.ones(len(lay)))
