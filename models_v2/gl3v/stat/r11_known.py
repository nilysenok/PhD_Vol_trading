"""Р8-STAT: известные ответы значимости R11 на синтетике (`stat.r11_znach --check-known`); пустой список — всё верно. Данные и файлы не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import stats as CS
from ..pow import mde as PM
from . import boot, core
from . import final_stat as FS
from . import r11_calc as C

N_TICKERS = 17


def synth_L(T: int = 800, rho: float = 0.9, mu: float = 0.0, seed: int = 3, start: str = "2022-01-03") -> pd.DataFrame:
    """17 бумаг × T дат: b − a = mu + AR(1)-шок, общий для бумаг, + малый шум бумаги; потери условные (тест знает только разности)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=T)
    e = np.zeros(T)
    eps = rng.normal(0.0, 0.05, T)
    for t in range(1, T):
        e[t] = rho * e[t - 1] + eps[t]
    rows = []
    for i in range(N_TICKERS):
        d = mu + e + rng.normal(0.0, 0.01, T)
        rows.append(pd.DataFrame({"date": dates, "ticker": f"T{i:02d}", "rv": 1.0, "a": 1.0, "b": 1.0 + d}))
    L = pd.concat(rows, ignore_index=True)
    L["year"] = L["date"].dt.year
    return L


def failures() -> list:  # xtask: длинная (41 строка, набор независимых известных ответов)
    out = []
    p = [0.01, 0.01, 0.01]
    got = C.holm_new(p)
    if not np.allclose(got, [0.08] * 3):
        out.append(f"Холм нового семейства: m = 8 даёт 0,08, получено {got}")
    if np.allclose(got, CS.holm(np.asarray(p), 17)):
        out.append("Холм нового семейства совпал с Холмом вместе с основным (m = 17)")
    try:
        C.holm_new([0.5] * 9)
        out.append("Холм нового семейства принял 9 гипотез при объявленных 8")
    except ValueError:
        pass
    if [C.boot_block(h) for h in (1, 5, 22)] != [22, 22, 44] or any(C.boot_block(h) != boot.mean_block(h) for h in (1, 5, 22)):
        out.append("блок бутстрапа окна не max(22, 2h)")
    L = synth_L()
    p_decl, p_iid = C.boot_p(L, 1, B=999), C.boot_p(L, 1, B=999, block=1)
    if not p_decl > p_iid + 0.02:
        out.append(f"бутстрап с блоками не консервативнее бутстрапа без блоков при автокорреляции (p {p_decl:.3f} против {p_iid:.3f})")
    if abs(p_decl - FS.boot_p_ci(L, 1, 999)["p_boot"]) > 1e-15:
        out.append("p бутстрапа окна не совпал с `final_stat.boot_p_ci` при том же блоке и seed")
    D = core.d_series(L)
    x, dates = D.to_numpy() * len(D), D.index.to_numpy()
    for h in (1, 22):
        ref, mine = PM.analyse(x, dates, h, "r1"), C.mde_alpha(x, dates, h, 0.10)
        if abs(ref["mde50"] - mine["mde50"]) > 1e-15 or abs(ref["mde80"] - mine["mde80"]) > 1e-15:
            out.append(f"MDE при α = 0,10 расходится с `pow.mde.analyse` (h{h})")
    a05, a10 = C.mde_alpha(x, dates, 1, 0.05), C.mde_alpha(x, dates, 1, 0.10)
    if not (a05["mde50"] > a10["mde50"] and a05["mde80"] > a10["mde80"]):
        out.append("MDE при α = 0,05 не больше MDE при α = 0,10")
    if not C.mde_alpha(x, dates, 1, 0.05 / 9)["mde80"] > a05["mde80"]:
        out.append("MDE при α/m не больше MDE при α")
    cases = [((2.0, 1.0, 2.0, 0.01), "значимо"), ((-1.0, 1.0, 2.0, 0.4), "не в пользу"), ((0.5, 1.0, 2.0, 0.4), "недостаток мощности"), ((1.5, 1.0, 2.0, 0.4), "между"), ((2.5, 1.0, 2.0, 0.4), "Холма")]
    for args, key in cases:
        if key not in C.power_note(*args):
            out.append(f"пометка мощности для {args}: нет «{key}»")
    if not C.below_mde(0.5, 1.0) or C.below_mde(-0.5, 1.0) or C.below_mde(1.5, 1.0):
        out.append("пометка «эффект ниже MDE окна» ставится неверно")
    if not C.confirmed_both("подтверждена по принятому критерию", 0.01) or C.confirmed_both("подтверждена по принятому критерию", 0.26) or C.confirmed_both("не подтверждена", 0.01):
        out.append("правило «подтверждена на full и на 2022–2025» неверно")
    return out
