"""RAZBOR_9 diag d3: XGBoost h22 `T2S2.K3` (1 вход rv_m0, глубина 6, ≤ 51 дерево, переобучение раз в 2 года) — форма прогноза.

Вопрос для карточки LIST_X22: при одном входе прогноз — ступенчатая функция одного числа rv_m0;
глубина дерева не расширяет класс функций (сумма деревьев любой глубины от одной переменной — снова
ступенчатая функция), а только число листьев. Сколько различных значений прогноза реально даёт модель
(эффективные «ступени»), монотонна ли функция и насколько она близка к линейной по ln rv_m0.
Только dev: строки с датой ≤ 2021-12-31 и t⁺ ≤ 2021-12-31 (t⁺ — 22-я следующая сессия бумаги).
Запуск: python3 docs/otchety/gl3v/RAZBOR_9/diag/d3_xgb_h22_k3_shape.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common_diag import REGEN, daily_rv_dev, save


def main() -> int:
    rv = daily_rv_dev()
    rv["tp"] = rv.groupby("ticker")["date"].shift(-22)
    out = []
    for seed in (42, 43, 44):
        s = pd.read_parquet(REGEN / f"U/T2S2/K3_h22_s{seed}.parquet")
        s["date"] = pd.to_datetime(s["date"])
        s = s[s["date"] <= pd.Timestamp("2021-12-31")]
        x = s.merge(rv[["date", "ticker", "rv_m0", "tp"]], on=["date", "ticker"], how="inner", validate="one_to_one")
        x = x[x["tp"] <= pd.Timestamp("2021-12-31")]
        for st, g in x.groupby("step"):
            g = g.sort_values("rv_m0")
            lf, lm = np.log(g["F"].to_numpy()), np.log(g["rv_m0"].to_numpy())
            dif = np.diff(lf)
            b, a = np.polyfit(lm, lf, 1)
            res = lf - (a + b * lm)
            rho = pd.Series(lf).rank().corr(pd.Series(lm).rank())
            # однозначность: одинаковый rv_m0 → одинаковый F
            uniq = g.groupby("rv_m0")["F"].nunique().max()
            out.append({"seed": seed, "step": st, "строк": len(g), "деревьев": int(g["trees"].iloc[0]),
                        "различных F": int(np.unique(np.round(lf, 12)).size), "макс F на одно rv_m0": int(uniq),
                        "Spearman": rho, "доля убывающих шагов": float(np.mean(dif < -1e-12)),
                        "наклон ln F по ln rv_m0": b, "R² линейной": 1 - res.var() / lf.var(),
                        "sd ln F": lf.std()})
    t = pd.DataFrame(out)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    save(t, "d3_xgb_h22_k3_shape.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
