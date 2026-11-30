"""T2S6: калибровка с рамками `KL3r` — КЛ3 (один множитель c = среднее RV/F по закрытым парам всех бумаг, (24)) с множителем, зажатым в [RAIL_LO, RAIL_HI] (объявлено в карточке до счёта).

Закрытая пара для даты d — t⁺ ≤ d (PIT, `kal.pit`). Множитель КЛ3 берётся готовым `pit.factor` и только зажимается; правило принятия — то же, что у (24) (`kal.evalu.accepted`):
снижение М17 dev ≥ 0,5 %, лучше в ≥ 3 из 5 лет, односторонний DM p < 0,10. Не принята — версия остаётся с КЛ0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import evalu, pit
from models_v2.gl3v.t2s4 import sel

RAIL_LO, RAIL_HI = 0.8, 1.25
VARIANT = "KL3r"


def railed(df: pd.DataFrame, lo: float = RAIL_LO, hi: float = RAIL_HI) -> pd.DataFrame:
    """Кадр с f·clip(c_КЛ3, lo, hi); столбцы date, ticker, rv, f, tp — как у `kal.calc.calibrate`."""
    k = np.clip(pit.factor(df, "KL3"), lo, hi)
    out = df.assign(f=df["f"].to_numpy(float) * k, c=k)
    out.attrs["kal"] = VARIANT
    return out


def frames(raw: list) -> list:
    return [railed(x) for x in raw]


def final_frames(raw: list, kl: str, label: str, h: int) -> list:
    """Кадры версии с её КЛ: KL0 — исходные, KL3r — с рамкой, прочие — как у `t2s4.sel`."""
    return [d[sel.KEYS] for d in frames(raw)] if kl == VARIANT else sel.final_frames(raw, kl, label, h)


def rows_dev(raw: list, label: str, h: int, only_rail: bool) -> tuple:
    """(строки по вариантам на dev, выбор). `only_rail` — версия с объявленной рамкой: единственный вариант KL3r, выбор — KL3r при принятии по (24), иначе KL0.
    Иначе — `sel.rows_dev` (шесть вариантов (24) на собственном ряде)."""
    if not only_rail:
        return sel.rows_dev(raw, label, h)
    r = {"variant": VARIANT} | evalu.check(evalu.pair_L(raw, frames(raw)), h, "dev")
    r["accepted"] = evalu.accepted(r)
    r["selected"] = r["accepted"]
    return [r], (VARIANT if r["accepted"] else "KL0")
