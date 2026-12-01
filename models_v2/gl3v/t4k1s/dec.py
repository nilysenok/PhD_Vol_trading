"""Р8d-K1S: решение по R1 ступени K1s на dev — как у K1 (`t4k1.dec.r1`, карточка K1_CARD разд. 5), плюс явный случай «слой нигде не включился» (строк t⁺ = гэп = 0).
В нём ряд K1s = база побитно, разность потерь тождественно нулевая и DM не определён: это не подавление ошибки, а отказ по построению (`executed = False`), статистики — NaN, причина — в отчёт."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4k1 import dec as D0
from models_v2.gl3v.t4k1s import ladder as LD

years_table, tick_table = D0.years_table, D0.tick_table
NAN = float("nan")


def r1(h: int, key, ser: dict, n_rows: int, strict: bool = True) -> dict:
    """R1 K1s против базы (`ser['B0']`), контроли K1m1, K1p1, K1p."""
    if n_rows == 0:
        if not np.array_equal(np.asarray(ser["K1"]).view(np.int64), np.asarray(ser["B0"]).view(np.int64)):
            raise ValueError("строк t⁺ = гэп 0, но ряд K1s ≠ базе побитно")
        x = dict(m17_base=NAN, m17_alt=NAN, adv=0.0, years_better=0, year_worst=NAN, tickers_better=0, p_dm=NAN, dm_hln=NAN, T=0, lag=0, a=False, b=False, c=False, d=False, e42=True,
                 ctl={k: dict(m17=NAN, p=NAN, ok=False, ok_card=False) for k in LD.CTLS}, f_ctl=False, f_ctl_card=False, base_pass=False)
        x["n_rows_gap"], x["executed"], x["pass_card"] = 0, False, False
        x["reason_card"] = f"не исполняется: строк t⁺ = гэп 0 < {LD.MIN_ROWS} (слой нигде не включился, ряд = база побитно)"
        return x
    x = D0.r1(h, key, ser, n_rows, strict)
    x["reason_card"] = x["reason_card"].replace("не исполняется", "не исполняется (порог 100 объявлен до счёта, не менялся)") if not x["executed"] else x["reason_card"]
    return x
