"""Определение форм прогноза ИЗ КОДА: доля c и столбец s² каждой формы (exp(ŷ + c·s²)) — зондирование `ocenka.form_frames` после `st11_forms.enable()`.

Запускается отдельным процессом (`python3 -m models_v2.gl3v.xgbtik.tabl_forma_probe`): `enable()` подменяет функции модулей оценки, а генератор их не трогает.
Зонд: ŷ = 0, один из столбцов s² равен единице, остальные нулю; ln f = c. Печатает json {форма: [c, столбец | null]}.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .tabl_cfg import ROUND_C

S2COLS = ("s2_tr", "s2_val", "s2_v")


def probe() -> dict:
    from . import ocenka, st11_forms
    st11_forms.enable()
    out = {}
    for col in S2COLS:
        rows = pd.DataFrame({"date": [0], "ticker": ["X"], "rv": [1.0], "yhat": [0.0], **{c: [float(c == col)] for c in S2COLS}})
        for name, fr in ocenka.form_frames(rows).items():
            c = round(float(np.log(fr["f"].iloc[0])), ROUND_C)
            if c != 0:
                if name in out:
                    raise ValueError(f"форма {name} зависит от двух столбцов s²")
                out[name] = [c, col]
    for name in ocenka.FORMS:
        out.setdefault(name, [0.0, None])
    return out


if __name__ == "__main__":
    print(json.dumps(probe()))
