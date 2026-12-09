"""Круг 17, часть Б, мутация (г) на настоящих рядах: оценка множителя Мс со строками tp > d (месячная дата оценки — последняя дата месяца вместо первой, `pravila_ps.data_ocenki`) даёт утечку > 0 в окне 27.05.2019 — тест ловит.
На правильном коде утечка 0 — `test_krug17_b_utechka_2019.py`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug17_a as A, pravila_ms as PM, pravila_ps as PPS


def test_mutaciya_g_na_nastoyashchih_ryadah_otsenka_s_strokami_tp_bolshe_d_lovitsya(monkeypatch):
    def poslednyaya(D):
        D = np.asarray(D, "datetime64[ns]")
        return pd.Series(D).groupby(D.astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]")
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", poslednyaya)
        assert A.utechka_data("2019-05-27", PM.zagruzit())["utechka_2019"] > 0  # оценка строки месяца видит строки конца месяца (tp > d)
