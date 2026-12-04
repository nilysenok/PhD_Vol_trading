"""Мутанты в памяти для тестов автора (код на диске не меняется). MUT = M1 | M2m | M2p | M3 | M4 | M5."""
import os

import numpy as np
import pandas as pd

MUT = os.environ.get("MUT", "")


def apply(mut=None):
    mut = mut or MUT
    if not mut:
        return
    from models_v2.gl3v.lgbm_h22k import events, layer
    from models_v2.gl3v.t4k1 import events as K
    if mut == "M1":  # событие объявлено позже d, но использовано
        layer.known_mask = lambda m: np.ones(len(m), bool)
    elif mut in ("M2m", "M2p"):  # дата гэпа на день раньше / позже
        k = -1 if mut == "M2m" else 1
        real = events.gap_date

        def gd(record, cal):
            g = real(record, cal)
            if pd.isna(g):
                return g
            i = int(np.searchsorted(cal, np.datetime64(g)))
            return pd.Timestamp(cal[min(max(i + k, 0), len(cal) - 1)])
        events.gap_date = gd
    elif mut == "M3":  # DPS не тот: +0,5 % (макс. расхождение источников на dev) — сумма не «объявленная»
        real = layer.g2_rows

        def g2(date, ticker, tp, ev, close):
            return real(date, ticker, tp, ev.assign(dps=ev["dps"] * 1.005), close)
        layer.g2_rows = g2
    elif mut == "M4":  # только агрегаторы допущены
        K.aggregator_only = lambda src: set()
        events.K.aggregator_only = lambda src: set()
    elif mut == "M5":  # условие объявления строго < (запас в 1 сессию лишний) — не должно ловиться как ошибка слоя, но меняет границу
        layer.known_mask = lambda m: (m["announce_pit"] < m["date"]).to_numpy()
    else:
        raise SystemExit("нет мутанта " + mut)


apply()
