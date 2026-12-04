"""G7 (тесты автора): подмена функции автора в памяти, затем pytest автора (tests/test_gl3v_lgbm_h1a*.py) в этом же процессе.
Использование: python3 repro_mut_pytest.py <M0|M1|M2|M3|M4|M5>; печатает число упавших тестов и их имена. Файлы автора не меняются."""
import sys

import numpy as np
import pandas as pd
import pytest

from models_v2 import daily as DL
from models_v2.gl3v.lgbm_h1a import feats, rng, shift, vol

mut = sys.argv[1]
if mut == "M1":      # признаки со сдвигом +1 день: строка d получает значение d+1
    orig = vol.volume_feats

    def f(panel):
        o = orig(panel).sort_values(["ticker", "date"]).reset_index(drop=True)
        for c in ("vol20", "vol60"):
            o[c] = o.groupby("ticker")[c].shift(-1)
        return o
    vol.volume_feats = f
    o2 = rng.lx_feats

    def g(bars, k):
        o = o2(bars, k)
        o[["lx", "lx5"]] = o[["lx", "lx5"]].shift(-1)
        return o
    rng.lx_feats = g
elif mut == "M2":    # медиана окна включает день d
    def _one(v, w):
        lv = v.where(v > 0)
        med = lv.rolling(w, min_periods=vol.MIN_OBS).median()
        return np.log(lv) - np.log(med.where(med > 0))
    vol._one = _one
elif mut == "M3":    # диапазон считается по всем барам дня (вечер, утро)
    DL.main_session = lambda bars: bars
elif mut == "M4":    # контроль: лаг 0 допустим и не отказывает
    _cs = shift.cyclic_shift
    shift.cyclic_shift = lambda pr, Z, lag: Z.copy() if lag == 0 else _cs(pr, Z, lag)
    _lags = shift.lags
    shift.lags = lambda: [0] + _lags()[1:]
elif mut == "M5":    # признаки со строки t⁺
    def attach(pr, F, names):
        m = pr[["tp", "ticker"]].rename(columns={"tp": "date"}).merge(F[["date", "ticker"] + list(names)], on=["date", "ticker"], how="left")
        return m[list(names)].to_numpy(float)
    feats.attach = attach
elif mut != "M0":
    raise SystemExit("M0..M5")
rc = pytest.main(["-q", "-p", "no:cacheprovider", "--no-header", "--tb=no", "-rf", "tests/test_gl3v_lgbm_h1a_cli.py",
                  "tests/test_gl3v_lgbm_h1a_feats.py", "tests/test_gl3v_lgbm_h1a_metrics.py", "tests/test_gl3v_lgbm_h1a_rng.py",
                  "tests/test_gl3v_lgbm_h1a_shift.py", "tests/test_gl3v_lgbm_h1a_walk.py"])
print("MUT", mut, "pytest rc", int(rc))
