"""W8-T, проверки тестировщика охраны `wt_walk.run` (регистрация до записи, отказ повторной записи, варианты проверок не пишутся) и реального ряда, если он записан.
Seeds не нужны (склад не загружается: `WK.load` и `REG.require` подменены). Реальный `run` не выполняется; мутанты — `test_s18_wt_walk_mut.py` (W11…W14)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wt_walk as T0
from wt_tlib import ROOT, refuses

REAL = ROOT / "data/regen/harj_struct/W8/T/W8-T1.parquet"


class Reached(AssertionError):
    """Загрузка склада достигнута — охрана (регистрация / повторная запись) не сработала."""


def a_run_guards(T, tmp_path, mpatch):
    calls = []
    mpatch.setattr(T, "OUT", tmp_path)
    mpatch.setattr(T.WK, "load", lambda **k: (_ for _ in ()).throw(Reached("склад загружен до охраны")))

    def req(team, cfg):
        calls.append((team, cfg))
        raise SystemExit("не зарегистрирован")
    mpatch.setattr(T.REG, "require", req)
    refuses(T.run, "wt1")
    refuses(T.run, "wt1d")
    assert calls == [("T", "W8-T1"), ("T", "W8-T1d")] and not list(tmp_path.iterdir()), "запись до регистрации или неверная команда/id"
    refuses(T.run, "t1big")
    assert len(calls) == 2, "вариант проверок дошёл до регистрации"
    mpatch.setattr(T.REG, "require", lambda team, cfg: None)
    (tmp_path / "W8-T1.parquet").write_bytes(b"x")
    refuses(T.run, "wt1")
    assert (tmp_path / "W8-T1.parquet").read_bytes() == b"x", "существующий выход перезаписан"


def test_honest_run_guards(tmp_path, monkeypatch):
    a_run_guards(T0, tmp_path, monkeypatch)


@pytest.mark.skipif(not REAL.exists() or not WKD.OUT.exists(), reason="реальных рядов W8-T ещё нет")
def test_real_series_shape_and_pit_columns():
    """Если ряд W8-T1 записан: 2198 строк, d / t_plus / rv как у rck побитно, F > 0 и конечен, F = F⁰ до включения и в маске."""
    from models_v2.s18 import wf_data as WFD
    df = pd.read_parquet(REAL)
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    assert len(df) == WFD.N_D and all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv"))
    assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
    ina = ~df["active"].to_numpy() | df["masked"].to_numpy()
    assert df["F"].to_numpy()[ina].tobytes() == ref["F"].to_numpy()[ina].tobytes()
