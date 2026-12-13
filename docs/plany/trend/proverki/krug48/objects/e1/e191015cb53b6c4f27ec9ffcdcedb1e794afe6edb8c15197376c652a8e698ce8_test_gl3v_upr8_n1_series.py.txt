"""Р9-N1: ряды HAR-J h22 `UPR8.HJ22.N1` на диске (КЛ0): числа решения, вложение базы J1b побитно, мутанты (скачок снят, ряд сдвинут, перезапись, незарегистрированная ступень)."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import fix_h_s2 as S2
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.upr8 import harj, lad, series as SE, spec as S

R = S.ROOT / "data/regen/gl3v"
J1B = {"dev": R / "T1/T1c10.J1b.KL0.dev.h22.parquet", "full": R / "T1/T1c10.J1b.KL0.full.h22.parquet"}
DEC = json.loads((S.DOCS / "decisions_HJ22.json").read_text())


def _cfg():
    return lad.merged("HJ22", ["N1"])


def _m17(frame, window):
    return S2._checks([frame], 22, "KL0", (window,))[window]["M17"]


def test_files_exist_and_m17_equals_decision():
    for st in SE.STAGES:
        assert SE.path("HJ22", "N1", st).exists()
    want = {"dev": 0.532234, "full": 0.8953}
    for st in SE.STAGES:
        m = _m17(sser.read_frame(SE.path("HJ22", "N1", st)), st)
        assert abs(m - want[st]) < 1e-4
    assert abs(_m17(sser.read_frame(SE.path("HJ22", "N1", "dev")), "dev") - DEC["steps"][1]["m17_dev"]) < 1e-6
    assert abs(_m17(sser.read_frame(SE.path("HJ22", "N1", "full")), "full") - DEC["full"]["m17_cand"]) < 1e-6
    assert SE.check("HJ22", "N1") == []


def test_dev_file_equals_recomputation_bitwise_and_window_is_dev():
    ref, s = pd.read_parquet(SE.path("HJ22", "N1", "dev")), harj.series_of(_cfg(), "dev")
    assert len(s) == len(ref) and np.array_equal(s["f"].to_numpy(), ref["f"].to_numpy())
    assert pd.to_datetime(ref["tp"]).max() <= pd.Timestamp("2021-12-31")


def test_nest_base_j1b_bitwise_from_n1_engine():
    """Вложение: тот же движок с блоком RV базы (d, w, m) даёт ряд `T1c10.J1b` побитно; ряд N1 от него отличается."""
    n1 = pd.read_parquet(SE.path("HJ22", "N1", "dev"))
    base = harj.series_of(replace(_cfg(), rv="dwm"), "dev")
    ref = pd.read_parquet(J1B["dev"])
    assert len(base) == len(ref) and np.array_equal(base["f"].to_numpy(), ref["f"].to_numpy())
    assert len(n1) == len(ref) and not np.array_equal(n1["f"].to_numpy(), ref["f"].to_numpy())


def test_full_file_covers_both_windows_and_carries_dev_rows():
    fl, dv = pd.read_parquet(SE.path("HJ22", "N1", "full")), pd.read_parquet(SE.path("HJ22", "N1", "dev"))
    assert len(fl) == len(pd.read_parquet(J1B["full"]))
    assert pd.to_datetime(fl["date"]).dt.year.max() == 2025
    k = dv.merge(fl, on=["date", "ticker"], suffixes=("_d", "_f"))
    assert len(k) == len(dv) and np.array_equal(k["f_d"].to_numpy(), k["f_f"].to_numpy())


def test_mutation_no_jump_refused_and_series_differs():
    """Ж-323: HAR-J без скачков допустим только как контроль; контрольный ряд не равен ряду N1 (мутант «скачок снят» ловится сравнением с файлом)."""
    with pytest.raises(harj.JumpRefused):
        harj.series_of(replace(_cfg(), jump=False), "dev")
    ctl = harj.series_of(replace(_cfg(), jump=False), "dev", control=True)
    ref = pd.read_parquet(SE.path("HJ22", "N1", "dev"))
    assert not np.array_equal(ctl["f"].to_numpy(), ref["f"].to_numpy())
    assert "J" in harj.x_of(harj.panel("dev"), _cfg())[2]


def test_mutation_shifted_series_fails_check(tmp_path, monkeypatch):
    ref = {st: pd.read_parquet(SE.path("HJ22", "N1", st)) for st in SE.STAGES}
    monkeypatch.setattr(S, "OUT", tmp_path)
    for st, d in ref.items():
        d.assign(f=d["f"].shift(1).bfill()).to_parquet(SE.path("HJ22", "N1", st), index=False)
    assert SE.check("HJ22", "N1")


def test_write_refuses_overwrite_and_unregistered(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):  # готовый ряд не перезаписывается
        SE.write("HJ22", "N1")
    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(lad, "registered", lambda c, k: False)
    with pytest.raises(SystemExit):  # не зарегистрирована до счёта
        SE.write("HJ22", "N1")
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit):  # бустинги — другой писатель
        SE.write("XG22", "L6")
