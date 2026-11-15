"""W1-A, проверяющий: склад `wa_data` — PIT профиля слота, правило малой истории, знак признака; мутации на копиях модуля (W1_MUT_DIR или tmp_path).
Мутант грузится из файла без записи в sys.modules. Боевые данные не читаются и не пишутся."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import wa_data as WD

SRC = Path(WD.__file__)


def load(tmp, old=None, new=None):
    txt = SRC.read_text()
    if old is not None:
        assert txt.count(old) == 1, old
        txt = txt.replace(old, new)
    d = Path(os.environ.get("W1_MUT_DIR") or tmp)
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("wa_data_mut_%d.py" % abs(hash((old, new))))
    p.write_text(txt)
    spec = importlib.util.spec_from_file_location("wa_data_copy_" + p.stem, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def grid(S=300, seed=2):
    g = np.random.default_rng(seed)
    r2 = g.chisquare(1, (S, WD.SLOTS)) * g.uniform(0.5, 2.0, (S, 1))
    return r2, np.ones((S, WD.SLOTS), bool)


def test_profile_row_s_never_depends_on_sessions_from_s(tmp_path):
    r2, pr = grid()
    s0, r3 = 150, r2.copy()
    r3[s0:, :10] *= 9.0      # форма дня (доли слотов) меняется; общий масштаб профиль не видит
    p0, p1 = WD.profile(r2, pr)[0], WD.profile(r3, pr)[0]
    assert np.array_equal(p0[: s0 + 1], p1[: s0 + 1])
    mut = load(tmp_path, "PROF_WIN, np.mean, 1)", "PROF_WIN, np.mean, 0)")
    assert not np.array_equal(mut.profile(r2, pr)[0][: s0 + 1], mut.profile(r3, pr)[0][: s0 + 1])


def test_small_history_rule_flat_profile_then_real_and_mutant(tmp_path):
    r2 = np.ones((60, WD.SLOTS))
    pr = np.ones_like(r2, bool)
    p, flat = WD.profile(r2, pr)
    assert np.allclose(p[:WD.MIN_OBS], 1.0) and flat[:WD.MIN_OBS].all()           # < 20 прошлых наблюдений: правило Д4, число — в отчёт
    assert np.allclose(p[WD.MIN_OBS:], 1.0 / WD.SLOTS) and not flat[WD.MIN_OBS:].any()
    mut = load(tmp_path, "MIN_OBS, T0 = 53, 250, 20, 600", "MIN_OBS, T0 = 53, 250, 0, 600")
    assert mut.profile(r2, pr)[1].sum() != flat.sum()


def test_missing_slot_gets_mean_of_present_slots_and_zero_outside():
    r2, pr = grid(S=80)
    pr[70, 5:9] = False
    r2[70, 5:9] = 0.0
    p, flat = WD.profile(r2, pr)
    assert (p[70, 5:9] == 0).all() and np.isfinite(p).all() and (p[70][pr[70]] > 0).all()


def test_y_of_is_level_minus_gaussian_aggregate(tmp_path):
    df = pd.DataFrame({"dyn_2020": [1.0, 2.0], "stat_2020": [0.5, 0.5], "perm_2020": [3.0, 4.0], "LG": [0.25, 0.75]})
    assert np.array_equal(WD.y_of(df, "dyn", 2020), [0.75, 1.25])
    mut = load(tmp_path, '"%s_%d" % (kind, Y)].to_numpy(float) - df["LG"]', '"%s_%d" % (kind, Y)].to_numpy(float) + df["LG"]')
    assert not np.array_equal(mut.y_of(df, "dyn", 2020), [0.75, 1.25])
    try:
        WD.y_of(df, "dyn2", 2020)
    except ValueError:
        return
    raise AssertionError("неизвестный вид признака принят")
