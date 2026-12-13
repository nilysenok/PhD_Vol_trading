"""TA-CORE: PIT боевым путём `ta_core.series` (S_TA_SPEC разд. 8; гейт C.G2; TA-M1, M2, M3, M5, M11, M12).
Для первых торговых дней месяцев D: Y пар с t⁺ > D ×7, активность (a, ash) пар с t⁺ > D ×3 и ln a дней > D ×3 — выходы всех пяти видов на днях ≤ D побитно прежние.
Положительный контроль: та же порча меняет выходы после D (иначе тест неразличим, № 184)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_ta_core_h as H

OUT = ("pi", "X1", "F", "alpha", "b", "abar")


@pytest.fixture(scope="module")
def base():
    inp = H.inp_real()
    y = H.synth_y(777)
    ms = H.month_start_idx(inp["d"])
    return inp, y, ms, {k: H.mod().series(k, y, inp=inp) for k in H.KINDS}


def corrupt(inp, y, D):
    tp, d = np.asarray(inp["t_plus"]), np.asarray(inp["d"])
    late, later_d = tp > D, d > D
    y2 = np.where(late, y * 7.0, y)
    i2 = dict(inp)
    for k in ("a", "ash"):
        i2[k] = np.where(late, np.asarray(inp[k], float) * 3.0, np.asarray(inp[k], float))
    i2["q"] = np.where(later_d, np.asarray(inp["q"], float) * 3.0, np.asarray(inp["q"], float))
    return i2, y2


def _upto(v, i, n):
    v = np.asarray(v, float)
    return v[: i + 1] if v.ndim and v.shape[0] == n else v


@pytest.mark.parametrize("m", (1, 2, 7, 19, 40, 61, 83, 100, 105))
@pytest.mark.parametrize("kind", H.KINDS)
def test_corrupting_after_month_start_does_not_change_past_bitwise(base, kind, m):
    inp, y, ms, b0 = base
    i = int(ms[m])
    inp2, y2 = corrupt(inp, y, inp["d"][i])
    out = H.mod().series(kind, y2, inp=inp2)
    n = len(y)
    for k in OUT:
        if k in b0[kind] and b0[kind][k] is not None:
            assert np.array_equal(_upto(out[k], i, n), _upto(b0[kind][k], i, n), equal_nan=True), (kind, k, m)


@pytest.mark.parametrize("kind", H.KINDS)
def test_positive_control_same_corruption_changes_later_days(base, kind):
    inp, y, ms, b0 = base
    i = int(ms[40])
    inp2, y2 = corrupt(inp, y, inp["d"][i])
    out = H.mod().series(kind, y2, inp=inp2)
    assert not np.array_equal(out["pi"][i + 1:], b0[kind]["pi"][i + 1:])


@pytest.mark.parametrize("m", (7, 40, 83))
@pytest.mark.parametrize("kind", H.KINDS)
def test_corrupting_activity_file_after_d_does_not_change_past_through_inputs_ta_m3_m5(base, monkeypatch, kind, m):
    """Боевой путь: порча act.parquet (a_clock, a_shift сессий > D ×3) → `ta_core.inputs` → `series`. Нормировка по всей выборке (TA-M3) и перенос (TA-M5) меняют прошлое."""
    inp, y, ms, b0 = base
    i = int(ms[m])
    D = pd.Timestamp(inp["d"][i])
    real = pd.read_parquet

    def spoiled(path, *a, **k):
        df = real(path, *a, **k)
        if str(path) == str(H.ACT):
            df = df.copy()
            late = df.index > D
            for c in ("a_clock", "a_shift"):
                if c in df:
                    df.loc[late, c] = df.loc[late, c] * 3.0
        return df
    monkeypatch.setattr(pd, "read_parquet", spoiled)
    inp2 = H.mod().inputs(None)
    monkeypatch.undo()
    out = H.mod().series(kind, y, inp=inp2)
    n = len(y)
    for k in OUT:
        assert np.array_equal(_upto(out[k], i, n), _upto(b0[kind][k], i, n), equal_nan=True), (kind, k, m)
    assert not np.array_equal(inp2["a"], inp["a"])  # порча действует (положительный контроль)


def test_pair_closing_next_day_does_not_enter_state_on_its_own_day_ta_m1(base):
    """TA-M1 точечно: пара D−1 с t⁺ = D+1... меняется лишь Y пары, закрывающейся после D; π_D не меняется, π_{D+1} меняется."""
    inp, y, ms, b0 = base
    s = np.asarray(inp["s"], int)
    i = next(k for k in range(int(ms[40]) + 5, len(s) - 2) if s[k] == s[k + 1] and inp["t_plus"][k] > inp["d"][k])  # состояние следующего дня то же
    j = i
    y2 = y.copy()
    y2[j] *= 5.0
    out = H.mod().series("TA", y2, inp=inp)
    assert out["pi"][i] == b0["TA"]["pi"][i] and out["pi"][i + 1] != b0["TA"]["pi"][i + 1]


def test_activity_of_session_after_t_plus_does_not_change_alpha_eff_ta_m2(base):
    """TA-M2 точечно: a сессии t⁺+1 (пары j+1) не должна менять шаг пары j, входящей в день t⁺."""
    inp, y, ms, b0 = base
    i = int(ms[50]) + 3
    a2 = np.asarray(inp["a"], float).copy()
    a2[np.asarray(inp["t_plus"]) > inp["d"][i]] *= 3.0  # пары, закрывающиеся после дня i (их a — сессии t⁺ > d_i)
    out = H.mod().series("TA", y, inp=dict(inp, a=a2))
    assert np.array_equal(out["pi"][: i + 1], b0["TA"]["pi"][: i + 1])


def test_ta_m3_scaling_activity_by_whole_sample_changes_nothing_in_past_only_if_pit(base):
    """TA-M3: a — готовый ряд act.parquet (нормирован прошлым); умножение будущей части a не меняет прошлое, а константа на всю выборку — нет."""
    inp, y, ms, b0 = base
    i = int(ms[30])
    a2 = np.asarray(inp["a"], float).copy()
    a2[np.asarray(inp["t_plus"]) > inp["d"][i]] = 4.0
    out = H.mod().series("TAC", y, inp=dict(inp, a=a2))
    assert np.array_equal(out["pi"][: i + 1], b0["TAC"]["pi"][: i + 1])
