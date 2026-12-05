"""Тесты листа В20-MON (H22-70, «только MON»). Синтетика: сохранённые ряды пишутся в tmp-каталог функцией `store.save` листа В17-BAG; настоящих данных тесты не читают, в сеть не ходят.
Мутанты — подмена: инвариант обязан упасть (`MUTANT-CAUGHT`): арифметическое среднее вместо среднего ln; F3 в ряде «только MON»; ряд F3 под именем MON; строка после 31.12.2021; ddof = 0 у z; сравнение с ENS.K в пороге.
"""
from __future__ import annotations

import inspect
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22bag import store
from models_v2.gl3v.lgbm_h22mo import define as DM, member as MB, score as MS
from models_v2.gl3v.lgbm_h22n import ens

DSHA, CODE = "d" * 64, "c" * 64
N = 3  # строк теста на шаг
KEYS = SimpleNamespace(years=(2017, 2018), pos=np.arange(2 * N))


def val(member: str, Y: int, s: int, b: int) -> float:
    """Известное значение ln-прогноза: зависит от члена, шага, зерна и b; средние по b и зёрнам считаются в уме."""
    return (0.3 if member == "F3" else 0.0) + 0.1 * b + 0.01 * s + 0.5 * (Y - 2017)


def put(out, member: str, Y: int, s: int, b: int, raw=None, **over) -> None:
    raw = np.full(N, val(member, Y, s, b)) if raw is None else raw
    meta = {"member": member, "year": Y, "seed": s, "b": b, "n_test": N, "n_trees": 10, "wall_s": 1.0, "max_tp_fit": f"{Y - 2}-12-30", "max_date_test": f"{Y}-12-28", **over}
    store.save({"raw": raw, "meta": meta}, store.key_of(member, Y, s, b, DSHA, CODE), DSHA, CODE, out)


def fill(out, members=("MON", "F3"), bs=(1, 2, 3, 4)) -> None:
    for m in members:
        for Y in KEYS.years:
            for s in DM.SEEDS:
                for b in bs:
                    put(out, m, Y, s, b)


def rd(out) -> MB.Reader:
    return MB.Reader(KEYS, DSHA, CODE, out)


def test_mean_over_b_known_answer(tmp_path):
    fill(tmp_path)
    f, per = rd(tmp_path).member("MON", (1, 2, 3, 4))
    want = np.exp(np.repeat([0.25 + 0.43 + 0.0, 0.25 + 0.43 + 0.5], N))  # среднее b = 0,25; среднее 0,01·s по 42…44 = 0,43
    assert np.allclose(f, want, rtol=1e-12, atol=0)
    assert np.allclose(per[42], np.exp(np.repeat([0.25 + 0.42, 0.25 + 0.42 + 0.5], N)), rtol=1e-12, atol=0)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: арифметическое среднее F вместо среднего ln F
        arith = np.mean([np.exp(np.repeat([val("MON", 2017, s, b), val("MON", 2018, s, b)], N)) for s in DM.SEEDS for b in (1, 2, 3, 4)], axis=0)
        assert np.allclose(arith, want, rtol=1e-12, atol=0)


def test_member_only_does_not_read_the_other_member(tmp_path):
    fill(tmp_path, members=("MON",))
    pre, per = MS.pre_of(rd(tmp_path), "MON", (1, 2, 3, 4))  # файлов F3 нет: при чтении F3 был бы отказ
    assert np.allclose(pre, rd(tmp_path).member("MON", (1, 2, 3, 4))[0], rtol=0, atol=0) and set(per) == set(DM.SEEDS)
    with pytest.raises(SystemExit):
        MS.pre_of(rd(tmp_path), "F3", (1, 2, 3, 4))


def test_weight_zero_equals_mon_series_and_ensemble_weight_half_is_ens(tmp_path):
    fill(tmp_path)
    r = rd(tmp_path)
    f3, mon = r.member("F3", (1, 2, 3))[0], r.member("MON", (1, 2, 3))[0]
    assert not np.allclose(f3, mon)
    assert np.array_equal(DM.pre_mix(f3, mon, 0.0), mon) and np.array_equal(DM.pre_mix(f3, mon, 1.0), f3)
    assert np.array_equal(DM.pre_mix(np.full_like(mon, np.nan), mon, 0.0), mon)  # вес 0: F3 не участвует даже как NaN
    assert np.array_equal(DM.pre_mix(f3, mon, 0.5), ens.ens3(f3, mon, mon, 0.0))  # ½ — ENS побитно
    assert np.array_equal(MS.pre_of(r, "MON", (1, 2, 3))[0], mon)
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            DM.pre_mix(f3, mon, bad)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: в ряд «только MON» попал F3 (вес ½)
        assert np.array_equal(DM.pre_mix(f3, mon, 0.5), mon)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: ненулевой вес F3 даже 0,01
        assert np.array_equal(DM.pre_mix(f3, mon, 0.01), mon)


def test_mutant_f3_file_under_mon_name_is_refused(tmp_path):
    fill(tmp_path, bs=(1,))
    key = store.key_of("MON", 2017, 42, 1, DSHA, CODE)
    key3 = store.key_of("F3", 2017, 42, 1, DSHA, CODE)
    for ext in ("npy", "json"):  # подмена: под именем MON лежит содержимое F3
        shutil.copy(store.path_of("F3", 2017, 42, 1, key3, ext, tmp_path), store.path_of("MON", 2017, 42, 1, key, ext, tmp_path))
    with pytest.raises(ValueError, match="мета"):
        MB.load_raw("MON", 2017, 42, 1, DSHA, CODE, tmp_path)
    assert MB.load_raw("MON", 2018, 42, 1, DSHA, CODE, tmp_path).shape == (N,)  # честный файл читается
    put(tmp_path, "MON", 2017, 43, 2, raw=np.zeros(N + 1))
    with pytest.raises(ValueError, match="длина"):
        MB.load_raw("MON", 2017, 43, 2, DSHA, CODE, tmp_path)


def test_refuse_rows_after_2021(tmp_path):
    ok = pd.DataFrame({"date": pd.to_datetime(["2021-11-30", "2021-12-30"]), "tp": pd.to_datetime(["2021-12-30", "2021-12-31"])})
    DM.check_cut(ok)
    leak_tp = pd.DataFrame({"date": pd.to_datetime(["2021-12-30"]), "tp": pd.to_datetime(["2022-01-03"])})
    leak_date = pd.DataFrame({"date": pd.to_datetime(["2022-01-03"]), "tp": pd.to_datetime(["2021-12-30"])})
    for bad in (leak_tp, leak_date, ok.iloc[:0]):
        with pytest.raises(ValueError):
            DM.check_cut(bad)

    def refuses(fn, frame) -> bool:
        try:
            fn(frame)
        except ValueError:
            return True
        return False

    assert refuses(DM.check_cut, leak_tp) and refuses(DM.check_cut, leak_date)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: проверка вне dev выключена — строка с t⁺ 2022 прошла бы
        assert refuses(lambda frame: None, leak_tp)
    put(tmp_path, "MON", 2017, 42, 1, max_tp_fit="2022-01-04")
    put(tmp_path, "MON", 2017, 43, 1, max_date_test="2022-01-04")
    for s in (42, 43):
        with pytest.raises(ValueError, match="только dev"):
            MB.load_raw("MON", 2017, s, 1, DSHA, CODE, tmp_path)
    for args in (("MON", 2022, 42, 1), ("MON", 2017, 45, 1), ("MON", 2017, 42, 17), ("MON", 2017, 42, 0), ("XXX", 2017, 42, 1)):
        with pytest.raises(ValueError, match="вне определения"):
            MB.load_raw(*args, DSHA, CODE, tmp_path)


def test_reader_log_and_cache(tmp_path):
    fill(tmp_path, bs=(1, 2))
    r = rd(tmp_path)
    r.member("MON", (1, 2))
    r.member("MON", (1, 2))
    assert len(r.log) == len(KEYS.years) * 3 * 2 and len({x["file"] for x in r.log}) == len(r.log)  # каждый файл прочитан один раз
    assert all(x["max_tp_fit"] <= "2021-12-31" and x["max_date_test"] <= "2021-12-31" and x["member"] == "MON" for x in r.log)


def test_rank_and_z_known_answers():
    assert DM.rank_z(0.5, [1.0, 2.0, 3.0, 4.0])[0] == 1 and DM.rank_z(2.5, [1.0, 2.0, 3.0, 4.0])[0] == 3 and DM.rank_z(9.0, [1.0, 2.0, 3.0, 4.0])[0] == 5
    z = DM.rank_z(0.5, [1.0, 2.0, 3.0, 4.0])[1]
    assert abs(z - (0.5 - 2.5) / np.std([1, 2, 3, 4], ddof=1)) < 1e-12 and abs(z + 1.5491933384829668) < 1e-12
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: ddof = 0
        assert abs(z - (0.5 - 2.5) / np.std([1, 2, 3, 4], ddof=0)) < 1e-12
    assert DM.all_better_than([0.4, 0.45, 0.46], 0.46) == 2  # равное медиане — не лучше


def test_bad_regime_ruler_is_not_circular():
    assert list(inspect.signature(DM.bad_year).parameters) == ["m17_year", "ref_median", "ratio"]  # ENS.K и полный набор в пороге не участвуют
    assert DM.bad_year(0.89, 0.80) and not DM.bad_year(0.88, 0.80) and not DM.bad_year(0.7, 0.80)
    A = pd.DataFrame({"b": [1, 2, 3], "M17_dev": [0.45, 0.47, 0.46], **{f"M17_{Y}": [0.85, 0.89, 0.90] if Y == 2020 else [0.3, 0.3, 0.3] for Y in DM.YEARS}})
    ref = pd.DataFrame({"M17_dev": [0.44, 0.46, 0.48], **{f"M17_{Y}": [0.8] * 3 if Y == 2020 else [0.31] * 3 for Y in DM.YEARS}})
    F = MS.flag_columns(A, ref)
    assert list(F["лучше_медианы_BAG"]) == [1, 0, 0]  # медиана BAG 0,46, строго
    assert list(F["плохо_А_2020"]) == [0, 1, 1]  # порог 0,88 по медиане BAG
    assert list(F["плохо_Б_2020"]) == [0, 0, 0]  # порог 1,1 × 0,89 по своей семье
    assert list(F["хуже_медианы_BAG_2020"]) == [1, 1, 1] and list(F["плохо_А_2019"]) == [0, 0, 0]


def test_accept_rule_each_condition_is_needed():
    r2 = {"а": True, "б": True, "в": True, "г": True, "д": True}
    ok = dict(cond_r2=r2, no2020=0.4, half_pct=-0.5, n_better_median=16, n_singles=16, ctrl_gain=-13.0, gain=7.0)
    assert DM.accept(**ok)["принято"]
    for change in ({"cond_r2": {**r2, "г": False}}, {"cond_r2": {**r2, "д": None}}, {"no2020": -0.01}, {"no2020": 0.0}, {"half_pct": 1.2}, {"half_pct": -1.2}, {"n_better_median": 15}, {"ctrl_gain": 3.5}):
        assert not DM.accept(**{**ok, **change})["принято"], change
    assert DM.accept(**{**ok, "half_pct": -1.0})["половины_≤1%"]
    assert abs(DM.half_diff(0.45, 0.44, 0.5) - 2.0) < 1e-12


def test_share_2020_known_answers():
    from models_v2.gl3v.lgbm_h22mo import outputs as O
    d = pd.date_range("2019-12-30", periods=6, freq="D")
    D = pd.DataFrame({"ticker": ["A"] * 6 + ["B"] * 6, "date": list(d) * 2, "rv": np.full(12, 1.0)})
    base = np.full(12, 2.0)
    in20 = (D["date"].dt.year == 2020).to_numpy()
    only20, only19 = np.where(in20, 1.0, 2.0), np.where(in20, 2.0, 1.0)
    assert abs(O.share_2020(D, only20, base) - 100.0) < 1e-9 and abs(O.share_2020(D, only19, base)) < 1e-9
    both = np.where(in20, 1.0, 1.5)
    gain = O._ql(D["rv"], base) - O._ql(D["rv"], both)
    assert abs(O.share_2020(D, both, base) - 100 * gain[in20].sum() / gain.sum()) < 1e-9  # одинаковое число строк у бумаг: веса равны
    assert 0.0 < O.share_2020(D, both, base) < 100.0
    assert np.isnan(O.share_2020(D, base, base))  # разности нет — доли нет
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: все строки отнесены к 2020 году
        assert abs(O.share_2020(D, both, base) - 100.0) < 1e-9


def test_known_answers_are_declared_before_count():
    assert MS.KNOWN["ENS.K"] == 0.434424 and MS.KNOWN["BAG"] == 0.459742 and MS.TOL == 5e-7
    assert MS.FAM["MON"][1] == 0.0 and MS.FAM["F3"][1] == 1.0  # вес F3: 0 у «только MON», 1 у контроля
