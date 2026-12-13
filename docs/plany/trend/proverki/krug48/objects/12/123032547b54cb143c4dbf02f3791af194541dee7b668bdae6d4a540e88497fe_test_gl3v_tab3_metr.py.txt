"""Р4-TAB3: известный ответ RMSE/MAE на синтетике и мутанты (RMSE по ln RV, разные ключи у моделей, число вписано в генератор)."""
import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.tab3 import calc, chk, load, metr, spec

RV = np.array([1e-4, 2e-4, 4e-4])


def test_rmse_mae_known_answer_one_seed():
    F = np.array([[2e-4], [2e-4], [1e-4]])  # ошибки RV − F: −1e-4, 0, +3e-4
    assert metr.rmse(RV, F) == pytest.approx(1e4 * math.sqrt((1e-8 + 0 + 9e-8) / 3), rel=1e-12)
    assert metr.mae(RV, F) == pytest.approx(1e4 * (1e-4 + 0 + 3e-4) / 3, rel=1e-12)


def test_seeds_are_averaged_in_losses_not_in_forecast():
    F = np.column_stack([RV + 1e-4, RV - 3e-4])  # квадраты 1e-8 и 9e-8, модули 1e-4 и 3e-4 в каждой строке
    assert metr.rmse(RV, F) == pytest.approx(1e4 * math.sqrt((1e-8 + 9e-8) / 2), rel=1e-12)  # не √ от квадрата среднего прогноза (было бы 1e-4)
    assert metr.mae(RV, F) == pytest.approx(1e4 * (1e-4 + 3e-4) / 2, rel=1e-12)


def test_mutation_rmse_on_ln_rv_is_caught():
    """Мутант «RMSE по ln RV»: на тех же рядах число совсем другое, известный ответ его отвергает."""
    F = np.array([[2e-4], [2e-4], [1e-4]])
    known = 1e4 * math.sqrt(1e-7 / 3)
    assert not math.isclose(metr.rmse_log(RV, F), known, rel_tol=0.1)
    assert metr.rmse(RV, F) == pytest.approx(known, rel=1e-12)


def _frame(keys, f):
    d = pd.DataFrame({"date": pd.to_datetime([k[0] for k in keys]), "ticker": [k[1] for k in keys], "rv": [k[2] for k in keys], "f": f})
    return d


def test_common_keys_and_mutation_different_keys():
    a = _frame([("2019-01-02", "A", 1e-4), ("2019-01-03", "A", 5e-4), ("2019-01-04", "A", 2e-4)], [2e-4, 5e-4, 2e-4])
    b = _frame([("2019-01-02", "A", 1e-4), ("2019-01-04", "A", 2e-4)], [3e-4, 2e-4])
    keys, F = metr.align({"a": [a], "b": [b]})
    assert len(keys) == 2 and F["a"].shape == (2, 1) and F["b"].shape == (2, 1)
    # мутант: каждая модель на своих ключах — число ключей и RMSE у модели a меняются
    own = metr.rmse(a["rv"].to_numpy(), a[["f"]].to_numpy())
    assert own != pytest.approx(metr.rmse(keys["rv"].to_numpy(), F["a"]))
    rows = [{"модель": m, "h": 1, "метрика": "x", "значение": 1.0, "n_ключей": n, "ряд": "s", "кл": "k", "версия": "v", "статус": "посчитано"}
            for m, n in (("HAR-J", 3), ("XGBoost", 2))]
    assert any("разное число ключей" in s for s in calc.same_version_check(_complete(rows)))


def _complete(rows):
    """Добавить недостающие (модель, h) — проверка версий смотрит все 7 × 3 клеток; нужны только ключи разных n."""
    have = {(r["модель"], r["h"]) for r in rows}
    extra = [{"модель": m, "h": h, "метрика": "x", "значение": None, "n_ключей": None, "ряд": "", "кл": "", "версия": "", "статус": "ждёт"}
             for m in spec.MODELS for h in spec.HS if (m, h) not in have]
    return rows + extra


def test_mutation_different_value_key_mismatch_in_rv_is_refused():
    a = _frame([("2019-01-02", "A", 1e-4)], [2e-4])
    b = _frame([("2019-01-02", "A", 9e-4)], [2e-4])
    with pytest.raises(metr.KeyMismatch):
        metr.align({"a": [a], "b": [b]})


def test_one_version_for_all_metrics_is_checked():
    rows = [{"модель": "HAR-J", "h": 1, "метрика": met, "значение": 1.0, "n_ключей": 5, "ряд": s, "кл": "KL1", "версия": "v", "статус": "посчитано"}
            for met, s in (("QLIKE (М17)", "S1"), ("RMSE ×10⁴", "S2"), ("MAE ×10⁴", "S1"))]  # мутант: другая версия под RMSE
    assert any("HAR-J h=1: версий 2" in s for s in calc.same_version_check(_complete(rows)))


def test_mutation_number_typed_into_generator_is_caught():
    assert chk.scan_source("x = 0.3737\n")
    assert chk.scan_source("y = 'цель 0,821 достигнута'\n")
    assert not chk.scan_source("z = 1e-9\nw = 0.99\n")


def test_real_generator_has_no_typed_numbers():
    assert chk.scan_package() == []


def test_reader_refuses_rows_after_2025(tmp_path):
    p = tmp_path / "x.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2025-12-30", "2026-01-05", "2026-03-10"]), "ticker": ["A"] * 3, "rv": [1e-4] * 3, "f": [1e-4] * 3}).to_parquet(p)
    (fr,) = load.read_frames(p)
    assert fr["date"].max() == pd.Timestamp("2025-12-30") and len(fr) == 1
