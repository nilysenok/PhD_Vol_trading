"""xgbtik: выбор точки сетки и поправки — закрытие мутантов V1, V2, V3, V7, V9, V11 из VERIFY_TIK.md п. 6.

Боевой код не меняется. Часть тестов подменяет `cell._train` фиктивным бустером с заданными прогнозами (известный ответ),
V3 дополнительно — реальным обучением. Мутант = копия пакета с одной заменой (`H.mutant`; фрагмент не найден — тест падает).
"""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import cell as C0, store as S0, windows
from models_v2.gl3v.xgbtik.consts import EPS

DF = H.panel(seed=5)
D_POINT = {3: -0.6, 4: 0.7}  # max_depth точки -> сдвиг ln-прогноза на валидации: точка 0 занижает, точка 1 завышает
WOBBLE = 0.1  # знакопеременная добавка: остатки модели настройки не постоянны (s² > 0)


def geometry():
    """Окна и ln RV ячейки (BBB, T1, h5, 2018) — как строит run_cell; независимая копия логики."""
    df = DF[DF["ticker"] == "BBB"]
    df = df[df["y5"].notna()].reset_index(drop=True)
    rv = df["y5"].to_numpy(dtype=float)
    m = windows.split(df["date"], df["tp5"], 2018, None)
    return rv, np.log(rv + EPS), m


def qlike(rv, yh):
    r = rv / np.exp(yh)
    return float(np.mean(r - np.log(r) - 1.0))


class Fake:
    """Фиктивный бустер: настроечный отдаёт ln RV + сдвиг точки (на валидации), итоговый — нули."""

    def __init__(self, final, d, yva, n_val):
        self.final, self.d, self.yva, self.n_val = final, d, yva, n_val

    def predict(self, dm, iteration_range=None):
        n = dm.num_row()
        if self.final or n != self.n_val:
            return np.zeros(n)
        return self.yva + self.d + WOBBLE * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)


def run_fake(c):
    """Запуск ячейки с фиктивными бустерами; возвращает (строки, мета, число строк каждого обучения)."""
    rv, y, m = geometry()
    n_val, n_fin, n_tr = int(m["tune_val"].sum()), int(m["final_train"].sum()), int(m["tune_train"].sum())
    assert len({n_val, n_fin, n_tr, int(m["test"].sum())}) == 4  # размеры окон различимы
    rows = []

    def fake_train(point, dtr, rounds, n_jobs):
        rows.append(dtr.num_row())
        return Fake(dtr.num_row() == n_fin, D_POINT[int(point["max_depth"])], y[m["tune_val"]], n_val)

    with mock.patch.object(c, "_train", fake_train):
        out, meta = H.run(c, DF)
    return out, meta, rows


def fixture_curve():
    """Известный ответ: на валидации MSE ниже у точки 0, QLIKE ниже у точки 1 (проверяется здесь же)."""
    rv, y, m = geometry()
    yv, rvv = y[m["tune_val"]], rv[m["tune_val"]]
    w = WOBBLE * np.where(np.arange(len(yv)) % 2 == 0, 1.0, -1.0)
    yh = [yv + D_POINT[3] + w, yv + D_POINT[4] + w]
    mse = [float(np.mean((yv - h) ** 2)) for h in yh]
    ql = [qlike(rvv, h) for h in yh]
    assert mse[0] < mse[1] and ql[1] < ql[0]
    return ql


def chooses_qlike(c):
    """V1: выбрана точка с минимальным QLIKE (1), а не с минимальным MSE (0); значение — известный QLIKE."""
    ql = fixture_curve()
    _, meta, _ = run_fake(c)
    assert meta["point"] == 1, meta["point"]
    assert meta["qlike_val_best"] == pytest.approx(ql[1], rel=1e-6)


def chooses_min(c):
    """V2: выбран минимум кривой, не максимум."""
    ql = fixture_curve()
    _, meta, _ = run_fake(c)
    curve = [q for _, _, q in meta["qlike_val"]]
    assert meta["qlike_val_best"] == min(curve) < max(curve)
    assert meta["qlike_val_best"] == pytest.approx(min(ql), rel=1e-6)


def final_on_val_year(c):
    """V3: итоговая модель обучена на строках итогового окна (включая валидационный год); подмена валидационного года
    меняет её прогноз (реальное обучение, одна точка, одно n — выбор не зависит от подмены)."""
    _, meta, rows = run_fake(c)
    assert rows[-1] == meta["n_train_final"] and meta["n_train_final"] > meta["n_train_tune"]
    grid = [H.GRID[0]]
    base = c.run_cell(DF, "T1", "BBB", 5, 2018, H.COLS, grid, n_jobs=1, _test_ns=(4,))[0]
    d = DF.copy()
    val = (d["ticker"] == "BBB") & (d["date"].dt.year == 2017) & (d["tp5"] < pd.Timestamp(2018, 1, 1))
    d.loc[val, "y5"] = d.loc[val, "y5"] * 5.0
    alt = c.run_cell(d, "T1", "BBB", 5, 2018, H.COLS, grid, n_jobs=1, _test_ns=(4,))[0]
    assert not np.array_equal(base["yhat"], alt["yhat"]), "итоговая модель не видит валидационный год"


def s2_is_ddof1(c):
    """V9: на малой выборке s² с ddof = 1; на уровне ячейки s²-обуч = var(ddof=1) остатков итоговой модели (нулевого прогноза)."""
    assert c._var(np.ones(3), np.array([0.0, 1.0, 2.0]), np.zeros(3)) == pytest.approx(1.0)  # ddof=0 дал бы 2/3
    assert c._var(np.array([1.0, 1.0, 0.0]), np.array([0.0, 2.0, 99.0]), np.zeros(3)) == pytest.approx(2.0)  # rv<=0 исключена
    assert np.isnan(c._var(np.array([1.0]), np.array([5.0]), np.zeros(1)))
    rv, y, m = geometry()
    _, meta, _ = run_fake(c)
    assert meta["s2_tr"] == pytest.approx(float(np.var(y[m["final_train"]], ddof=1)), rel=1e-12)


def s2_val_from_tuned(c):
    """V11: s²-вал — остатки модели настройки выбранной точки (ln RV − (ln RV + сдвиг ± добавка)), а не итоговой модели."""
    rv, y, m = geometry()
    n = int(m["tune_val"].sum())
    resid = -(D_POINT[4] + WOBBLE * np.where(np.arange(n) % 2 == 0, 1.0, -1.0))
    _, meta, _ = run_fake(c)
    assert meta["s2_val"] == pytest.approx(float(np.var(resid, ddof=1)), rel=1e-9)
    assert meta["s2_val"] < 0.1 and float(np.var(y[m["tune_val"]], ddof=1)) > meta["s2_val"]  # итоговый (нулевой) дал бы var(y)


def stages_separate(s, root):
    """V7: ячейки разных ступеней (одни бумага, h, год) лежат в разных файлах и не читаются друг у друга из кэша."""
    assert s.paths("T1", "SBER", 5, 2017, root)[0] != s.paths("T3a", "SBER", 5, 2017, root)[0]
    meta = {"ticker": "SBER", "h": 5, "year": 2017}
    s.save(pd.DataFrame({"x": [1.0]}), {**meta, "stage": "T1"}, "k1", root)
    assert not s.is_done("T3a", "SBER", 5, 2017, "k1", root)  # ступень T3a не готова
    s.save(pd.DataFrame({"x": [2.0]}), {**meta, "stage": "T3a"}, "k3", root)
    assert s.is_done("T1", "SBER", 5, 2017, "k1", root) and s.is_done("T3a", "SBER", 5, 2017, "k3", root)
    assert pd.read_parquet(s.paths("T1", "SBER", 5, 2017, root)[0])["x"].tolist() == [1.0]


def test_v1_selects_by_qlike():
    chooses_qlike(C0)


def test_v1_mutant_mse_caught(tmp_path):
    pkg = H.mutant(tmp_path, "cell.py", "curve.append((i, n, _qlike(rv[va], yh)))", "curve.append((i, n, float(np.mean((y[va] - yh) ** 2))))")
    with pytest.raises(AssertionError):
        chooses_qlike(H.mod(pkg, "cell"))


def test_v2_selects_min():
    chooses_min(C0)


def test_v2_mutant_max_caught(tmp_path):
    pkg = H.mutant(tmp_path, "cell.py", "bi, bn, bq = min(curve,", "bi, bn, bq = max(curve,")
    with pytest.raises(AssertionError):
        chooses_min(H.mod(pkg, "cell"))


def test_v3_final_model_sees_val_year():
    final_on_val_year(C0)


def test_v3_mutant_final_without_val_caught(tmp_path):
    pkg = H.mutant(tmp_path, "cell.py", "bst = _train(best, _dm(df[fin], cols, y[fin]), bn, n_jobs)",
                   "bst = _train(best, _dm(df[tr], cols, y[tr]), bn, n_jobs)")
    with pytest.raises(AssertionError):
        final_on_val_year(H.mod(pkg, "cell"))


def test_v7_stages_do_not_share_cache(tmp_path):
    stages_separate(S0, tmp_path)


def test_v7_mutant_no_stage_in_path_caught(tmp_path):
    pkg = H.mutant(tmp_path, "store.py", 'base = root / stage / f"{ticker}_h{h}_{year}"', 'base = root / f"{ticker}_h{h}_{year}"')
    with pytest.raises(AssertionError):
        stages_separate(H.mod(pkg, "store"), tmp_path / "cells")


def test_v9_s2_ddof1():
    s2_is_ddof1(C0)


def test_v9_mutant_ddof0_caught(tmp_path):
    pkg = H.mutant(tmp_path, "cell.py", "np.var((y - yhat)[ok], ddof=1)", "np.var((y - yhat)[ok], ddof=0)")
    with pytest.raises(AssertionError):
        s2_is_ddof1(H.mod(pkg, "cell"))


def test_v11_s2_val_from_tuned_model():
    s2_val_from_tuned(C0)


def test_v11_mutant_s2_val_final_caught(tmp_path):
    pkg = H.mutant(tmp_path, "cell.py", "s2_val = _var(rv[va], y[va], val_hat[(bi, bn)])",
                   "s2_val = _var(rv[va], y[va], bst.predict(_dm(df[va], cols), iteration_range=(0, bn)))")
    with pytest.raises(AssertionError):
        s2_val_from_tuned(H.mod(pkg, "cell"))
