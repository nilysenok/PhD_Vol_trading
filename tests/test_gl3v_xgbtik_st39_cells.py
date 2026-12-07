"""st39 (ИТ-Л3): страховка якоря `check_train` и ключ cтупеней period2 на синтетике (синтетический мир st35: панель 2014–2020, ряд опоры p1). Якорь здесь 2018 — функции принимают год (боевой якорь 2026).
Мутанты (пойманы): «якорь обучен на строках с целью в прогнозном году» (итоговая модель — граница на год вперёд; в пул настройки попала строка с целью в валидационном году); «валидация вне года Y−1».
Известный ответ: на штатных окнах (`windows.split`) страховка проходит и у общих деревьев всех бумаг."""
from __future__ import annotations

import numpy as np
import pytest
from test_gl3v_xgbtik_st35_helpers import COLS, STAGE, TICKERS, reg, world  # noqa: F401  (фикстуры world, reg)

from models_v2.gl3v.xgbtik import st29_cell as C, st29_group as G, st39_cells as K, windows

H5, YEAR = 5, 2018


@pytest.fixture(autouse=True)
def cols(monkeypatch, reg):  # noqa: F811
    monkeypatch.setattr(C, "cols_for", lambda *a, **k: list(COLS))
    monkeypatch.setattr(G, "cols_for", lambda *a, **k: list(COLS))


def groups(world):  # noqa: F811
    return G.setup_all(world.full[H5], STAGE["gtune"], H5, YEAR, None, TICKERS)


def test_check_train_passes_on_standard_windows(world):  # noqa: F811
    cs = groups(world)
    assert sum(int(c.fin.sum()) for c in cs.values()) > 100
    K.check_train(cs, H5, YEAR)


def test_mutant_final_train_with_forecast_year_targets_is_caught(world, monkeypatch):  # noqa: F811
    orig = windows.split

    def mutant(date, tp, year, window):
        m = orig(date, tp, year, window)
        m["final_train"] = (tp.to_numpy() < np.datetime64(windows.jan1(year + 1)))  # итоговая модель видит цели прогнозного года (штатная страховка split обойдена)
        return m

    monkeypatch.setattr(windows, "split", mutant)
    cs = groups(world)
    with pytest.raises(AssertionError, match="итоговой модели"):
        K.check_train(cs, H5, YEAR)


def test_mutant_tune_pool_with_validation_year_targets_is_caught(world, monkeypatch):  # noqa: F811
    orig = windows.split

    def mutant(date, tp, year, window):
        m = orig(date, tp, year, window)
        m["tune_train"] = (tp.to_numpy() < np.datetime64(windows.jan1(year)))  # настройка обучена и на цели валидационного года
        return m

    monkeypatch.setattr(windows, "split", mutant)
    with pytest.raises(AssertionError, match="настройки"):
        K.check_train(groups(world), H5, YEAR)


def test_mutant_validation_outside_previous_year_is_caught(world, monkeypatch):  # noqa: F811
    orig = windows.split

    def mutant(date, tp, year, window):
        m = orig(date, tp, year, window)
        m["tune_val"] = m["tune_val"] | (date.to_numpy() >= np.datetime64(windows.jan1(year)))  # в валидацию попали строки прогнозного года
        return m

    monkeypatch.setattr(windows, "split", mutant)
    with pytest.raises(AssertionError, match="валидация"):
        K.check_train(groups(world), H5, YEAR)


def test_ctx_changes_with_matrix_and_opora_sha(tmp_path, monkeypatch):
    """Д5: подмена матрицы или ряда опоры period2 меняет контекст ключей; код st39 входит в ключ."""
    from models_v2.gl3v.xgbtik.st34_ryad import R31
    p = tmp_path / "m.parquet"
    p.write_bytes(b"one")
    monkeypatch.setattr(K, "MATRIX_P2", p)
    monkeypatch.setattr(K, "P2", tmp_path)
    for h in (1, 5, 22):
        R31.path("lxc62g", h, tmp_path).write_bytes(b"op%d" % h)
    a = K.make_ctx(["x"])
    p.write_bytes(b"two")
    b = K.make_ctx(["x"])
    R31.path("lxc62g", 5, tmp_path).write_bytes(b"other")
    c = K.make_ctx(["x"])
    assert a["matrix"] != b["matrix"] and a["code"] == b["code"] and set(a["opora"]) == {"lxc62g_h1", "lxc62g_h5", "lxc62g_h22"}
    assert c["opora"]["lxc62g_h5"] != b["opora"]["lxc62g_h5"] and c["opora"]["lxc62g_h1"] == b["opora"]["lxc62g_h1"]
