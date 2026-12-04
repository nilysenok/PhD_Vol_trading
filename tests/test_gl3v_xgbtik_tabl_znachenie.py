"""tabl: известные ответы на синтетике — статистики параметров, диапазоны, угол сетки, коэффициенты опоры, единица счёта, неполная версия, сравнение с общей моделью.

Диапазоны таблицы 2.6 и значения синтетики описаны в `test_gl3v_xgbtik_tabl_helpers` (ответ посчитан вручную: max_depth, ничья, углы).
"""
from __future__ import annotations

import statistics

import pytest
import test_gl3v_xgbtik_tabl_helpers as H
from test_gl3v_xgbtik_tabl_helpers import world  # noqa: F401  (фикстура)

CSV, KOEF, MD = "TABL_GIPERPARAMETRY_TIK__T12_15_T2p.csv", "KOEF_OPORY_TIK__T12_15_T2p.csv", "TABL_GIPERPARAMETRY_TIK__T12_15_T2p.md"


def test_known_answer_depth_and_trees(world):
    f = H.build(world)
    r = H.pick(f[CSV], "max_depth", "h1")
    assert (r["значения: мин"], r["значения: макс"], r["самое частое значение"], r["с ним единиц"], r["всего единиц"], r["единица счёта"]) == ("3", "8", "4", "4", "9", "якорь")
    r = H.pick(f[CSV], "n_estimators", "h1")
    assert (r["значения: мин"], r["значения: макс"], r["самое частое значение"], r["с ним единиц"]) == ("500", "2000", "500", "4")
    r = H.pick(f[CSV], "max_depth", "h5")
    assert (r["значения: мин"], r["значения: макс"], r["самое частое значение"], r["с ним единиц"]) == ("3", "3", "3", "9")
    r = H.pick(f[CSV], "learning_rate", "h1")
    assert (r["значения: мин"], r["значения: макс"], r["самое частое значение"], r["с ним единиц"]) == ("0.01", "0.1", "0.05", "4")


def test_tie_takes_smaller_value(world):
    r = H.pick(H.build(world)[CSV], "max_depth", "h22")  # 6 ×4 и 4 ×4
    assert r["самое частое значение"] == "4" and r["с ним единиц"] == "4"


def test_all_inside_includes_boundaries(world):
    f = H.build(world)
    assert "**Все значения внутри диапазонов таблицы 2.6: да** (27 из 27 пар" in f[MD]
    assert all(r["все внутри диапазона"] == "да" for r in H.rows_of(f[CSV])[:24])
    assert H.rows_of(f[CSV])[-1]["внутри диапазона (единиц)"] == "27"


def test_value_outside_range_is_flagged_no(world, tmp_path):
    def edit(m):
        if (m["h"], m["year"]) == (22, 2020):
            m["params"] = {**m["params"], "max_depth": 9}
    H.write_cells(tmp_path / "bad", edit=edit)
    f = H.build(world, root=tmp_path / "bad")
    assert "**Все значения внутри диапазонов таблицы 2.6: нет** (26 из 27 пар); вне: h22 2020." in f[MD]
    r = H.pick(f[CSV], "max_depth", "h22")
    assert (r["внутри диапазона (единиц)"], r["все внутри диапазона"]) == ("8", "нет")
    assert H.pick(f[CSV], "learning_rate", "h22")["все внутри диапазона"] == "да"
    assert H.rows_of(f[CSV])[-1]["все внутри диапазона"] == "нет"
    assert "сетка не определена" in f[MD]  # значение не из сетки: файлы сеток не подошли, проект строится, а не падает


def test_six_decimals_are_not_truncated(world, tmp_path):
    def edit(m):
        if (m["h"], m["year"]) == (5, 2017):
            m["params"] = {**m["params"], "min_child_weight": 33.681722}
    H.write_cells(tmp_path / "bad", edit=edit)
    r = H.pick(H.build(world, root=tmp_path / "bad")[CSV], "min_child_weight", "h5")
    assert r["значения: мин"] == "33.681722" and r["значения: макс"] == "50"


def test_n_estimators_outside_range_is_flagged(world, tmp_path):
    def edit(m):
        if (m["h"], m["year"]) == (5, 2017):
            m["n_estimators"] = 96
    H.write_cells(tmp_path / "bad", edit=edit)
    f = H.build(world, root=tmp_path / "bad")
    assert H.pick(f[CSV], "n_estimators", "h5")["все внутри диапазона"] == "нет"


def test_corner_and_edge_counters(world):
    md = H.build(world)[MD]
    assert "выбрана в 12 из 27 пар (h, якорь) (h1: 3 из 9, h5: 9 из 9, h22: 0 из 9)" in md
    assert "n_estimators = 500 (нижняя граница) — в 22 из 27; обе вместе — 11." in md
    assert "точка 1 файла `setka.csv`" in md and "сетка из 4 точек × 5 значений" in md


def test_coefficients_mean_and_sd_by_tickers(world):
    rows = {(r["h"], r["якорь"], r["коэффициент"]): r for r in H.rows_of(H.build(world)[KOEF])}
    r = rows[("5", "2019", "ln d0")]
    assert (r["бумаг"], float(r["среднее"])) == ("17", pytest.approx(0.3 + 0.08 + 0.002, abs=1e-6))
    assert float(r["sd (ddof 1)"]) == pytest.approx(H.SD_STEP, abs=1e-6)
    r = rows[("22", "2025", "const")]
    assert float(r["среднее"]) == pytest.approx(-2.0 + 0.08 + 0.008, abs=1e-6)
    assert rows[("1", "2019", "n_train")]["среднее"] == f"{statistics.fmean(1000 + 10 * i + 200 for i in range(17)):.6f}"


def test_coefficients_of_each_anchor_are_separate(world):
    rows = {(r["h"], r["якорь"], r["коэффициент"]): float(r["среднее"]) for r in H.rows_of(H.build(world)[KOEF])}
    assert rows[("1", "2025", "ln w0")] - rows[("1", "2017", "ln w0")] == pytest.approx(0.008, abs=1e-6)


def test_ticker_without_base_is_excluded_from_mean(world, tmp_path):
    def edit(m):
        if m["ticker"] == H.TICKERS[3] and (m["h"], m["year"]) == (1, 2019):
            m["har_final"] = None
    H.write_cells(tmp_path / "bad", edit=edit)
    rows = {(r["h"], r["якорь"], r["коэффициент"]): r for r in H.rows_of(H.build(world, root=tmp_path / "bad")[KOEF])}
    r = rows[("1", "2019", "ln d0")]
    want = statistics.fmean(0.3 + 0.01 * i + 0.002 for i in range(17) if i != 3)
    assert r["бумаг"] == "16" and float(r["среднее"]) == pytest.approx(want, abs=1e-6)


def test_wrong_number_of_coefficients_is_error(world, tmp_path):
    H.write_cells(tmp_path / "bad", edit=lambda m: m.update(har_final=m["har_final"] + [0.0]))
    with pytest.raises(ValueError, match="коэффициентов"):
        H.build(world, root=tmp_path / "bad")


def test_not_common_stage_counts_cells(world, tmp_path):
    def edit(m):
        m["common"] = False
        m["n_estimators"] = 500 + 250 * (H.TICKERS.index(m["ticker"]) % 3)
    H.write_cells(tmp_path / "own", edit=edit)
    f = H.build(world, root=tmp_path / "own")
    r = H.pick(f[CSV], "n_estimators", "h5")
    assert (r["единица счёта"], r["всего единиц"], r["значения: макс"]) == ("ячейка (бумага × якорь)", "153", "1000")
    assert "свой у каждой бумаги" in f[MD] or "свои у каждой бумаги" in f[MD]


def test_common_flag_with_different_tickers_is_error(world, tmp_path):
    H.write_cells(tmp_path / "bad", edit=lambda m: m.update(n_estimators=500 + 250 * (H.TICKERS.index(m["ticker"]) % 2)))
    with pytest.raises(ValueError, match="точка не общая"):
        H.build(world, root=tmp_path / "bad")


def test_missing_cell_is_error(world):
    (world["root"] / "T12_15" / f"{H.TICKERS[0]}_h5_2020.json").unlink()
    with pytest.raises(FileNotFoundError, match="нет 1 ячеек"):
        H.build(world)


def test_cell_of_other_ticker_is_error(world):
    p = world["root"] / "T12_15" / f"{H.TICKERS[0]}_h1_2017.json"
    import json
    p.write_text(json.dumps({**json.loads(p.read_text()), "ticker": H.TICKERS[1]}))
    with pytest.raises(ValueError, match="мета не той ячейки"):
        H.build(world)


def test_inputs_and_base_of_t15_stage(world):
    md = H.build(world)[MD]
    assert "25: собственные признаки бумаги (23) + w0 + m0" in md
    assert "МНК ln RV_{t+h} на константу и ln d0 (RV дня t), ln w0 (среднее RV дней t−4…t), ln m0 (среднее RV дней t−21…t)" in md
    assert "exp(ŷ + 0.25·s²)" in md and "на обучающей части итоговой модели якоря" in md
    assert "число листьев на модель | не сохранено" in md and "17 × 9 = 153 на горизонт" in md and "— 459" in md


def test_inputs_count_mismatch_is_error(world, tmp_path):
    H.write_cells(tmp_path / "bad", edit=lambda m: m.update(n_features=24))
    with pytest.raises(ValueError, match="в мете 24 входов"):
        H.build(world, root=tmp_path / "bad")


def test_saved_leaves_in_meta_need_a_table_update(world, tmp_path):
    H.write_cells(tmp_path / "bad", edit=lambda m: m.update(n_leaves=7))
    with pytest.raises(NotImplementedError):
        H.build(world, root=tmp_path / "bad")


def test_comparison_row_is_copied_from_general_table(world):
    rows = {(r["показатель"], r["h"]): r for r in H.rows_of(H.build(world)["TABL_SRAVNENIE_TIK__T12_15_T2p.csv"])}
    assert rows[("max_depth", "5")]["общая модель"] == "max_depth-5" and rows[("max_depth", "5")]["версия общей модели"] == "V5"
    assert rows[("max_depth", "1")]["по тикерам"] == "3–8; чаще всего 4"
    assert rows[("число входов", "22")]["по тикерам"].startswith("25:")
