"""xgbtik st17 (лист Л3): задачи запуска (только h5 и h22, Т20м и Т20мс — только h22, 17 бумаг, якоря 2017–2025), фильтр М17 в dev-оценке."""
from __future__ import annotations

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, st17_ocenka, st17_run as R, st17_stages as S


def test_tasks_cover_17_tickers_nine_anchors_and_only_h5_h22():
    for st, hs in (("T20g_5", (5, 22)), ("T12_20g", (5, 22)), ("T20m_5", (22,)), ("T12_20m", (22,)), ("T12_20ms", (22,))):
        tasks = R.order(st, consts.ANCHORS)
        assert len(tasks) == len(data.TICKERS) * len(consts.ANCHORS) * len(hs) == 17 * 9 * len(hs)
        assert {t[2] for t in tasks} == set(hs) and 1 not in {t[2] for t in tasks} and len(set(tasks)) == len(tasks)
    assert R.DEV == [2017, 2018, 2019, 2020, 2021] and R.REST == [2022, 2023, 2024, 2025]
    first = R.order("T20g_5", R.DEV)
    assert [t[3] for t in first] == sorted(t[3] for t in first)  # сначала якоря по возрастанию: общий выбор видит только прошлое


def test_only_m17_rows_are_kept_in_dev_csv_rows():
    res = [("T12_20g", 5, "exp", "M17", 0.5), ("T12_20g", 5, "exp", "D1", 0.1), ("T12_20g", 22, "T2c30", "M17_2019", 0.9), ("T12_20g", 22, "T2c30", "M17", 0.6),
           ("T12_20g", 22, "T2c30", "god_2020", 1.3), ("T12_20g", 22, "T2c30", "bumaga_SBER", 0.2)]
    assert st17_ocenka.rows_m17(res) == [("T12_20g", 5, "exp", 0.5), ("T12_20g", 22, "T2c30", 0.6)]  # ни 2019, ни годы, ни бумаги в файл не попадают
    assert st17_ocenka.OUT.name == "OCENKA_dev_L3.csv" and st17_ocenka.OUT.parent.name == "krug_7" and S.ORDER[-1] == "T12_20ms"
