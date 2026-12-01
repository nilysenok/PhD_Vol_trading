"""Р5-PRESFIX: таблица 2.1 — название эмитента, не тип акции; таблица 2.8 — подпись центрального значения по факту (медиана выборов 2018–2021)."""
from __future__ import annotations

import csv
import math
import re

import pytest

from models_v2.gl3v.t2tab import src, t_data, t_hp

ISSUERS = {"AFLT": "Аэрофлот", "HYDR": "РусГидро", "RTKM": "Ростелеком", "MTLR": "Мечел", "OGKB": "ОГК-2", "PHOR": "ФосАгро", "LSRG": "ЛСР"}


def _csv(name: str) -> list:
    with open(src.OUT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_issuer_known_answer_and_cross_check_with_listing():
    assert t_data.issuer("сектор проекта: Транспорт; название — Аэрофлот (подтвердить)", "Аэрофлот", "AFLT") == "Аэрофлот"
    assert t_data.issuer("Телеком; Ростелеком (подтвердить)", "Ростел -ао", "RTKM") == "Ростелеком"
    assert t_data.issuer("Строительство; ЛСР (подтвердить)", "ЛСР ао", "LSRG") == "ЛСР"


def test_issuer_mutants_refuse():
    with pytest.raises(ValueError):  # название из биржевого списка не согласуется с примечанием
        t_data.issuer("Химия; ФосАгро (подтвердить)", "Фосфор ао", "PHOR")
    with pytest.raises(ValueError):  # в примечании нет названия
        t_data.issuer("Химия", "ФосАгро ао", "PHOR")


def test_real_table_21_has_issuer_names_without_share_type():
    rows = {r["ticker"]: r for r in _csv("2_1_vyborka.csv")}
    for t, nm in ISSUERS.items():
        assert rows[t]["company_fact"] == nm
        assert "SOSTAV_17.md п. 4" in rows[t]["fact_source"] and "подтвердить" in rows[t]["fact_source"]
    assert not [r["ticker"] for r in rows.values() if re.search(r"(\sао|-ао|\sап)$", r["company_fact"])]


def test_med_hp_known_answer_log_scale_and_integers():
    assert math.isclose(t_hp.med_hp([0.5, 0.2, 0.1, 0.4], "learning_rate"), math.sqrt(0.2 * 0.4), rel_tol=1e-12)
    assert t_hp.med_hp([4, 72, 7, 20], "num_leaves") == round(math.sqrt(7 * 20))
    assert t_hp.med_hp([0.6, 0.8, 0.7, 1.0], "subsample") == pytest.approx(0.75)  # линейная шкала


def test_center_label_says_median_of_2018_2021_only_when_equal():
    dev = [0.022, 0.0115, 0.0122, 0.0166]
    v = t_hp.med_hp(dev, "learning_rate")
    ok = t_hp.center_label(v, dev, "learning_rate")
    assert "медиана выборов шагов 2018–2021" in ok and "2022–2026" in ok
    bad = t_hp.center_label(v * 1.01, dev, "learning_rate")  # мутант: значение не медиана выборов
    assert "медиана выборов" not in bad and "не совпало" in bad
    assert t_hp.center_label(0.5, [], "learning_rate") == ""


def test_real_table_28_every_lightgbm_center_value_is_confirmed_median():
    rows = [r for r in _csv("2_8_gbm.csv") if r["model"] == "LightGBM" and "по годам 2018–2021" in r["actual"]]
    # число строк — из таблицы, не литерал выпуска: у каждой версии с выбором по годам («происхождение» = по годам шагов) подписаны все параметры, кроме n_estimators (там среднее по шагам)
    allrows = [r for r in _csv("2_8_gbm.csv") if r["model"] == "LightGBM"]
    by_year = {(r["h"], r["series_id"]) for r in allrows if r["parameter"] == "происхождение значений параметров" and r["actual"].startswith("по годам шагов")}
    hp = {b for _, b in t_hp.LGB_MAP} - {"n_estimators"}
    assert by_year, "ни у одной версии LightGBM нет выбора по годам — проверка ничего не охватила"
    assert len(rows) == sum(1 for r in allrows if (r["h"], r["series_id"]) in by_year and r["parameter"] in hp)
    assert all("медиана выборов шагов 2018–2021" in r["actual"] for r in rows)
    assert not [r for r in _csv("2_8_gbm.csv") if "не совпало с медианой" in r["actual"]]
    assert not [r for r in _csv("2_8_gbm.csv") if "по годам 2017/18" in r["actual"]]
