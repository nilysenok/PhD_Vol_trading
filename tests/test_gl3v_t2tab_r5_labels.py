"""Р5-PRESFIX / Л19-Т: таблица 2.1 — название эмитента, не тип акции; таблица 2.8 — подпись центрального значения F2f по факту:
«медиана значений шагов 2018–2021 в метаданных ряда» (без утверждения о выборе по окну), происхождение значений шагов — из S4a / RG4 по файлам."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from models_v2.gl3v.t2tab import src, t_data, t_hp
from models_v2.gl3v.t3 import c2core

ISSUERS = {"AFLT": "Аэрофлот", "HYDR": "РусГидро", "RTKM": "Ростелеком", "MTLR": "Мечел", "OGKB": "ОГК-2", "PHOR": "ФосАгро", "LSRG": "ЛСР"}
F2F, MEDIAN = "T3c5.F2f", "медиана значений шагов 2018–2021 в метаданных ряда"
OLD = ("каждый выбран по своему окну", "по своему окну", "медиана выборов")
META = src.ROOT / "data/regen/gl3v/T3/T3c5.RG4f.full.h1.s42.json"
CHAIN = src.ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
S4A = str(src.ROOT / "docs/otchety/gl3v/T3/C1/S4_h1_S4a_Y{y}.json")
KEEP = ("colsample_bytree", "subsample", "reg_alpha", "reg_lambda")  # значение шага = winner S4a
RG = ("num_leaves", "min_child_samples", "learning_rate")  # значение шага = winner, пересчитанный RG4
LOG = ("num_leaves", "min_child_samples", "learning_rate", "reg_alpha", "reg_lambda")


def _csv(name: str) -> list:
    with open(src.OUT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _j(p):
    return json.loads(p.read_text(encoding="utf-8"))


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
    assert MEDIAN in ok and "2022–2026" in ok and not any(o in ok for o in OLD)  # о выборе «по окну» без происхождения — ни слова
    assert "winner" in t_hp.center_label(v, dev, "learning_rate", "s4a") and "пересчитанный RG4" in t_hp.center_label(v, dev, "learning_rate", "rg4")
    bad = t_hp.center_label(v * 1.01, dev, "learning_rate")  # мутант: значение не медиана значений шагов
    assert "медиана значений" not in bad and "не совпало" in bad
    assert t_hp.center_label(0.5, [], "learning_rate") == ""


def _cells() -> dict:
    return {r["parameter"]: r for r in _csv("2_8_gbm.csv") if r["series_id"] == F2F}


def test_real_table_28_every_lightgbm_center_value_is_confirmed_median():
    rows = [r for r in _csv("2_8_gbm.csv") if r["model"] == "LightGBM" and "по годам 2018–2021" in r["actual"]]
    # число строк — из таблицы, не литерал выпуска: у каждой версии с выбором по годам («происхождение» = по годам шагов) подписаны все параметры, кроме n_estimators (там среднее по шагам)
    allrows = [r for r in _csv("2_8_gbm.csv") if r["model"] == "LightGBM"]
    by_year = {(r["h"], r["series_id"]) for r in allrows if r["parameter"] == "происхождение значений параметров" and r["actual"].startswith("по годам шагов")}
    hp = {b for _, b in t_hp.LGB_MAP} - {"n_estimators"}
    assert by_year, "ни у одной версии LightGBM нет выбора по годам — проверка ничего не охватила"
    assert len(rows) == sum(1 for r in allrows if (r["h"], r["series_id"]) in by_year and r["parameter"] in hp)
    assert all(MEDIAN in r["actual"] for r in rows)
    assert not [r for r in _csv("2_8_gbm.csv") if any(o in c for c in r.values() for o in OLD)]  # выбор «по своему окну» файлами не подтверждён
    assert not [r for r in _csv("2_8_gbm.csv") if "не совпало с медианой" in r["actual"]]
    assert not [r for r in _csv("2_8_gbm.csv") if "по годам 2017/18" in r["actual"]]


# ---- Л19-Т (4): медиана и происхождение значений шагов F2f — пересчёт из названных json своим оракулом
def _median(vals, key):
    m = float(np.exp(np.median(np.log(vals)))) if key in LOG else float(np.median(vals))
    return round(m) if key in ("num_leaves", "min_child_samples") else m


def _f2f_problems(cells: dict, lr_coef: float = 0.5) -> list:
    """Нарушения ячеек HP F2f: центр = медиана значений шагов 2018–2021 из метаданных; происхождение (winner / RG4) и коэффициенты RG4 воспроизведены числом."""
    hy, ch = _j(META)["spec"]["hp_by_year"], _j(CHAIN)["spec"]["hp_by_year"]
    win = {y: _j(Path(S4A.format(y=y)))["winner"] for y in range(2018, 2022)}
    bad = []
    for k in (*KEEP, *RG):
        c = cells[k]
        a, vals = c["actual"], [hy[str(y)][k] for y in range(2018, 2022)]
        head = float(a.split(" ")[0])
        if not math.isclose(head, _median(vals, k), rel_tol=1e-5) or any(hy[str(y)][k] != head and not math.isclose(hy[str(y)][k], head, rel_tol=1e-5) for y in range(2022, 2027)):
            bad.append(f"{k}: центр {head} ≠ медиана значений шагов 2018–2021 {_median(vals, k)} (или шаги 2022–2026 ≠ медиане)")
        if MEDIAN not in a or any(o in a for o in OLD):
            bad.append(f"{k}: подпись центра")
        if any(hy[str(y)][k] != ch[str(y)][k] for y in range(2018, 2022)):
            bad.append(f"{k}: метаданные ряда ≠ chain_h1.json")
        s4a_ok = all(hy[str(y)][k] == win[y][k] for y in range(2018, 2022))
        rg4 = {"num_leaves": lambda w: max(4, int(round(w / 2))), "min_child_samples": lambda w: w * 2, "learning_rate": lambda w: w * 0.5}.get(k)
        rg4_ok = rg4 is not None and all(math.isclose(hy[str(y)][k], rg4(win[y][k]), rel_tol=1e-9) for y in range(2018, 2022))
        said_rg4 = "пересчитанный RG4" in a
        if (k in RG) != said_rg4 or (k in RG and not rg4_ok) or (k in KEEP and not s4a_ok) or (k in KEEP and "поле winner" not in a):
            bad.append(f"{k}: происхождение в ячейке (RG4: {said_rg4}) ≠ данным (winner: {s4a_ok}, RG4: {rg4_ok})")
        files = c["actual_source"]
        if any(f"S4_h1_S4a_Y{y}.json" not in files for y in range(2018, 2022)) or ("chain_h1.json" not in files or "c2core.py" not in files) == said_rg4:
            bad.append(f"{k}: источники происхождения не названы в actual_source")
    lr = cells["learning_rate"]["actual"]
    m = re.search(r"learning_rate×(\d+),(\d+)", lr)
    meas = {y: hy[str(y)]["learning_rate"] / win[y]["learning_rate"] for y in range(2018, 2022)}
    if not m or any(not math.isclose(float(f"{m[1]}.{m[2]}"), v, rel_tol=1e-9) for v in meas.values()) or not math.isclose(lr_coef, meas[2018], rel_tol=1e-9):
        bad.append(f"коэффициент learning_rate в ячейке {m and m[0]} ≠ измеренному {sorted(set(round(v, 9) for v in meas.values()))} (оракул {lr_coef})")
    mc = cells["min_child_samples"]["actual"]
    if "min_child_samples×2" not in mc or "num_leaves/2" not in mc or any(hy[str(y)]["min_child_samples"] != 2 * win[y]["min_child_samples"] for y in range(2018, 2022)):
        bad.append("коэффициенты RG4 min_child_samples×2 / num_leaves/2 не подтверждены")
    return bad


def test_f2f_center_and_origin_reproduced_from_named_files():
    assert _f2f_problems(_cells()) == []


def test_f2f_rg4_coefficients_are_real_code_numbers():  # коэффициенты — из кода RG4, не из текста ячейки
    p = c2core.RG["RG4"]({"num_leaves": 100, "min_child_samples": 10, "learning_rate": 0.2, "n_estimators": 10})
    assert (p["num_leaves"], p["min_child_samples"], p["learning_rate"]) == (50, 20, pytest.approx(0.1))
    assert c2core.RG["RG4"]({"num_leaves": 6, "min_child_samples": 1, "learning_rate": 0.2, "n_estimators": 1})["num_leaves"] == 4  # нижняя граница 4


def test_f2f_known_values():  # оракул не пуст: известные числа
    c = _cells()
    assert c["num_leaves"]["actual"].split(" ")[0] == "7" and c["min_child_samples"]["actual"].split(" ")[0] == "178"
    assert [_j(Path(S4A.format(y=y)))["winner"]["num_leaves"] for y in range(2018, 2022)] == [12, 17, 144, 8]


def _edit(par, old, new):
    cells = _cells()
    assert old in cells[par]["actual"] or old in cells[par]["actual_source"], (par, old)
    return {**cells, par: {**cells[par], "actual": cells[par]["actual"].replace(old, new)}}


@pytest.mark.parametrize("name,par,old,new", [
    ("lr_x025", "learning_rate", "learning_rate×0,5", "learning_rate×0,25"),
    ("старое_утверждение", "subsample", MEDIAN, "медиана выборов шагов 2018–2021, каждый выбран по своему окну"),
    ("S4a_вместо_RG4", "num_leaves", "пересчитанный RG4", "поле winner"),
    ("RG4_вместо_S4a", "reg_alpha", "поле winner", "пересчитанный RG4"),
    ("mcs_x3", "min_child_samples", "min_child_samples×2", "min_child_samples×3"),
])
def test_f2f_mutants_caught(name, par, old, new):
    assert _f2f_problems(_edit(par, old, new))


def test_f2f_mutant_center_not_median_and_missing_sources_caught():
    cells = _cells()
    assert _f2f_problems({**cells, "reg_lambda": {**cells["reg_lambda"], "actual": cells["reg_lambda"]["actual"].replace("0.421236", "0.5", 1)}})
    assert _f2f_problems({**cells, "colsample_bytree": {**cells["colsample_bytree"], "actual_source": cells["colsample_bytree"]["actual_source"].replace("S4_h1_S4a_Y2019.json", "S4_h1_S4a_Y2099.json")}})
    assert _f2f_problems({**cells, "learning_rate": {**cells["learning_rate"], "actual_source": cells["learning_rate"]["actual_source"].replace("chain_h1.json", "")}})
    assert _f2f_problems(_cells(), lr_coef=0.25)  # оракул с другим коэффициентом падает на реальных данных
