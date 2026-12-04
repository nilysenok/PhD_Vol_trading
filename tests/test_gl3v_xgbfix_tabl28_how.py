"""Проект таблицы 2.8, дополнение 04.12 (круг 2): графа «как получено» (по cfg.hp и карточкам), ES-потолок (сколько моделей упёрлись), состав модели, точные версии, md читается без кода.
Пересчёт потолка — независимый (свой обход json, а не `tabl28_how`); мутанты — подмена cfg.hp и режима."""
from __future__ import annotations

import glob
import importlib.util
import json
from pathlib import Path

import pandas as pd

from models_v2.gl3v.xgbfix import razl_data as D, tabl28_build as TB, tabl28_how as HW, tabl28_run as TR

ROOT = D.ROOT
H0 = {"max_depth": 6, "learning_rate": 0.04, "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 20, "reg_alpha": 0.1, "reg_lambda": 1.0, "gamma": 0.0}


def table() -> pd.DataFrame:
    return pd.read_csv(TR.OUT / TR.CSV, dtype=str, keep_default_na=False)


def how(T: pd.DataFrame, h: int, p: str) -> str:
    return T[(T["h"] == str(h)) & (T["параметр"] == p)].iloc[0][TB.COLS[12]]


def test_every_cell_has_how_and_card_path_exists():
    T = table()
    assert set(T[TB.COLS[12]]) <= {HW.INH, HW.CARD, HW.DEV, HW.RES, HW.NOSET} and (T[TB.COLS[12]] != "").all()
    assert TB.missing_sources(T) == []
    assert (T[T[TB.COLS[12]] != HW.NOSET][TB.COLS[13]].str.contains("/")).all()


def test_known_answers_by_cfg_hp_json_vs_h0_vs_stage():
    T = table()
    assert how(T, 1, "learning_rate") == how(T, 22, "reg_alpha") == HW.INH  # cfg.hp = json и значение равно params_h*.json
    assert how(T, 5, "learning_rate") == how(T, 5, "min_child_weight") == how(T, 5, "gamma") == HW.CARD  # cfg.hp = h0, значение равно HP-H0
    assert how(T, 1, "max_depth") == how(T, 5, "max_depth") == how(T, 22, "max_depth") == HW.DEV  # глубину изменила принятая ступень
    assert how(T, 1, "n_estimators") == HW.DEV and how(T, 5, "n_estimators") == HW.DEV and how(T, 22, "n_estimators") == HW.INH  # потолок 51 равен исходному n_estimators
    assert how(T, 5, "colsample_bylevel") == HW.NOSET and how(T, 22, "grow_policy / max_leaves") == HW.DEV
    for h in (1, 5, 22):
        assert how(T, h, "объективная функция") == HW.CARD and how(T, h, "число деревьев (факт по якорям)") == HW.RES


def test_how_mutants_cfg_hp_swapped_changes_label():
    cfg_json, cfg_h0 = {"hp": "json"}, {"hp": "h0"}
    oj = {"learning_rate": 0.0301377}
    assert HW.num_how(1, "learning_rate", cfg_json, {"learning_rate": 0.0301377}, oj, H0)[0] == HW.INH
    assert HW.num_how(1, "learning_rate", cfg_h0, {"learning_rate": 0.0301377}, oj, H0)[0] == HW.DEV  # не HP-H0 и не json-наследование: значение изменила ступень
    assert HW.num_how(5, "learning_rate", cfg_h0, {"learning_rate": 0.04}, oj, H0)[0] == HW.CARD
    assert HW.num_how(5, "learning_rate", cfg_json, {"learning_rate": 0.04}, oj, H0)[0] == HW.DEV  # json-спецификация с чужим числом — не «унаследовано»
    assert HW.trees_how(1, {"fixed": 120, "cap": 764, "hp": "json"}, {"n_estimators": 764})[0] == HW.DEV and HW.trees_how(22, {"fixed": None, "cap": 51, "hp": "json"}, {"n_estimators": 51})[0] == HW.INH


def own_count(h: int) -> tuple:
    fam = {1: "UPR8/UPR8.XG1.I120_*_s*.json", 5: "LEST/XG5/LEST.XG5.XL6_*_s*.json", 22: "UPR8/UPR8.XG22.L6_*_s*.json"}[h]
    seen = {}
    for f in sorted(glob.glob(str(D.R / fam))):
        j = json.loads(open(f, encoding="utf-8").read())
        lim = j["cfg"]["fixed"] or j["cfg"]["cap"]
        for m in j["models"]:
            seen.setdefault((m["anchor"], m["seed"]), (m["trees"], lim))
    return sum(1 for t, lim in seen.values() if t == lim), len(seen)


def test_cap_counts_independent_recount_h1_h5_h22():
    P = pd.read_csv(TR.OUT / TR.POT, encoding="utf-8")
    P = P[P["итоговая версия"] != HW.I5_ID].set_index("h")  # строка действующей I5 (h5) — в test_cap_count_i5_independent_recount
    got = {h: (int(P.loc[h, "моделей с числом деревьев = потолку"]), int(P.loc[h, "моделей (якорь × зерно)"])) for h in (1, 5, 22)}
    assert got == {h: own_count(h) for h in (1, 5, 22)} == {1: (27, 27), 5: (12, 27), 22: (15, 15)}
    assert "потолок" in P.loc[5, "пометка"] and "не выбрано данными" in P.loc[22, "пометка"] and "остановки нет" in P.loc[1, "пометка"]


def test_cap_count_i5_independent_recount_and_mutants(tmp_path):
    """Строка действующей `UPR8.XG5.I5` (потолок 200) в TABL_2_8_POTOLOK.csv: число и N — независимый пересчёт из служебных json ряда I5; мутанты «счёт по файлам XL6», «потолок не из cfg» и «строка пропущена» ловятся."""
    P = pd.read_csv(TR.OUT / TR.POT, encoding="utf-8")
    r = P[P["итоговая версия"] == HW.I5_ID]
    assert len(r) == 1 and int(r.iloc[0]["h"]) == 5 and r.iloc[0]["режим числа деревьев"] == "ранняя остановка, потолок" and (P["h"] == 5).sum() == 2
    seen, lim = {}, None
    for f in sorted(glob.glob(str(D.R / "UPR8/UPR8.XG5.I5_*_s*.json"))):
        j = json.loads(open(f, encoding="utf-8").read())
        lim = j["cfg"]["fixed"] or j["cfg"]["cap"]
        for m in j["models"]:
            seen.setdefault((m["anchor"], m["seed"]), m["trees"])
    k, n = sum(1 for t in seen.values() if t == lim), len(seen)
    assert (int(r.iloc[0]["моделей с числом деревьев = потолку"]), int(r.iloc[0]["моделей (якорь × зерно)"]), int(r.iloc[0]["потолок / фиксированное число"])) == (k, n, lim) and n == 27
    assert abs(float(r.iloc[0]["доля, %"]) - 100.0 * k / n) < 1e-9
    assert k > 0 and HW.pot_row(5, "I5", HW.I5_ID)[HW.POT_COLS[5]] == k
    assert HW.pot_row(5, "XL6", HW.I5_ID)[HW.POT_COLS[5]] != k  # мутант «счёт по рядам XL6» (12 из 27) даёт другое число
    src = Path(HW.__file__).read_text(encoding="utf-8")
    old = "lim = fixed or cap"
    assert src.count(old) == 1
    mp = tmp_path / "tabl28_how_mut.py"
    mp.write_text(src.replace(old, "lim = cap + 1"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("models_v2.gl3v.xgbfix.tabl28_how_mut", mp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.pot_row(5, "I5", HW.I5_ID)[HW.POT_COLS[5]] != k  # потолок сдвинут — счёт обязан измениться
    assert [(int(h), v) for h, v in zip(HW.potolok_table()["h"], HW.potolok_table()["итоговая версия"])][1:3] == [(5, "LAD.XG5.XL6.К1"), (5, HW.I5_ID)]


def test_exact_versions_from_manifests_and_lightgbm_line():
    E = pd.read_csv(TR.OUT / TR.EXACT, encoding="utf-8")
    assert E.set_index("h")["точная версия"].to_dict() == {1: "T2S5.S1", 5: "T2S2.D1", 22: "T2S4.Kc"}
    for _, r in E.iterrows():
        v = [x for x in json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{r['h']}.json").read_text(encoding="utf-8"))["versions"] if x["series_id"] == r["точная версия"]][0]
        assert float(v["m17_full_cal"]) == r["М17 full (с КЛ)"] and v["role"] == "exact"
    assert "LightGBM в этот проект не входит: его ведёт другая сессия" in (TR.OUT / TR.MD).read_text(encoding="utf-8")


def test_md_reads_without_code_blocks_and_composition_block():
    md = (TR.OUT / TR.MD).read_text(encoding="utf-8")
    body = md.split("## Сноски: источники")[0]
    assert "moex_volatility/" not in body and "data/regen" not in body and ".py" not in body  # пути и код — только в сносках и csv
    for cap in ("## Таблица 2.8 по горизонтам", "| параметр | диапазон диссертации (docx 2.6) | исходная h1 | исходная h5 | исходная h22 | итоговая h1 | итоговая h5 | итоговая h22 | как получено итоговое",
                "## Состав модели, не входящий в гиперпараметры", "| итоговый прогноз для пользователя | не определено |", "| усреднение зёрен |", "## Число деревьев и потолок ранней остановки"):
        assert cap in body, cap
