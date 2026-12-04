"""Проект таблицы 2.8, дополнение 04.12 (круг 2): как получено значение итоговой версии, ES-потолок деревьев, точные версии из манифестов, состав модели вне гиперпараметров.

Графа «как получено» — по карточкам, не по предположению: `cfg.hp` служебного json ряда (`json` — гиперпараметры взяты из params_h*.json исходной, `h0` — общие HP-H0 цикла T2 из карточки C1 §3.1),
сравнение числа с исходным и с HP-H0, принятая ступень лестницы (решение по dev) там, где значение изменено ступенью. Путь карточки — в csv.
"""
from __future__ import annotations

import json

import pandas as pd

from . import razl_data as D

ROOT = D.ROOT
INH, CARD, DEV, RES, NOSET = ("унаследовано из params_h*.json исходной", "задано карточкой версии (без подбора)", "выбрано на dev", "результат обучения (не задаётся)", "не задан (умолчание XGBoost)")
C1 = "docs/otchety/gl3v/T2/C1_CARD.md"
H0_SRC = "models_v2/gl3v/t2/spec.py#H0"
DEV_SRC = {  # принятая ступень, изменившая значение (решение по dev); путь существует, проверяется missing_sources
    1: "docs/otchety/gl3v/FIX/FIX_h1.json#T2S5.S1.decision (глубина 4, 120 деревьев без ES); docs/otchety/gl3v/UPR8/UPR8.md#строка UPR8.XG1.I120",
    5: "docs/otchety/gl3v/T2/S2/S2_CARD.md#§2 (T2S2.D1, глубина 1); docs/otchety/gl3v/T2/S5/S5_CARD.md#§3.2 (потолок ES 200); docs/plany/lestnicy/XG5/LESTNICA.md#§2 (XL6)",
    22: "docs/otchety/gl3v/FIX/FIX_h22.json#T2S4.Kc.decision; docs/otchety/gl3v/UPR8/UPR8.md#строка UPR8.XG22.L6",
}
POT_COLS = ["h", "итоговая версия", "моделей (якорь × зерно)", "режим числа деревьев", "потолок / фиксированное число", "моделей с числом деревьев = потолку", "доля, %", "пометка", "источник"]
EX_COLS = ["h", "точная версия", "role (манифест)", "КЛ", "число входов", "М17 dev", "М17 full (с КЛ)", "источник"]
NOTE = "Число деревьев у этих моделей равно потолку: ранняя остановка до потолка не сработала, число деревьев ограничено заданным потолком, а не выбрано данными; потолок задан версией (графа «как получено»)."


def num_how(h: int, par: str, cfg: dict, hp: dict, oj: dict, h0: dict) -> tuple:
    """(как получено, путь карточки) числового гиперпараметра итоговой версии."""
    jp = f"moex_volatility/models/xgboost/params_h{h}.json#{par}"
    if par not in hp:
        return NOSET, "—"
    if cfg["hp"] == "json" and float(hp[par]) == float(oj[par]):
        return INH, f"{jp}; cfg.hp = json"
    if cfg["hp"] == "h0" and par in h0 and float(hp[par]) == float(h0[par]):
        return CARD, f"{H0_SRC}; {C1}#§3.1; cfg.hp = h0"
    return DEV, DEV_SRC[h]


def trees_how(h: int, cfg: dict, oj: dict) -> tuple:
    if cfg["fixed"]:
        return DEV, DEV_SRC[h]
    if cfg["hp"] == "json" and cfg["cap"] == oj["n_estimators"]:
        return INH, f"moex_volatility/models/xgboost/params_h{h}.json#n_estimators; cfg.hp = json"
    return DEV, DEV_SRC[h]


def other_how(h: int, par: str, cfg: dict, jp: str) -> tuple:
    """Строки, не являющиеся числовыми гиперпараметрами: цель, метрика, входы, КЛ, переоценка, зёрна, число деревьев."""
    if par in ("объективная функция", "метрика отбора"):
        return CARD, f"{C1}#§1.1; docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv"
    if par == "grow_policy / max_leaves":
        return (DEV, DEV_SRC[h]) if cfg.get("leaves") else (NOSET, "—")
    if par in ("число входов", "перечень / правило отбора входов"):
        return DEV, DEV_SRC[h]
    if par.startswith("число деревьев"):
        return RES, f"{jp}#models[].trees (факт обучения: число деревьев при ES или фиксации)"
    if par == "частота переоценки":
        return (DEV, DEV_SRC[h]) if cfg["refit"] != 1 else (CARD, f"{C1}#§1.1 (раз в год, как у исходной); cfg.refit")
    return CARD, f"{C1}#§1.1; протокол: три зерна 42–44 (cfg.seeds); калибровка версии — манифест FIX"


def how_of(h: int, par: str, m: dict, oj: dict, h0: dict, jp: str) -> tuple:
    cfg, hp = m["cfg"], m["hp"]
    if par == "n_estimators":
        return trees_how(h, cfg, oj)
    if par in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda", "gamma", "colsample_bylevel"):
        return num_how(h, par, cfg, hp, oj, h0)
    return other_how(h, par, cfg, jp)


I5_ID = "UPR8.XG5.I5"  # действующая в R14 версия h5 (XL6·К1 — принимаемая, в строке выше); та же функция строки, ряды I5


def pot_row(h: int, key: str, vid: str) -> dict:
    """Строка потолка деревьев по служебным json ряда `key`: сколько моделей (якорь × зерно) имеют число деревьев = потолку (или фиксированному числу)."""
    m = D.meta(key)
    cap, fixed = m["cfg"]["cap"], m["cfg"]["fixed"]
    fs = sorted(D.R.glob(D.JSON_GLOB[key]))  # все файлы зёрен и окон (dev, добавка 2022–2025), модели без повторов по (якорь, зерно)
    tr = [mod["trees"] for _, mod in D.unique_models([json.loads(f.read_text(encoding="utf-8")) for f in fs])]
    lim = fixed or cap
    k = sum(1 for t in tr if t == lim)
    mode = "фиксировано (без ES)" if fixed else "ранняя остановка, потолок"
    return {POT_COLS[0]: h, POT_COLS[1]: vid, POT_COLS[2]: len(tr), POT_COLS[3]: mode, POT_COLS[4]: lim, POT_COLS[5]: k, POT_COLS[6]: 100.0 * k / len(tr),
            POT_COLS[7]: "число деревьев задано, остановки нет" if fixed else (NOTE if k else "потолок не достигнут ни одной моделью"), POT_COLS[8]: "; ".join(f"{f.relative_to(ROOT)}#models[].trees" for f in fs)}


def potolok_table() -> pd.DataFrame:
    """Сколько моделей (якорь × зерно) остановилось на потолке деревьев: h1 — число фиксировано; h5, h22 — ES-потолок. Число — по `models[].trees` служебных json; строки итоговых версий и (h5) действующей I5."""
    from . import tabl28_build as B  # noqa: PLC0415
    rows = []
    for h in (1, 5, 22):
        key, vid, _ = B.final_row_sources(h)
        rows.append(pot_row(h, key, vid))
        if h == 5:
            rows.append(pot_row(5, "I5", I5_ID))
    return pd.DataFrame(rows, columns=POT_COLS)


def exact_table() -> pd.DataFrame:
    """Точные версии (role = exact) из манифестов FIX: h1 `T2S5.S1`, h5 `T2S2.D1`, h22 `T2S4.Kc` — числа из манифеста, не вписаны."""
    rows = []
    for h in (1, 5, 22):
        p = f"docs/otchety/gl3v/FIX/FIX_h{h}.json"
        v = [x for x in json.loads((ROOT / p).read_text(encoding="utf-8"))["versions"] if x["model"] == "XGBoost" and x["role"] == "exact"]
        if len(v) != 1:
            raise LookupError(f"{p}: точных версий XGBoost {len(v)}, ожидалась одна")
        v = v[0]
        rows.append({EX_COLS[0]: h, EX_COLS[1]: v["series_id"], EX_COLS[2]: v["role"], EX_COLS[3]: v["kl"], EX_COLS[4]: int(float(v["n_inputs"])), EX_COLS[5]: v["m17_dev"], EX_COLS[6]: v["m17_full_cal"], EX_COLS[7]: f"{p}#{v['series_id']}"})
    return pd.DataFrame(rows, columns=EX_COLS)
