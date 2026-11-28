"""Отчёт `USTOJCH.md` из таблиц (текст — только из чисел таблиц; ни одно число не вписано вручную)."""
from __future__ import annotations

import pandas as pd

from . import verdict as V


def c(x, nd: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}".replace(".", ",")


def md(df: pd.DataFrame, nd: int = 4) -> str:
    """Таблица markdown; числа с запятой."""
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(c(v, nd) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows)


def summary(F: dict) -> str:
    out = []
    for h, f in F.items():
        a, b = f["vs_har"], f["vs_lgb"]
        out.append(f"- **h{h}.** {V.sentence(f)}. М17 full {c(f['m17'])} при цели {c(f['target'], 3)}; HYDR снижает М17 на {c(-f['hydr_pct'], 2)} %; без неё {c(f['m17_without_hydr'])}. "
                   f"LOTO (без каждой бумаги): {c(f['loto_min'])} ({f['loto_min_ticker']}) … {c(f['loto_max'])} ({f['loto_max_ticker']}); выше цели при исключении {f['n_loto_above']} из 17. "
                   f"Зёрна: {c(f['seed_min'])} … {c(f['seed_max'])}. Годы (из {a['n']}): лучше HAR-J в {a['better']}, хуже в {a['worse']}; лучше LightGBM в {b['better']}, хуже в {b['worse']}. "
                   f"Доля 2022 в сумме годовых М17 XGBoost: {c(100 * f['share_2022'], 1)} %.")
    return "\n".join(out)


def head(snap_sha: str) -> str:
    return ("# USTOJCH — XGBoost: устойчивость и зависимость от HYDR (лист Р5-XGB, Ж-315)\n\n"
            "Статус: **диагностика на сохранённых рядах FIX, справочно** (потолок, не результат отбора): без нового обучения и без выбора; независимой проверки нет, статус (29) не присвоен. "
            "Окна: full — 2017–2025 по году даты прогноза (январь–февраль 2026 не читаются), dev — строго t⁺ ≤ 31.12.2021. "
            "Исключение бумаги или года — только диагностика: определение М17 (17 бумаг, толкование (45)) не меняется; цели 0,390 / 0,930 / 1,100 относятся к М17 full на 17 бумагах и всех годах, "
            "значения «без HYDR» и «без 2022» с ними не сопоставимы по определению, они показывают зависимость. Диагностики full — просмотр (толкование (71)); выбор версий не пересматривается (толкование (42), (59)).\n\n"
            f"Снимок входов: `USTOJCH_SNAP.json` (sha манифестов FIX, NI_FIX и файлов рядов); sha снимка `{snap_sha[:16]}`.\n")


def sections(T: dict, F: dict, P: dict) -> str:  # xtask: длинная — сборка разделов отчёта из таблиц, одна строка на раздел
    """Тело отчёта из словаря таблиц T (имя → DataFrame), фактов F и таблиц простоты P."""
    ck = T["fixcheck"]
    why = T["why"][T["why"]["ticker"] == "HYDR"]
    oth = T["why"][T["why"]["ticker"] != "HYDR"].groupby(["h", "model"])[["mean_ln_rv", "bias_ln", "share_q_gt1", "top1pct_share", "q"]].median().reset_index().assign(ticker="остальные 16, медиана")
    cols = ["h", "model", "ticker", "mean_ln_rv", "bias_ln", "share_q_gt1", "top1pct_share", "q"]
    wy = pd.concat([why[cols], oth[cols]]).assign(_o=lambda d: d["ticker"] != "HYDR").sort_values(["h", "model", "_o"]).drop(columns="_o")
    hy = T["hydryear"]
    h22 = hy[(hy["h"] == 22) & (hy["model"] == "xgb")][["year", "q_hydr", "q_others_mean", "ratio"]]
    g = wy[(wy["h"] == 22) & (wy["model"] == "xgb")].set_index("ticker")
    gh = wy[(wy["h"] == 22) & (wy["model"] == "har")].set_index("ticker")
    r22 = h22.set_index("year")["ratio"]
    rk = int(T["hydr"].query("h == 22 and window == 'full' and model == 'xgb'")["hydr_rank"].iloc[0])
    same = gh.loc["HYDR", "q"] < gh.loc["остальные 16, медиана", "q"]
    reason = (f"\n\n**Почему HYDR влияет (h22).** Ранг HYDR по убыванию потерь {rk} из 17 (17 — лучшая бумага): QLIKE {c(g.loc['HYDR', 'q'])} против медианы остальных {c(g.loc['остальные 16, медиана', 'q'])}; "
              f"у HAR-J {c(gh.loc['HYDR', 'q'])} против {c(gh.loc['остальные 16, медиана', 'q'])} — {'та же картина, то есть это свойство данных, а не XGBoost' if same else 'картина иная: особенность XGBoost'}. "
              f"Уровень RV ниже (средний ln RV {c(g.loc['HYDR', 'mean_ln_rv'], 3)} против {c(g.loc['остальные 16, медиана', 'mean_ln_rv'], 3)}), "
              f"хвост тоньше (доля потерь в 1 % худших строк {c(g.loc['HYDR', 'top1pct_share'], 3)} против {c(g.loc['остальные 16, медиана', 'top1pct_share'], 3)}); "
              f"в 2022 потеря HYDR составляет {c(r22.loc[2022], 3)} от среднего остальных бумаг. Смещение ln F − ln RV у XGBoost {c(g.loc['HYDR', 'bias_ln'], 3)} против {c(g.loc['остальные 16, медиана', 'bias_ln'], 3)} (HAR-J: "
              f"{c(gh.loc['HYDR', 'bias_ln'], 3)} против {c(gh.loc['остальные 16, медиана', 'bias_ln'], 3)}).")
    parts = [("Итог", summary(F) + reason),
             ("Сверка пересчёта с FIX (G1)", f"Пересчёт М17 из рядов сверен с числами манифеста FIX (максимум |разности| full {c(ck['diff_full'].abs().max(), 6)}, dev {c(ck['diff_dev'].abs().max(), 6)}).\n\n" + md(ck, 6)),
             ("Вклад HYDR (G2)", "Вклад = М17 − М17 без HYDR; отрицательный — бумага снижает М17 (ранг 17 — лучшая бумага).\n\n" + md(T["hydr"], 4)),
             ("LOTO XGBoost, М17 без каждой бумаги (G3)", "Диагностика, не выбор.\n\n" + md(T["loto"][T["loto"]["window"] == "full"], 4)),
             ("Цель без HYDR и без 2022 — справочно (G4)", md(T["cel"], 4)),
             ("Устойчивость по годам (G5)", "Разность > 0 — XGBoost лучше базы; на общих ключах пар.\n\n" + md(T["years"], 4)),
             ("Чувствительность к зерну (G6)", md(T["seed"], 4)),
             ("Почему HYDR влияет (G7)", "Уровень RV (средний ln RV), смещение (ln F − ln RV), доля строк с потерей > 1, доля потерь в 1 % худших строк.\n\n" + md(wy, 4)
              + "\n\nXGBoost h22, HYDR против среднего остальных 16 бумаг по годам:\n\n" + md(h22, 4)),
             ("Простота h1/h5/h22: сверка без пересчёта (G8)", "Решения (42) — `STAT/NI_FIX.csv`; числа отчётов U, T2/FIX против пересчёта.\n\n" + md(P["decision"], 4) + "\n\n" + md(P["check"], 6))]
    return "\n\n".join(f"## {t}\n\n{b}" for t, b in parts) + "\n"
