"""Лист H22: раздел 9 USTOJCHIVOST_H22.md — сверка происхождения прежних утверждений, сводка «прежнее → версия → воспроизведено → L6», усреднение. Только из csv."""
from __future__ import annotations

from .h22_doc import f, md_table

L6, KC = "UPR8.XG22.L6", "T2S4.Kc"


def _num(x, qty: str) -> str:
    return f(x)  # доли бутстрапа — в долях (0,3795), как в csv и в прежних источниках


def summary_rows(r) -> list:
    """Для каждого прежнего числа: версия, прежнее, пересчёт той же версии, статус, значение L6 для той же величины."""
    rows = []
    for _, x in r[r["prior"].notna()].iterrows():
        l6 = r[(r["version"] == L6) & (r["quantity"] == x["quantity"])]
        rows.append([x["id"], x["claim"], x["version"], x["quantity"], _num(x["prior"], x["quantity"]), _num(x["computed"], x["quantity"]), x["status"],
                     "; ".join(f"{_num(c, x['quantity'])} ({i})" for i, c in zip(l6["id"], l6["computed"])) or "—"])
    return rows


def averaging(T: dict) -> list:
    """Усреднение: цель 1,100 проверяется по М17; D1 того же ряда рядом (основное окно)."""
    p = T["P1_TOCHKA"]
    p = p[p["window"] == "osn"]
    rows = [[x["version"], f(x["m17"]), f(x["d1"]), f(x["goal"], 3)] for _, x in p.iterrows()]
    return ["### 9.2. Усреднение: М17 и D1 одного ряда", "",
            "Цель 1,100 назначена на М17 (среднее по 17 бумагам от средней потери бумаги, `PRAVILA.md` §2); D1 — среднее годовых пул-значений; оба числа считаются из одного и того же ряда, основное окно.", "",
            *md_table(["версия", "М17", "D1", "цель"], rows), ""]


def sverka_section(T: dict) -> list:
    r = T["SVERKA"]
    absent = r[r["status"] == "ряда нет в копии"]
    ok, bad = (r["status"] == "воспроизведено").sum(), (r["status"] == "не совпало").sum()
    head = ("Прежние числа относились не к L6: «38 %» — к `T2S4.Kc` (зерно 42, метод листа DX6, B = 2000); «1,0755», «без HYDR 1,1031», «зерно 43 — 1,1063», «без выходных 1,0959» — к `T2-FULL` (234 входа, 3 зерна); "
            "«1,0750» и «без HYDR 1,1028» — к `T2U.Kv`. ")
    tail = (f"Прежних чисел воспроизведено: {ok}; не совпало: {bad}; рядов нет в копии: {len(absent)}." + (" Эти числа не пересчитывались." if len(absent) else "")
            + " Источники — столбец `source` в `SVERKA.csv`; допуск сравнения 5e-5 (прежние числа записаны с 4 знаками).")
    b9 = r[r["quantity"].str.endswith("B = 9999")]
    main_b = "; ".join(f"{x['version']} {f(x['computed'])}" for _, x in b9.iterrows())
    full = [[x["id"], x["claim"], x["applies_to"], x["version"], x["quantity"], _num(x["prior"], x["quantity"]), _num(x["computed"], x["quantity"]), x["status"]] for _, x in r.iterrows()]
    return ["## 9. Сверка происхождения прежних утверждений", "", head + tail, "",
            "### 9.1. Прежнее утверждение → версия → воспроизведено → то же для L6", "",
            *md_table(["id", "утверждение", "версия", "величина", "прежнее", "пересчёт той же версии", "статус", "L6 (та же величина)"], summary_rows(r)), "",
            f"Основной метод листа (B = 9999, блок 44, seed 2811), доля выборок с М17* ≥ 1,100 (в долях): {main_b}.", "",
            *averaging(T),
            "### 9.3. Все строки сверки", "",
            *md_table(["id", "утверждение", "относилось к", "версия в строке", "величина", "прежнее", "пересчёт", "статус"], full), ""]
