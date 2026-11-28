"""Матрица готовности исходных таблиц, рисунков и слайдов (Ж-314 п. 19): флаги из файлов, готовность отдельно от научной цели."""

from __future__ import annotations

from . import src

HEAD = ("Источник", "Таблица / рисунок / слайд", "Первоначальные числа восстановлены", "Сопоставимость проверена", "Новые числа рассчитаны",
        "Цель проверена", "Независимая проверка", "Файл итогового результата", "Статус готовности", "Научная цель (отдельно от готовности)")
TABLES = [f"2.{i}" for i in range(1, 11)] + [f"3.{i}" for i in range(1, 10)]
FIGS = [f"3.{i}" for i in range(1, 10)]
SLIDES = {  # слайд -> (содержание по блоку п. 13, зависимости)
    "3": ("Цель и задачи: результат разработки гибрида", ["3.7"]), "4": ("Гипотезы: корректная формулировка H1", ["3.8"]),
    "5": ("Научная новизна: фактическое преимущество гибрида", ["3.7", "3.8"]), "6": ("Данные и выборка: период и методология", ["2.1"]),
    "7": ("Результаты: семь моделей, QLIKE, DM", ["3.6", "3.7", "3.8", "рис. 3.6"]), "13": ("Проверка гипотез: новый статус H1", ["3.8"]),
    "14": ("Ограничения: актуальные ограничения моделей", ["3.7"]), "16": ("Заключение: вывод по H1", ["3.8"]),
    "24": ("Состав 17 акций: исправленный перечень", ["SOSTAV"]), "25": ("Дополнительные метрики: QLIKE, RMSE, MAE", ["3.9"]),
}
KIND = {"2.1": "выборка", "2.2": "описание данных", "2.3": "описание данных", "2.4": "описание данных", "2.5": "признаки",
        "2.6": "гиперпараметры", "2.7": "гиперпараметры", "2.8": "гибридные конструкции V1–V7", "2.9": "стратегии (глава 4)", "2.10": "стратегии (глава 4)"}
NEW_2X = {"описание данных": "не требуется (описание данных)", "выборка": "архивные 17 бумаг — SOSTAV_17.md", "признаки": "нет: Р4-T2TAB (волна 4c)",
          "гиперпараметры": "нет: Р4-T2TAB (волна 4c)", "гибридные конструкции V1–V7": "нет: Р4-T2TAB; гибрид — резерв (47)",
          "стратегии (глава 4)": "не пересчитывается (блок п. 13: стратегии не трогать)"}


def final_file(root, key: str, fig: bool = False) -> str:
    """Объявленное имя итогового файла: TAB/TAB_ITOG_<н>.* или FIG/FIG_ITOG_<н>.*; нет файла — «нет»."""
    d, pre = ("FIG", "FIG_ITOG_") if fig else ("TAB", "TAB_ITOG_")
    g = sorted((root / src.OT / d).glob(f"{pre}{key.replace('.', '_')}.*"))
    return str(g[0].relative_to(root)) if g else "нет"


def _cells(root) -> dict:
    out: dict = {}
    for r in src.rows(root, f"{src.OT}/TAB/TAB_CELLS.csv"):
        n, tot = out.get(r["таблица"], (0, 0))
        if r["статус_воспроизведения"] in ("совпало", "не совпало"):
            out[r["таблица"]] = (n + (r["статус_воспроизведения"] == "совпало"), tot + 1)
    return out


def _ishodnye(root) -> dict:
    out: dict = {}
    for r in src.rows(root, f"{src.OT}/DISS/ISHODNYE.csv"):
        out[r["таблица"]] = out.get(r["таблица"], 0) + 1
    return out


def _goal(key: str, cells: list) -> tuple:
    """(текст «цель проверена», текст научной цели) по ячейкам главной таблицы; таблицы без цели — «не применимо»."""
    own = [c for c in cells if c.model != "Гибрид"]
    hj = [c for c in own if c.model == "HAR-J"]
    k = lambda cs: f"{sum(c.achieved for c in cs)} из {len(cs)}"
    if key == "3.3":
        return f"да: {len(hj)} ячейки HAR-J (TSELI_12.md)", f"цель достигнута в {k(hj)}"
    if key in ("3.7", "3.9"):
        add = "; RMSE и MAE не проверены (Р4-MET)" if key == "3.9" else ""
        return f"да: 12 ячеек (TSELI_12.md){add}", f"самостоятельные модели: {k(own)}; гибрид: {k([c for c in cells if c.model == 'Гибрид'])}"
    if key == "3.8":
        return "статистика, а не цель: DM_TEKUSHCHIE.csv", f"основные сравнения подтверждены: {sum(c.confirmed for c in cells if c.model != 'Гибрид')} из 9"
    return "не применимо (цели не заданы)", "не применимо"


def build(root, cells: list) -> list:
    """Строки матрицы; каждая — dict по HEAD."""
    cc, ish, reg = _cells(root), _ishodnye(root), {r["№"]: r for r in src.rows(root, f"{src.OT}/TAB/TAB_REGISTRY.csv")}
    sost = src.text(root, f"{src.OT}/DATA/SOSTAV_17.md")
    rows, ready = [], {}
    for key in TABLES:
        t = f"Таблица {key}"
        n = ish.get(t, 0)
        fin = final_file(root, key)
        row = dict.fromkeys(HEAD, "")
        row.update({HEAD[0]: "docx Диссертация_Лысенок_правки_5", HEAD[1]: t, HEAD[7]: fin, HEAD[6]: "нет"})
        if key.startswith("2."):
            k = KIND[key]
            row.update({HEAD[2]: f"исходные числа выписаны ({n} ячеек, ISHODNYE.csv)" if n else "нет", HEAD[4]: NEW_2X[k], HEAD[5]: "не применимо (цели не заданы)",
                        HEAD[9]: "не применимо"})
            row[HEAD[3]] = ("нет: архивный состав ≠ табл. 2.1 docx (третий список), правка — класс A, (51)" if key == "2.1" and "Требует решения" in sost else "не проверялась")
        else:
            r = reg[t]
            ok, tot = cc.get(key, (0, 0))
            row[HEAD[2]] = f"{'да' if ok == tot else 'частично'}: {ok} из {tot} числовых ячеек (TAB_CELLS.csv)"
            row[HEAD[3]] = "с оговоркой: " + r["статус_воспроизведения"][:150] if ok != tot or "оговорк" in r["статус_воспроизведения"] else "да"
            row[HEAD[4]] = "нет: " + r["итог"] if r["итог"].startswith("будет") else "да"
            row[HEAD[5]], row[HEAD[9]] = _goal(key, cells)
        done = fin != "нет" and row[HEAD[6]] == "да"
        row[HEAD[8]] = "готова" if done else ("собрана, не принята" if fin != "нет" else "числа восстановлены, итоговой таблицы нет" if row[HEAD[2]].startswith(("да", "исходные")) else "числа восстановлены частично, итоговой таблицы нет" if row[HEAD[2]].startswith("частично") else "нет")
        ready[key] = done
        rows.append(row)
    for key in FIGS:
        t = f"Рисунок {key}"
        built = all((root / src.OT / "FIG" / f"fig_{key.replace('.', '_')}.{e}").is_file() for e in ("csv", "png"))
        fin = final_file(root, key, True)
        row = dict.fromkeys(HEAD, "")
        row.update({HEAD[0]: "docx; скрипты moex_volatility/dissertation_materials", HEAD[1]: t, HEAD[2]: f"константы скрипта выписаны ({ish.get(t, 0)} чисел, ISHODNYE.csv)" if ish.get(t) else "нет",
                    HEAD[3]: "расхождения рядов с константами — FIG/FIG_REESTR.md", HEAD[4]: "из текущих рядов (FIG/fig_*.csv); гибрид — резерв (47)" if built else "нет",
                    HEAD[5]: "не применимо (цели не заданы)", HEAD[6]: "нет", HEAD[7]: fin, HEAD[9]: "не применимо"})
        row[HEAD[8]] = "собрана, не принята" if fin != "нет" else "построен из текущих рядов, не принят" if built else "нет"
        ready["рис. " + key] = fin != "нет" and row[HEAD[6]] == "да"
        rows.append(row)
    ready["SOSTAV"] = "## 4. Исправленный перечень для слайда 24" in sost
    for sl, (what, deps) in SLIDES.items():
        miss = [d for d in deps if not ready[d]]
        row = dict.fromkeys(HEAD, "")
        row.update({HEAD[0]: "презентация (PPTX на диске нет; карта слайдов — блок п. 13)", HEAD[1]: f"Слайд {sl}: {what}", HEAD[2]: "нет файла презентации", HEAD[3]: "—",
                    HEAD[4]: "ждёт: " + ", ".join(miss) if miss else "да", HEAD[5]: "—", HEAD[6]: "нет", HEAD[7]: "нет", HEAD[9]: "не применимо"})
        row[HEAD[8]] = "материал готов (решение по табл. 2.1 — класс A)" if not miss else "нет"
        rows.append(row)
    return rows


def counts(rows: list) -> dict:
    """Готовые таблицы главы 3 (из 9), рисунки (из 9), слайды (из 10) — по статусу «готова» / «материал готов»."""
    def n(pref, word):
        sel = [r for r in rows if r[HEAD[1]].startswith(pref)]
        return sum(r[HEAD[8]].startswith(word) for r in sel), len(sel)
    t3 = [r for r in rows if r[HEAD[1]].startswith("Таблица 3.")]
    return {"таблицы": (sum(r[HEAD[8]] == "готова" for r in t3), len(t3)), "рисунки": n("Рисунок", "готова"), "слайды": n("Слайд", "материал готов"),
            "таблицы 3.x, числа восстановлены": (sum(r[HEAD[2]].startswith("да") for r in t3), len(t3))}
