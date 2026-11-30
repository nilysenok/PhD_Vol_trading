"""Матрица готовности исходных таблиц, рисунков и слайдов (Ж-314 п. 19): флаги из файлов, готовность отдельно от научной цели.

Итоговые файлы — `TAB/TAB_ITOG_<н>.*`, `FIG/FIG_ITOG_<н>.*`, `TAB/CH2/2_<н>_*.csv`; слайды — `PRES/SLAJD_<н>.md` (нет — «ждёт Р4-PRES»).
"""

from __future__ import annotations

import re

from . import fin, itog, src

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
WAIT = ("ждёт", "нет ряда")  # пометки пустых ячеек в итоговых файлах
BLOCK_NO = {"3.1": "3.1", "3.2": "3.2", "3.3": "3.9", "3.4": "3.3", "3.5": "3.4", "3.6": "3.5", "3.7": "3.6", "3.8": "3.7", "3.9": "3.8"}  # номер docx (ключ матрицы) → номер в имени TAB_ITOG_<н> (блок; заголовки `TAB_ITOG_*.md`)


def final_file(root, key: str, fig: bool = False) -> str:
    """Объявленное имя итогового файла: TAB/TAB_ITOG_<н>.csv, FIG/FIG_ITOG_<н>.csv, у таблиц главы 2 — TAB/CH2/2_<н>_*.csv; нет файла — «нет»."""
    if key.startswith("2."):
        g = sorted((root / src.OT / "TAB" / "CH2").glob(f"2_{key[2:]}_*.csv"))
        return "; ".join(str(p.relative_to(root)) for p in g) if g else "нет"
    d, pre = ("FIG", "FIG_ITOG_") if fig else ("TAB", "TAB_ITOG_")
    g = sorted((root / src.OT / d).glob(f"{pre}{key}.csv"))
    return str(g[0].relative_to(root)) if g else "нет"


def open_cells(root, path: str) -> int:
    """Число ячеек «ждёт» / «нет ряда» в итоговом файле (первый файл списка)."""
    return sum((root / path.split("; ")[0]).read_text(encoding="utf-8").count(w) for w in WAIT)


def ch2_status(root) -> dict:
    """Статус таблиц главы 2 из `CH2_TABLES.md` (генератор Р4-T2TAB): ключ → (статус, чего нет)."""
    out = {}
    for ln in src.text(root, f"{src.OT}/TAB/CH2/CH2_TABLES.md").splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 3 and re.fullmatch(r"2\.\d+", c[0]):
            out["2." + c[0][2:]] = (c[1], c[2])
    return out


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
        add = "; RMSE и MAE — `TAB_ITOG_3.8` (VERIFY_R4B п. 3)" if key == "3.9" else ""
        return f"да: 12 ячеек (TSELI_12.md){add}", f"самостоятельные модели: {k(own)}; гибрид: {k([c for c in cells if c.model == 'Гибрид'])}"
    if key == "3.8":
        return "статистика, а не цель: STAT/FINAL_ZH1.csv", f"основные сравнения подтверждены на full: {sum(c.confirmed for c in cells if c.model != 'Гибрид')} из 9 (окно 2022–2025 — в тексте каждой ячейки и в счётчике 4)"
    return "не применимо (цели не заданы)", "не применимо"


def _indep(vd: dict, key: str) -> str:
    v = vd.get(key)
    return "нет" if v is None else f"да: воспроизведено ({v[1]})" if v[0] == "воспроизведено" else f"частично: {v[1]}, есть непроверенные значения"


def _newnum(root, key: str, fin_path: str, ch2: dict) -> str:
    if fin_path == "нет":
        return "нет"
    if key.startswith("2."):
        st, miss = ch2[key]
        return "да" if st == "готова" else f"{st}: нет — {miss}"
    n = open_cells(root, fin_path)
    return f"да ({fin_path.split('/')[-1]}, пустых ячеек нет)" if not n else f"частично: ячеек «ждёт» / «нет ряда»: {n}"


def _table_row(root, key: str, cells: list, ctx: tuple) -> dict:
    cc, ish, reg, sost, vd, ch2 = ctx
    n = ish.get(f"Таблица {key}", 0)
    bk = BLOCK_NO.get(key, key)  # имя итогового файла и ссылки VERIFY_R4B — по нумерации блока
    fp = final_file(root, bk)
    row = dict.fromkeys(HEAD, "")
    ich = key.startswith("2.")  # глава 2 — по VERIFY_R4B; глава 3 — по VERIFY_STATUS_ITOG со сверкой sha файла
    ist = itog.state(root, f"Таблица {bk}", fp)
    row.update({HEAD[0]: "docx Диссертация_Лысенок_правки_5", HEAD[1]: f"Таблица {key}", HEAD[7]: fp, HEAD[6]: _indep(vd, bk) if ich else ist[1], HEAD[4]: _newnum(root, key, fp, ch2)})
    if key.startswith("2."):
        row.update({HEAD[2]: f"исходные числа выписаны ({n} ячеек, ISHODNYE.csv)" if n else "нет", HEAD[5]: "не применимо (цели не заданы)", HEAD[9]: "не применимо",
                    HEAD[3]: ("нет: архивный состав ≠ табл. 2.1 docx (третий список), правка — класс A, (51)" if key == "2.1" and "Требует решения" in sost else "не проверялась")})
    else:
        r = reg[f"Таблица {key}"]
        ok, tot = cc.get(key, (0, 0))
        row[HEAD[2]] = f"{'да' if ok == tot else 'частично'}: {ok} из {tot} числовых ячеек (TAB_CELLS.csv)"
        row[HEAD[3]] = "с оговоркой: " + r["статус_воспроизведения"][:150] if ok != tot or "оговорк" in r["статус_воспроизведения"] else "да"
        row[HEAD[5]], row[HEAD[9]] = _goal(key, cells)
    why = "" if ich else reg[f"Таблица {key}"]["что_расходится"].strip()
    numbers = row[HEAD[2]].startswith(("да", "исходные")) or (row[HEAD[3]].startswith("с оговоркой") and bool(why))  # восстановлены или расхождение объяснено
    done = fp != "нет" and row[HEAD[6]].startswith("да") and row[HEAD[4]].startswith("да") and numbers
    row[HEAD[8]] = ("готова" if done else "собрана, не принята" if fp != "нет" else "числа восстановлены, итоговой таблицы нет" if row[HEAD[2]].startswith(("да", "исходные"))
                    else "числа восстановлены частично, итоговой таблицы нет" if row[HEAD[2]].startswith("частично") else "нет")
    return row


def _fig_row(root, key: str, ish: dict) -> dict:
    t = f"Рисунок {key}"
    built = all((root / src.OT / "FIG" / f"fig_{key.replace('.', '_')}.{e}").is_file() for e in ("csv", "png"))
    fp = final_file(root, key, True)
    n = open_cells(root, fp) if fp != "нет" else 0
    ist = itog.state(root, t, fp)
    row = dict.fromkeys(HEAD, "")
    row.update({HEAD[0]: "docx; скрипты moex_volatility/dissertation_materials", HEAD[1]: t, HEAD[2]: f"константы скрипта выписаны ({ish.get(t, 0)} чисел, ISHODNYE.csv)" if ish.get(t) else "нет",
                HEAD[3]: "расхождения рядов с константами — FIG/FIG_REESTR.md", HEAD[5]: "не применимо (цели не заданы)", HEAD[6]: ist[1], HEAD[7]: fp, HEAD[9]: "не применимо",
                HEAD[4]: ("нет" if fp == "нет" and not built else "из текущих рядов (FIG/fig_*.csv)" if fp == "нет" else
                          "да: из рядов снимка TAB3 (FIG_ITOG_REESTR.md)" if not n else f"частично: ячеек «ждёт» / «нет ряда»: {n}")})
    numbers = row[HEAD[2]].startswith("константы") and (root / src.OT / "FIG" / "FIG_REESTR.md").is_file()  # константы выписаны, расхождения объяснены в реестре
    done = fp != "нет" and ist[0] == "ok" and not n and numbers
    row[HEAD[8]] = "готова" if done else "собрана, не принята" if fp != "нет" else "построен из текущих рядов, не принят" if built else "нет"
    return row


def _slide_row(root, sl: str, what: str, deps: list, ready: dict) -> dict:
    miss = [d for d in deps if not ready[d]]
    pres = root / src.OT / "PRES" / f"SLAJD_{sl}.md"
    body = pres.read_text(encoding="utf-8") if pres.is_file() else ""
    st = re.search(r"статус[^:\n]*:\s*\**(подтверждается|изменено|снято)", body, re.I)
    if "ждёт" in body:  # в самом слайде есть пустые места — материал не готов
        miss = miss + ["ячейки слайда «ждёт»"]
    rel = str(pres.relative_to(root)) if pres.is_file() else "нет"
    ist = itog.state(root, f"Слайд {sl}", rel)  # проверки слайда в VERIFY_STATUS_ITOG нет — «нет независимой проверки»
    row = dict.fromkeys(HEAD, "")
    row.update({HEAD[0]: "презентация (PPTX на диске нет; карта слайдов — блок п. 13)", HEAD[1]: f"Слайд {sl}: {what}", HEAD[2]: "нет файла презентации", HEAD[3]: "—",
                HEAD[4]: "ждёт: " + ", ".join(miss) if miss else "да", HEAD[5]: "—", HEAD[6]: ist[1], HEAD[9]: "не применимо",
                HEAD[7]: rel if rel != "нет" else "нет (ждёт Р4-PRES: каталога PRES/ или файла слайда нет)"})
    row[HEAD[8]] = ("материал готов (решение по табл. 2.1 — класс A)" if not miss and st and ist[0] == "ok" else
                    f"материал собран, ждёт: {', '.join(miss)}" + ("" if ist[0] == "ok" else f"; {ist[1]}") if miss and st else
                    f"материал собран, {ist[1]}" if st else "нет: ждёт Р4-PRES")
    return row


def build(root, cells: list) -> list:
    """Строки матрицы; каждая — dict по HEAD."""
    ctx = (_cells(root), _ishodnye(root), {r["№"]: r for r in src.rows(root, f"{src.OT}/TAB/TAB_REGISTRY.csv")}, src.text(root, f"{src.OT}/DATA/SOSTAV_17.md"),
           fin.verdicts(root), ch2_status(root))
    rows = [_table_row(root, k, cells, ctx) for k in TABLES]
    ready = {k: r[HEAD[8]] == "готова" for k, r in zip(TABLES, rows)}
    for key in FIGS:
        rows.append(_fig_row(root, key, ctx[1]))
        ready["рис. " + key] = rows[-1][HEAD[8]] == "готова"
    ready["SOSTAV"] = "## 4. Исправленный перечень для слайда 24" in ctx[3]
    return rows + [_slide_row(root, sl, what, deps, ready) for sl, (what, deps) in SLIDES.items()]


def counts(rows: list) -> dict:
    """Готовые таблицы главы 3 (из 9), рисунки (из 9), слайды (из 10) — по статусу «готова» / «материал готов»."""
    def n(pref, word):
        sel = [r for r in rows if r[HEAD[1]].startswith(pref)]
        return sum(r[HEAD[8]].startswith(word) for r in sel), len(sel)
    t3 = [r for r in rows if r[HEAD[1]].startswith("Таблица 3.")]
    return {"таблицы": (sum(r[HEAD[8]] == "готова" for r in t3), len(t3)), "рисунки": n("Рисунок", "готова"), "слайды": n("Слайд", "материал готов"),
            "таблицы 3.x, итоговый файл": (sum(r[HEAD[7]] != "нет" for r in t3), len(t3)), "таблицы 3.x, числа восстановлены": (sum(r[HEAD[2]].startswith("да") for r in t3), len(t3))}
