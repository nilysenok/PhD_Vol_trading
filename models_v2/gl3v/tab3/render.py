"""Сборка всех выходов `TAB_ITOG_*` в виде текстов: {имя файла: содержимое}. Запись и сверка — в `__main__`."""
from __future__ import annotations

import csv
import io

from . import blocks, calc, cell, chk, snap as S, spec, tabs, tabs_full
from .readers import Inputs
from .tabs import COLS

TITLE = {"3.1": "HAR-J и GJR-GARCH, тест 2019 (docx 3.1)", "3.2": "HAR-J по годам (docx 3.2)", "3.3": "бустинги против HAR-J, тест 2019 (docx 3.4)",
         "3.4": "нейросети против бустингов, тест 2019, расширение на h5, h22 (docx 3.5)", "3.5": "семь моделей, тест 2019 (docx 3.6)",
         "3.6": "скользящая валидация, М17 full (docx 3.7)", "3.7": "тест Дибольда–Мариано (docx 3.8)", "3.8": "QLIKE, RMSE, MAE (docx 3.9)",
         "3.9": "QLIKE HAR-J (docx 3.3; «девятая» таблица аудита A1)"}
TEST19 = ("3.1", "3.3", "3.4", "3.5")


def _cell(x, csv_mode: bool = False) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        if x != x:
            return "" if csv_mode else "—"
        return f"{x:.6f}" if csv_mode else f"{x:.4f}".replace(".", ",")
    return str(x)


def to_csv(rows: list, cols) -> str:
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([_cell(r.get(c), True) for c in cols])
    return b.getvalue()


def table_md(no: str, rows: list, extra: list) -> str:
    head = [f"# Таблица {no} — {TITLE[no]}", "", "Сгенерировано `models_v2/gl3v/tab3` из сохранённых рядов по манифестам FIX (`TAB3_SNAPSHOT.json` — журнал входов; `--check` пересобирает таблицы из рядов, допуск 0); числа вручную не заполнялись. "
            "Рядом с гибридом HAR-J показана сильнейшая (точная) версия, простая (рекомендованная) — отдельной строкой (R14, Ж-332).", ""]
    head += [("**" + spec.TEST2019_NOTE + "**") if no in TEST19 else ("**" + spec.FULL_NOTE + "**"), "",
             f"Столбцы: оригинал (первоисточник, `DISS/ISHODNYE.csv`) / воспроизведённый (`TAB_CELLS.csv`, A1) / исправленный / итоговый; "
             f"нумерация docx → блока: {spec.DOCX_NO[no]} → {no}.", ""]
    if no == "3.5":
        head += ["**" + spec.HYB_2019_NOTE + "**", ""]
    cols = ("строка", "столбец", "оригинал", "воспроизведённый", "исправленный", "итоговый", "статус", "n", "объяснение")
    body = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(_cell(r[c]).replace("|", "/") for c in cols) + " |" for r in rows]
    src = sorted({(r["источник"], r["агрегация"]) for r in rows})
    return "\n".join(head + body + ["", "## Источники и агрегация", ""] + [f"- {a} — {b}" for a, b in src] + [""] + extra) + "\n"


def matrix63(res: dict, rows63: list) -> list:
    out = ["## 63 значения: 7 моделей × 3 h × 3 метрики (общие ключи, одна версия модели на все метрики)", "",
           "Число общих ключей: " + ", ".join(f"h={h}: {len(res[h]['keys'])}" for h in spec.HS) + ". Спецификация — `MET_SPEC.md`.", ""]
    for met in ("QLIKE (М17)", "RMSE ×10⁴", "MAE ×10⁴"):
        out += [f"**{met}**", "", "| модель | ряд h=1 | h=1 | ряд h=5 | h=5 | ряд h=22 | h=22 |", "|---|---|---|---|---|---|---|"]
        for m in spec.MODELS:
            cells = []
            for h in spec.HS:
                r = next(x for x in rows63 if x["модель"] == m and x["h"] == h and x["метрика"] == met)
                cells += [r["версия"][:42], _cell(r["значение"]) if r["значение"] is not None else "ждёт"]
            if m == "HAR-J":  # (142) Ж-332: рядом с гибридом основная строка HAR-J — сильнейшая (точная); рекомендованная — отдельной строкой ниже
                key = {"QLIKE (М17)": "qlike_m17", "RMSE ×10⁴": "rmse_e4", "MAE ×10⁴": "mae_e4"}[met]
                cx = []
                for h in spec.HS:
                    hx = res[h]["hjx"]
                    cx += [hx["meta"]["label"][:42], _cell(hx["row"][key])]
                out.append(f"| HAR-J | " + " | ".join(cx) + " |")
                cs = [c for h in spec.HS for c in (cells[2 * spec.HS.index(h):2 * spec.HS.index(h) + 2] if blocks.has_simple(res, h) else ["—", "—"])]  # на h без простой версии — прочерк (№ 225 а)
                out.append(f"| {spec.HJR} | " + " | ".join(cs) + " |")
                continue
            out.append(f"| {m} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["**Чувствительность к набору ключей** (без GJR/LSTM/GRU: HAR-J, XGBoost, LightGBM, гибрид; не 63 значения):", ""]
    for h in spec.HS:
        out.append(f"- h={h}, ключей {res[h]['n_main4']}: " + "; ".join(f"{m}: RMSE {r['rmse_e4']:.2f}, MAE {r['mae_e4']:.3f}".replace(".", ",") for m, r in res[h]["rows_main4"].items()))
    out += ["", "**RMSE и MAE по бумагам** (среднее по 17 бумагам; порядок агрегации, MET_SPEC п. 3), общие ключи:", ""]
    for h in spec.HS:
        out.append(f"- h={h}: " + "; ".join(f"{m}: {r['rmse_e4_ticker']:.2f} / {r['mae_e4_ticker']:.3f}".replace(".", ",") for m, r in res[h]["rows"].items()))
    return out + [""]


def cell_md(rows: list) -> list:
    """Раздел «Одна клетка — одно число» к таблице 3.6: текущая / лучшая / печать — разные подписанные величины, версия и выпуск FIX из манифеста."""
    out = ["## Одна клетка — одно число (Р7-SVOD10)", "",
           "«Текущая» — М17 full рекомендованной версии, «лучшая» — точной версии манифеста FIX (ключи FIX, не общие ключи семи рядов); столбец «итоговый» выше — М17 на общих ключах семи рядов "
           "и с ними не сравнивается; печать диссертации — full D1 прежней агрегации. Цель достигнута, если текущая ≤ цели. У гибрида — один канал блока `hybrid` (после просмотра, исследовательский). "
           "Основная строка HAR-J — точная версия; рекомендованная — отдельной строкой «HAR-J (простая)», статус цели HAR-J — в ней ((142)).", "",
           "| " + " | ".join(cell.COLS) + " |", "|" + "---|" * len(cell.COLS)]
    return out + ["| " + " | ".join(_cell(r[c]).replace("|", "/") for c in cell.COLS) + " |" for r in rows] + [""]


def build(snap: dict, inp: Inputs) -> dict:
    res = calc.all_h(snap)
    bad_cell = cell.harj_problems(cell.rows(inp, snap), snap)
    if bad_cell:  # (142): основная строка HAR-J рядом с гибридом — не точная версия
        raise SystemExit("(142): " + "; ".join(bad_cell))
    rows63 = calc.table63(res)
    bad = calc.same_version_check(rows63)
    if bad:
        raise SystemExit("G3: " + "; ".join(bad))
    fns = {"3.1": tabs.t31, "3.2": tabs_full.t32, "3.3": tabs.t33, "3.4": tabs.t34, "3.5": tabs.t35, "3.6": tabs_full.t36, "3.7": tabs_full.t37, "3.8": tabs_full.t38, "3.9": tabs_full.t39}
    out = {}
    for no, fn in fns.items():
        rows = fn(inp, res, snap) if fn.__module__.endswith("tabs_full") else fn(inp, res)
        guard = chk.beside_exact_35(rows, inp) if no == "3.5" else chk.beside_exact_38(rows, res) if no == "3.8" else chk.beside_exact_36(rows, res) if no == "3.6" else []
        if guard:  # R14 (Ж-332): гибрид рядом с простой HAR-J без точной — отказ до записи
            raise SystemExit("R14: " + "; ".join(guard))
        extra = matrix63(res, rows63) if no == "3.8" else cell_md(cell.rows(inp, snap)) if no == "3.6" else []
        out[f"{spec.OUT_PREFIX}{no}.md"] = table_md(no, rows, extra)
        out[f"{spec.OUT_PREFIX}{no}.csv"] = to_csv(rows, COLS)
    out[f"{spec.OUT_PREFIX}3.6_CELL.csv"] = to_csv(cell.rows(inp, snap), cell.COLS)
    out[f"{spec.OUT_PREFIX}3.2_HJX.csv"] = to_csv(tabs_full.t32x(inp, res, snap), COLS)  # R14: сильнейшая HAR-J по годам для рисунков 3.7–3.9
    out[f"{spec.OUT_PREFIX}3.8_63.csv"] =to_csv(rows63, ("модель", "h", "метрика", "значение", "n_ключей", "ряд", "кл", "версия", "статус"))
    out[f"{spec.OUT_PREFIX}B8_TICKERS.csv"] = to_csv(blocks.tickers_rows(res), ("модель", "h", "бумага", "QLIKE"))
    blk = "\n".join(["# Блоки В и Е (Р4-TAB3)", "", spec.FULL_NOTE, ""] + blocks.v_blocks(res) + blocks.e_blocks(res)) + "\n"
    bad_blk = blocks.harj_problems(blk, res)
    if bad_blk:
        raise SystemExit("(142): " + "; ".join(bad_blk))
    out[f"{spec.OUT_PREFIX}BLOCKS.md"] = blk
    return out
