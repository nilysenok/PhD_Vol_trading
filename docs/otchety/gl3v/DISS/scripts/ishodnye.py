"""Р4-SOS: выписка исходных чисел таблиц 2.1–2.10, 3.1–3.9 (docx) и рисунков 3.1–3.9 (константы скриптов рисунков).
Только чтение. Запуск из корня: python3 docs/otchety/gl3v/DISS/scripts/ishodnye.py
Выход: docs/otchety/gl3v/DISS/ISHODNYE.csv и ISHODNYE_INV.txt (перечень для ISHODNYE.md)."""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docx_dump  # noqa: E402

ROOT = Path(".").resolve()
OUT = ROOT / "docs/otchety/gl3v/DISS"
DOCX = Path.home() / "Downloads/Диссертация_Лысенок_правки_5.docx"
SRC_DOCX = "docx Диссертация_Лысенок_правки_5 (25.10 10:16)"
WANT = ["2.%d" % i for i in range(1, 11)] + ["3.%d" % i for i in range(1, 10)]
CAP = re.compile(r"^Таблица (\d\.\d+)\.")
FCAP = re.compile(r"^Рис\. (\d\.\d+)\.")
rows_out = []
inv = []


def add(src, tab, row, col, val, pos):
    rows_out.append([src, tab, row, col, val, pos])


def tables(blocks):
    found = {}
    last_cap = None
    for b in blocks:
        if b[0] == "p":
            m = CAP.match(b[2].strip())
            last_cap = (m.group(1), b[1], b[2].strip()) if m else None
        else:
            if last_cap:
                found.setdefault(last_cap[0], (last_cap, b))
                last_cap = None
            elif b[1] == 48:
                # таблица без подписи после абзаца со ссылкой «Таблице 3.9» (P645)
                found.setdefault("3.9", (("3.9", b[3], "(подписи нет; в тексте P645: «Результаты приведены в Таблице 3.9»)"), b))
    return found


def emit_table(num, cap, b):
    _, tno, rows, _ = b
    pos = "абзац подписи P%s; таблица docx T%d" % (cap[1], tno)
    hdr = rows[0]
    inv.append("Таблица %s | %s | T%d | %d строк x %d столбцов | заголовок: %s" % (num, cap[2][:110], tno, len(rows), len(hdr), " / ".join(hdr)))
    for ri, cells in enumerate(rows[1:], 2):
        label = cells[0] if cells else ""
        if len(cells) == 1:
            add(SRC_DOCX, "Таблица " + num, "строка %d: %s" % (ri, label), "(подзаголовок строки без столбцов)", label, pos)
            continue
        for ci, v in enumerate(cells):
            col = hdr[ci] if ci < len(hdr) and hdr[ci] else "столбец %d" % (ci + 1)
            add(SRC_DOCX, "Таблица " + num, "строка %d: %s" % (ri, label), col, v, pos)


def script_lines(path):
    return (ROOT / path).read_text(encoding="utf-8").splitlines()


def fig_numbers(path, lineno):
    return script_lines(path)[lineno - 1].strip()


def emit_figures(blocks):
    caps = {}
    prev_img = {}
    for i, b in enumerate(blocks):
        if b[0] == "p":
            m = FCAP.match(b[2].strip())
            if m and m.group(1).startswith("3."):
                caps[m.group(1)] = (b[1], b[2].strip())
                prev_img[m.group(1)] = any(x[0] == "p" and x[3] for x in blocks[max(0, i - 2):i])
    d = "moex_volatility/dissertation_materials/"
    s31 = d + "chapter_3_1/plot_section_3_1_final.py"
    s35 = d + "chapter_3_2/plot_fig_3_5.py"
    s38 = d + "chapter_3_2/plot_fig_3_8.py"
    sby = d + "chapter_3_2/plot_qlike_by_year.py"
    spec = {
        "3.1": ([(s31, 42, "H=1")], ["HAR-J", "GARCH-GJR"]),
        "3.2": ([(s31, 43, "H=5")], ["HAR-J", "GARCH-GJR"]),
        "3.3": ([(s31, 44, "H=22")], ["HAR-J", "GARCH-GJR"]),
        "3.4": ([(s31, 42, "H=1"), (s31, 43, "H=5"), (s31, 44, "H=22")], ["HAR-J", "GARCH-GJR"]),
    }
    for num, (items, _) in spec.items():
        pos = "абзац подписи P%d; PNG fig_3_1%s" % (caps[num][0], {"3.1": "a_h1", "3.2": "b_h5", "3.3": "c_h22", "3.4": "d_3d"}[num])
        inv.append("Рисунок %s | %s | числа: %s строк %s" % (num, caps[num][1][:100], items[0][0], [i[1] for i in items]))
        for path, ln, lab in items:
            add(path + ":%d" % ln, "Рисунок " + num, lab, "значения QLIKE (тест 2019), как в скрипте", fig_numbers(path, ln), pos)
    cats = ["Гибридная", "Бустинг", "RNN", "Классическая"]
    pos = "абзац подписи P%d; PNG fig_3_8_categories_3d (в docx — «Рис. 3.5»)" % caps["3.5"][0]
    inv.append("Рисунок 3.5 | %s | %s:26-29" % (caps["3.5"][1][:100], s38))
    for k, c in enumerate(cats):
        add(s38 + ":%d" % (26 + k), "Рисунок 3.5", c, "QLIKE по H=1 / H=5 / H=22, как в скрипте", fig_numbers(s38, 26 + k), pos)
    models = ["Гибридная", "LightGBM", "XGBoost", "HAR-J", "LSTM", "GRU", "GARCH-GJR"]
    pos = "абзац подписи P%d; PNG fig_3_5_all_models_3d (в docx — «Рис. 3.6»)" % caps["3.6"][0]
    inv.append("Рисунок 3.6 | %s | %s:23-29" % (caps["3.6"][1][:100], s35))
    for k, m in enumerate(models):
        add(s35 + ":%d" % (23 + k), "Рисунок 3.6", m, "QLIKE по H=1 / H=5 / H=22, как в скрипте", fig_numbers(s35, 23 + k), pos)
    base = {1: 20, 5: 21, 22: 22}
    blocks_m = [("HAR-J", 0), ("XGBoost", 5), ("LightGBM", 10), ("Гибридная", 15)]
    for num, h, png in (("3.7", 1, "fig_3_5_qlike_by_year_h1"), ("3.8", 5, "fig_3_6_qlike_by_year_h5"), ("3.9", 22, "fig_3_7_qlike_by_year_h22")):
        pos = "абзац подписи P%d; PNG %s" % (caps[num][0], png)
        inv.append("Рисунок %s | %s | %s: 36 чисел (4 модели x годы 2017–2025), h=%d" % (num, caps[num][1][:100], sby, h))
        for m, off in blocks_m:
            add(sby + ":%d" % (base[h] + off), "Рисунок " + num, m, "QLIKE по годам 2017…2025, как в скрипте", fig_numbers(sby, base[h] + off), pos)
    return caps


def main():
    blocks = docx_dump.blocks(DOCX)
    found = tables(blocks)
    for num in WANT:
        if num not in found:
            inv.append("Таблица %s | НЕ НАЙДЕНА в docx" % num)
            add(SRC_DOCX, "Таблица " + num, "нет", "нет", "нет", "в docx подписи/таблицы нет")
            continue
        emit_table(num, found[num][0], found[num][1])
    caps = emit_figures(blocks)
    for n in ["3.%d" % i for i in range(1, 10)]:
        if n not in caps:
            inv.append("Рисунок %s | НЕ НАЙДЕН" % n)
    with open(OUT / "ISHODNYE.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["источник", "таблица", "строка", "столбец", "значение", "позиция"])
        w.writerows(rows_out)
    (OUT / "ISHODNYE_INV.txt").write_text("\n".join(inv) + "\n", encoding="utf-8")
    print("строк CSV:", len(rows_out), "| записей перечня:", len(inv))
    print("\n".join(inv))


if __name__ == "__main__":
    main()
