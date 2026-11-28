"""Таблица 2.10 (docx 2.8): ансамблевые стратегии V1–V7 — архивное описание и архивные QLIKE; итоговый гибрид — по записанным отчётам T4 (цикл 1, затем цикл 4 в t_hyb4)."""
from __future__ import annotations

import csv

from . import src, t_hyb4

C1_DEV = src.G / "T4/C1/C1_DEV.md"
C1_CH = src.G / "T4/C1/C1_CHANNELS.csv"
BLOCK_V = {"V1": "Выбор лучшего бустинга и линейное смешивание с HAR-J", "V2": "Трёхкомпонентная смесь, валидационное окно два года",
           "V3": "Режимно-зависимый выбор", "V4": "Сжатие весов к равным", "V5": "Сочетание V3 и V4",
           "V6": "Исключение наиболее отклоняющегося прогноза", "V7": "Скользящие веса на основе обратной QLIKE"}  # блок Ж-314, строки 798–804


def archive() -> list:
    rows = []
    for lab, v in src.ishodnye("Таблица 2.8"):
        name = lab.split(": ")[1]
        rows.append({"part": "архив V1–V7", "id": name, "original_docx": v["Метод комбинирования"], "original_block": BLOCK_V[name[:2]],
                     "fact": t_hyb4.archive_text(name) + "; прямого соответствия в gl3v нет: итоговая архитектура — ступени T4 (см. ниже)",
                     "source": "DISS/ISHODNYE.csv (docx 2.8); блок Ж-314 п. 10.5; moex_volatility/results/final/tables", "docx_number": "2.8"})
    rows.append({"part": "архив, вне V1–V7", "id": "SimpleAvg", "original_docx": "", "original_block": "равные веса",
                 "fact": t_hyb4.archive_text("SimpleAvg") + "; ближайший механизм gl3v — E1 (равные веса H, X, L, цикл 4)",
                 "source": "moex_volatility/results/final/tables/strategies_v3.csv", "docx_number": "2.8"})
    rows.append(t_hyb4.cross_row())
    return rows


def _md_table(path) -> list:
    head, out = None, []
    for ln in path.read_text().splitlines():
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if head is None and "scale" in cells:
            head = cells
        elif head and len(cells) == len(head) and not set(cells[0]) <= set(":-"):
            out.append(dict(zip(head, cells)))
    return out


def final_hybrid() -> list:
    rows = []
    for r in _md_table(C1_DEV):
        if r["scale"] != "O":
            continue
        rows.append({"part": "итоговый гибрид, цикл 1 (dev 2017–2021, шкала О)", "id": f"h={r['h']}",
                     "original_docx": "", "original_block": "",
                     "fact": f"ветка {r['branch']}, база B0={r['B0']}, цепочка ступеней {r['chain']}; D1: HAR-J {r['D1_H']}, итог F {r['D1_F']}, F против H {r['dF_vs_H_pct']} % (меньше нуля — лучше)",
                     "source": src.rel(C1_DEV), "docx_number": "2.8"})
    with open(C1_CH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"part": "каналы гибрида (D1, среднее зёрен)", "id": f"h={r['h']} канал {r['channel']}", "original_docx": "", "original_block": "",
                         "fact": f"D1 {float(r['d1_seed_mean']):.4f}; заморожено {r['d1_frozen']}", "source": src.rel(C1_CH), "docx_number": "2.8"})
    return rows + t_hyb4.rows()


def t210() -> list:
    return archive() + final_hybrid()
