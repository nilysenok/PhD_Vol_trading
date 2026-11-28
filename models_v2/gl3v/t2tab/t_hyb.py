"""Таблица 2.10 (docx 2.8): ансамблевые стратегии V1–V7 — архивное описание; итоговый гибрид — по записанным отчётам T4 (до цикла 4)."""
from __future__ import annotations

import csv

from . import src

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
                     "fact": "не пересчитывалась в gl3v: итоговая архитектура — ступени T4 (см. ниже); прямого соответствия V1–V7 в файлах листа нет",
                     "source": "DISS/ISHODNYE.csv (docx 2.8); блок Ж-314 п. 10.5", "docx_number": "2.8"})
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
    rows.append({"part": "итоговый гибрид", "id": "после цикла 4", "original_docx": "", "original_block": "",
                 "fact": "формулы механизмов, число параметров и абляция итоговой конфигурации — после цикла 4 (цикл идёт)",
                 "source": "docs/zadaniya/2026-11-28_gl3v_k4.md", "docx_number": "2.8"})
    rows.append({"part": "доля HAR-J в гибриде", "id": "21 % (h1) → 48 % (h22)", "original_docx": "", "original_block": "блок Ж-314, строка 810",
                 "fact": "не проверена: у нелинейной цепочки T4 нет непосредственно сопоставимых линейных весов; веса не задаются (блок, строка 814)",
                 "source": "блок Ж-314 п. 10.5", "docx_number": "2.8"})
    return rows


def t210() -> list:
    return archive() + final_hybrid()
