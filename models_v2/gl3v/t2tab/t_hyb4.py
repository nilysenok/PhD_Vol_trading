"""Таблица 2.10, достройка: архивные QLIKE стратегий V1–V7 (сохранённые таблицы старой программы), механизмы итогового гибрида и итог цикла 4 по h.

Источники закрыты: `moex_volatility/results/final/tables/{hybrid_strategies_v2,strategies_v3}.csv`, `T4/C4/{C4_CARD,C4_DEV,C4_FULL}.md`, `T4/C2/C2_CARD.md` (sha — в снимке)."""
from __future__ import annotations

import csv
import re

from . import src

TAB = src.ROOT / "moex_volatility/results/final/tables"
C4, C2 = src.G / "T4/C4", src.G / "T4/C2"
V_SRC = {"V1_Adaptive": ("hybrid_strategies_v2.csv", "V1_Adaptive"), "V2_MultiVal": ("hybrid_strategies_v2.csv", "V2_MultiVal"),
         "V3_Regime": ("hybrid_strategies_v2.csv", "V3_Regime"), "V4_Shrinkage": ("hybrid_strategies_v2.csv", "V4_Shrinkage"),
         "V5_Combined": ("hybrid_strategies_v2.csv", "V5_Combined"), "V6_TrimmedW": ("strategies_v3.csv", "V6_TrimmedW"),
         "V7_Rolling_W20": ("strategies_v3.csv", "V7_Rolling"), "SimpleAvg": ("strategies_v3.csv", "SimpleAvg")}
YEARS = tuple(str(y) for y in range(2017, 2026))
TOL = 1e-9
BASE = {"H": "канал H (HAR-семейство: HAR-J, на h=5 HAR-C)", "X": "XGBoost", "L": "LightGBM"}
NOT_SELECTED = "Новых ступеней цикла 4 не принято"


def _rows(name: str) -> list:
    with open(TAB / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mean(fname: str, col: str, h: str) -> tuple:
    v = [float(r[col]) for r in _rows(fname) if r["horizon"] == h and r["year"] in YEARS]
    if len(v) != len(YEARS):
        raise ValueError(f"{fname}/{col}: h={h}, лет {len(v)} вместо {len(YEARS)}")
    return sum(v) / len(v), len(v)


def archive_qlike(col_id: str) -> dict:
    """{h: (среднее по 9 годам 2017–2025, число лет)} столбца V из сохранённой таблицы; лет не 9 — ValueError."""
    fname, col = V_SRC[col_id]
    return {h: _mean(fname, col, h) for h in ("1", "5", "22")}


def cross_check() -> dict:
    """Столбцы V1, V2 есть в обоих файлах: {имя: [h, где средние различаются]}; взят hybrid_strategies_v2.csv."""
    return {c: [h for h in ("1", "5", "22") if abs(_mean("hybrid_strategies_v2.csv", c, h)[0] - _mean("strategies_v3.csv", c, h)[0]) > TOL] for c in ("V1_Adaptive", "V2_MultiVal")}


def cross_row() -> dict:
    x = cross_check()
    txt = "; ".join(f"{c}: " + (f"средние различаются на h = {', '.join(hs)}" if hs else "совпадает по всем h") for c, hs in x.items())
    return {"part": "архив, сверка файлов", "id": "V1, V2: hybrid_strategies_v2 против strategies_v3", "original_docx": "", "original_block": "",
            "fact": f"{txt}; в таблицу взят hybrid_strategies_v2.csv (в strategies_v3.csv столбцов V3–V5 нет)", "source": "moex_volatility/results/final/tables", "docx_number": "2.8"}


def archive_text(col_id: str) -> str:
    q = archive_qlike(col_id)
    fname, col = V_SRC[col_id]
    nums = "; ".join(f"h={h}: {m:.4f}" for h, (m, _) in q.items())
    return f"архив (старая программа): QLIKE, среднее по годам 2017–2025 — {nums} (moex_volatility/results/final/tables/{fname}, столбец {col}); в gl3v не пересчитывалась"


def _md_cells(path, first: str, key_col: int, key: str | None = None) -> list:
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        c = [x.strip().replace("**", "").replace("`", "") for x in ln.strip().strip("|").split("|")] if ln.startswith("|") else []
        if len(c) > key_col and re.match(first, c[0]) and (key is None or c[key_col] == key):
            out.append(c)
    return out


def mechanisms() -> list:
    """E1–E6 из лестницы C4_CARD (слот, ступень, определение, параметров, контроль) и D1 из C2_CARD (сложность)."""
    rows = []
    for c in _md_cells(C4 / "C4_CARD.md", r"^S\d$", 1):
        rows.append((c[1], c[2], f"параметров: {c[3]}; контроль (плацебо): {c[4]}", "C4_CARD.md разд. 2"))
    for c in _md_cells(C2 / "C2_CARD.md", r"^\d+$", 2, "D1"):
        rows.append(("D1", c[3], f"сложность ступени {c[6]} (шкала правила выбора, не число коэффициентов); контроль: {c[5]}; число коэффициентов — "
                     "нет источника (искали: C2_CARD.md, C4_CARD.md, STAT/SLOZHNOST.csv — строк гибрида нет)", "C2_CARD.md разд. 2"))
    return rows


def _blocks(path) -> dict:
    """{h: текст абзаца «**Итог.** …»} из C4_FULL.md / C4_DEV.md."""
    out, h = {}, None
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## h = (\d+)", ln)
        h = m.group(1) if m else h
        if h and ln.startswith("**Итог.**"):
            out[h] = ln[len("**Итог.**"):].replace("**", "").strip()
    return out


def _sentence(text: str, start: str) -> str:
    return next((s.strip() for s in text.split(". ") if s.strip().startswith(start)), f"нет источника: фразы «{start}…» в итоге")


def bases() -> dict:
    """{h: имя базы B0 итогового гибрида} из итогов C4_FULL.md («B0 = L» → LightGBM)."""
    out = {}
    for h, t in _blocks(C4 / "C4_FULL.md").items():
        m = re.search(r"B0 = (\w)", t)
        out[h] = BASE.get(m.group(1), "нет источника") if m else "нет источника"
    return out


def share_row() -> dict:
    b = bases()
    return {"part": "доля HAR-J в гибриде", "id": "21 % (h1) → 48 % (h22)", "original_docx": "", "original_block": "блок Ж-314, строка 810",
            "fact": ("не воспроизводится: итоговая конструкция — не смесь с весами, веса HAR-J не задаются; "
                     f"база итога по h: h=1 — {b['1']} (над ней D1), h=5 — {b['5']} (резерв), h=22 — {b['22']} (резерв)"),
            "source": "блок Ж-314 п. 10.5; docs/otchety/gl3v/T4/C4/C4_FULL.md", "docx_number": "2.8"}


def final_by_h() -> list:
    full, dev = _blocks(C4 / "C4_FULL.md"), _blocks(C4 / "C4_DEV.md")
    rows, b = [], bases()
    for h in ("1", "5", "22"):
        t = full[h]
        res = f"{t.split('. ')[0]}; база B0 = {b[h]}"
        rows.append({"part": "итоговый гибрид, цикл 4 (full 2017–2025, шкала О)", "id": f"h={h}", "original_docx": "", "original_block": "",
                     "fact": f"{res}; {_sentence(t, 'Абляци')}; {_sentence(t, 'p DM')}; dev: {dev[h].split('. ')[0]}",
                     "source": "docs/otchety/gl3v/T4/C4/C4_FULL.md, C4_DEV.md (Итог)", "docx_number": "2.8"})
    return rows


def not_selected_count() -> int:
    return sum(NOT_SELECTED in t for t in _blocks(C4 / "C4_DEV.md").values())


def rows() -> list:
    out = [{"part": "механизмы итогового гибрида (формулы)", "id": i, "original_docx": "", "original_block": "",
            "fact": f"{d}; {p}", "source": s, "docx_number": "2.8"} for i, d, p, s in mechanisms()]
    n = not_selected_count()
    out.append({"part": "механизмы итогового гибрида (формулы)", "id": "принятие ступеней E1–E6", "original_docx": "", "original_block": "",
                "fact": f"на dev цикла 4 новых ступеней не принято на {n} из 3 горизонтов (C4_DEV.md, Итог); принята только D1 на h=1 (из цикла 2)",
                "source": "docs/otchety/gl3v/T4/C4/C4_DEV.md", "docx_number": "2.8"})
    return out + final_by_h() + [share_row()]
