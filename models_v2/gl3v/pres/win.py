"""Окно 2022–2025 рядом с full на слайдах (Ж-324 п. 8; толкование (131)): статус «подтверждена» — только если подтверждена на full и на 2022–2025 (`STAT/R11_ZNACH.csv`).

Числа берутся из ячеек `R11_ZNACH.csv` (генератор `stat.r11_znach`); в код ничего не вписано. Окно — пары с t⁺ в 2022 году и позже, вне окна выбора (dev); это не отложенная выборка 2026.
"""
from __future__ import annotations

import re

from .src import GL, Src, cm

R11 = f"{GL}/STAT/R11_ZNACH.csv"
CONF = "подтверждена по принятому критерию"
WIN = "2022–2025"
# начало «Гипотезы» строки FINAL_ZH5 -> (начало семейства R11, гипотеза R11); строки без пары (H1.1–H1.3, H1.7, H1.8) окна не имеют
MAP = (("H1 (официальная формулировка): гибрид", "точная", "H1.4"), ("H1.4:", "точная", "H1.4"), ("H1.5:", "точная", "H1.5"), ("H1.6:", "точная", "H1.6"),
       ("Гибрид против GJR", "справочное", "ext:gjr"), ("Гибрид против LSTM", "справочное", "ext:lstm"), ("Гибрид против GRU", "справочное", "ext:gru"))


def oos_row(src: Src, hyp_label: str, h: int) -> dict | None:
    """Строка R11 (full) окна 2022–2025 для строки гипотезы FINAL_ZH5; нет пары — None."""
    for pre, fam, hyp in MAP:
        if hyp_label.startswith(pre):
            r = src.row(R11, starts={"Семейство": fam}, **{"Окно": "full", "h": str(h), "Гипотеза": hyp})
            src.touched[(hyp, h)] = r  # слайд выпишет p Холма окна ячейкой-источником (`Slide.render`)
            return r
    return None


def window_ok(o: dict) -> bool:
    return o["Статус, 2022–2025"].startswith(CONF)


def combine(full_head: str, o: dict | None) -> str:
    """Статус строки с учётом окна 2022–2025. «подтверждена по принятому критерию» остаётся только при подтверждении и на full, и на окне."""
    if not full_head.startswith("подтверждена"):
        return full_head
    if o is None:
        return full_head + f"; окно {WIN} не считалось"
    p = cm(o["p Холма, 2022–2025"])
    if full_head.startswith(CONF):
        if window_ok(o):
            return f"{CONF} на full и на {WIN} (p Холма окна {p})"
        return f"подтверждена на full; на {WIN} не подтверждена (p Холма окна {p})"
    return full_head + f"; на {WIN}: {o['Статус, 2022–2025']} (p Холма окна {p})"


def overall(src: Src, full_head: str) -> str:
    """Итог H1 по трём горизонтам: «подтверждена…» — только если окно 2022–2025 подтверждает каждый горизонт; иначе — перечень статусов окна по h."""
    if not full_head.startswith(CONF):
        return full_head
    rows = {h: oos_row(src, MAP[0][0], h) for h in (1, 5, 22)}
    if all(window_ok(o) for o in rows.values()):
        return f"{CONF} на full и на {WIN} (на всех горизонтах)"
    per = "; ".join(f"h{h} — {rows[h]['Статус, 2022–2025']} (p Холма окна {cm(rows[h]['p Холма, 2022–2025'])})" for h in rows)
    return f"подтверждена на full; на {WIN} подтверждена не на всех горизонтах ({per})"


RE_CLAIM = re.compile(rf"на full и на {WIN} \(p Холма окна ([0-9][0-9,e\-]*)\)")
ALPHA = 5 / 100
