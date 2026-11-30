"""Правила формулировок слайдов (решения владельца, толкования (47), (66)) и сканер «число вписано в генератор»."""
from __future__ import annotations

import ast
import re
from pathlib import Path

LATE_H = re.compile(r"\bh\s?(5|22)\b|H = (5|22)")
BARE_H1 = re.compile(r"H1(?![.\d])")
H1_QUALIFIERS = ("не подтвержд", "недостаточно", "частично", "по принятому критерию", "по горизонтам")  # статус H1 берётся из таблицы FINAL_ZH5 (выпуск R8: h1, h5 — по принятому критерию)
ACHIEVE = re.compile(r"(?<!не )(достиг|превзош|превосход)")
OTHER_H = re.compile(r"\bH[2-5]\b")
WINDOW = "2022–2025"
ALPHA = 5 / 100  # порог p Холма (45); не float-константа — сканер `scan_numbers` запрещает числа в коде
NUM_LITERAL =re.compile(r"\d[.,]\d{2,}|\d\s?%")


def strip_original(text: str) -> str:
    """Убрать раздел «Первоначальное утверждение» (там цитаты старого слайда, их правила не касаются)."""
    out, skip = [], False
    for ln in text.splitlines():
        if ln.startswith("## "):
            skip = ln.startswith("## Первоначальное")
        if not skip:
            out.append(ln)
    return "\n".join(out)


BARE_H = re.compile(r"\s*h\s?(5|22)\s*")
STATUS = re.compile(r"—\s*(?:не\s+)?подтвержд")  # перечень статусов «h5 — не подтверждена»: это не подпись гибрида


def mention_segments(ln: str) -> list[str]:
    """Подписи упоминаний h5/h22 в строке: отрезки, на которые строка делится по ячейкам таблицы («|») и по «;» и где есть упоминание горизонта.
    Пропускаются ячейка со ссылкой на источник (`…`) и отрезок статуса «h5 — не подтверждена». Ячейка из одного «h22» (столбец горизонта) подписи не несёт:
    её подпись — вся строка таблицы (подпись стоит в ячейке статуса); строка своего горизонта, поэтому соседние горизонты не мешают."""
    out = []
    for c in (c for c in ln.split("|") if "`" not in c):
        if BARE_H.fullmatch(c):
            out.append(ln)
        out += [s for s in c.split(";") if LATE_H.search(s) and not BARE_H.fullmatch(s) and not STATUS.search(s)]
    return out


def check_text(text: str) -> list[str]:
    """Нарушения правил подписи в тексте слайда (пусто — чисто)."""
    bad = []
    for i, ln in enumerate(strip_original(text).splitlines(), 1):
        low = ln.lower()
        if BARE_H1.search(ln) and "подтвержд" in low and not any(q in low for q in H1_QUALIFIERS):
            bad.append(f"{i}: H1 подана как подтверждённая без статуса по горизонтам или оговорки (66): {ln[:90]}")
        if "гибрид" in low and LATE_H.search(ln):
            for seg in mention_segments(ln):  # каждое упоминание горизонта — со своей подписью канала, а не одна на строку (R7, дефект 2: VERIFY_R7)
                for m in LATE_H.finditer(seg):
                    h = m.group(1) or m.group(2)
                    if not re.search(rf"T4C\d+H{h}\.F", seg):  # выпуск FIX R8 и позже, (114): гибрид h5/h22 подписан каналом блока `hybrid` манифеста; резерва по (47) нет
                        bad.append(f"{i}: гибрид h{h} без подписи канала T4C<цикл>H{h}.F в своём упоминании (114): {seg.strip()[:90]}")
            if ACHIEVE.search(low):
                bad.append(f"{i}: достижение гибрида заявлено в строке с горизонтом h5/h22 (достижение — только по таблице статуса): {ln[:90]}")
        if re.search(r"заверш[её]н", low) and "не объявл" not in low and "не заверш" not in low:
            bad.append(f"{i}: объявлено завершение проекта: {ln[:90]}")
        if OTHER_H.search(ln) and "подтвержд" in low and "не " not in low and "требу" not in low:
            bad.append(f"{i}: H2–H5 названа подтверждённой без пересчёта главы 4: {ln[:90]}")
    return bad


def check_window(text: str) -> list[str]:
    """Окно 2022–2025 рядом с full (Ж-324 п. 8): «подтверждена по принятому критерию» — только с окном в той же строке; «подтверждена на full и на окне» — только при p Холма окна ниже порога (45)."""
    bad = []
    for i, ln in enumerate(strip_original(text).splitlines(), 1):
        if "подтверждена по принятому критерию" in ln.lower() and WINDOW not in ln:
            bad.append(f"{i}: «подтверждена по принятому критерию» без окна {WINDOW} рядом с full (Ж-324 п. 8): {ln[:90]}")
        for m in re.finditer(rf"на full и на {WINDOW} \(p Холма окна ([0-9][0-9,e\-]*)\)", ln):
            if float(m.group(1).replace(",", ".")) >= ALPHA:
                bad.append(f"{i}: «подтверждена» на {WINDOW} при p Холма окна {m.group(1)} не меньше порога (45): {ln[:90]}")
    return bad


def check_ceiling(text: str) -> list[str]:
    """Слайд с числами гибрида обязан нести слова «потолок» и «после просмотра» (Р7-SVOD10): гибрид выбран после просмотра результатов, число — потолок до отложенной проверки."""
    body = strip_original(text).lower()
    if "гибрид" in body and not ("потолок" in body and "после просмотра" in body):
        return ["числа гибрида без слов «потолок» и «после просмотра» (114)"]
    return []


def scan_numbers(source: str) -> list[str]:
    """Числа, вписанные в код генератора: float-константы, десятичные дроби и проценты внутри строк. Целые и идентификаторы таблиц допустимы."""
    bad = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                bad.append(f"строка {node.lineno}: float {node.value}")
            elif isinstance(node.value, str) and NUM_LITERAL.search(node.value):
                bad.append(f"строка {node.lineno}: число в строке «{node.value[:40]}»")
    return bad


def scan_dir(pkg: Path) -> dict[str, list[str]]:
    return {p.name: r for p in sorted(pkg.glob("*.py")) if (r := scan_numbers(p.read_text(encoding="utf-8")))}
