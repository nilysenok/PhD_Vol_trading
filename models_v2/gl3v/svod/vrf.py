"""Новые независимые проверки в сводке: VERIFY_KAL3.md, VERIFY_T3H.md, VERIFY_R3_H1.md (Р3-K-SV). Устаревшая фраза «нет строки с этим рядом» снимается там, где строка теперь есть."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

VERIFY_FILES = ("VERIFY_KAL3.md", "VERIFY_T3H.md", "VERIFY_R3_H1.md")
STALE = "нет строки с этим рядом"
ROW_OBJ = re.compile(r"^(HAR-J|XGBoost|LightGBM|Гибрид)\b.*?\bh(\d+)")


class Row(NamedTuple):
    file: str
    model: str
    h: int
    ids: tuple
    what: str
    verdict: str


def parse_verify(text: str, name: str, idmodel: dict) -> list:
    """Строки таблиц с колонкой «вердикт»: (файл, модель, h, ряды, что, вердикт); строки, не отнесённые к модели и h, пропущены."""
    rows, head, hs = [], None, []
    for ln in text.split("\n"):
        if not ln.startswith("|"):
            head = None
            continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if head is None:  # первая строка таблицы — шапка
            head = next((i for i, x in enumerate(c) if x.lower().startswith("вердикт")), -1)
            hs = c
            continue
        if set(ln) <= set("|-: ") or head < 0 or len(c) <= head:
            continue
        ids = tuple(re.findall(r"`([^`]+)`", c[0]))
        mo = ROW_OBJ.match(c[0].replace("`", ""))
        if len(hs) > 1 and hs[1] == "h" and c[1].isdigit():
            h = int(c[1])
            m = next((idmodel[(i, h)] for i in ids if (i, h) in idmodel), None)
            what = f"{ids[0]} {c[2]}" if ids else c[0]
        else:
            m, h, what = (mo.group(1), int(mo.group(2)), c[0].replace("`", "")) if mo else (None, 0, "")
        if m:
            rows.append(Row(name, m, h, ids, what, c[head].replace("*", "").split(":")[0].strip()))
    return rows


def read_verify(root: Path, mans: dict) -> tuple[list, list]:
    idm = {(v.sid, m.h): mod for (mod, _), m in mans.items() for v in m.vs}
    out, files = [], []
    for n in VERIFY_FILES:
        p = root / "docs/otchety/gl3v" / n
        if p.is_file():
            files.append(p)
            out += parse_verify(p.read_text(encoding="utf-8"), n.removesuffix(".md"), idm)
    return out, files


def verify_note(src: dict, m: str, h: int, sid: str | None) -> str:
    """Дописка к «Статус проверки»: прежняя строка VERIFY_R3_SIMP (без «нет строки», если ряд есть в новых файлах) и новые вердикты."""
    from . import ext
    rows = [r for r in src.get("verify", []) if (r.model, r.h) == (m, h)]
    base = ext.simple_check(src.get("sverify"), sid)
    if STALE in base and any(sid in r.ids for r in rows):
        base = ""
    new = "; ".join(dict.fromkeys(f"{r.file}: {r.what} — {r.verdict}" for r in rows))
    return "; ".join(x for x in (base, f"независимые проверки: {new}" if new else "") if x)
