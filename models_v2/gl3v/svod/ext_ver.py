"""Источники простых версий сводки: VERIFY_R3_SIMP.md и KAL3_OSN.csv (выбор калибровки по (37)). Вынесено из `ext.py` (лимит 200 строк)."""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

SIMPLE_VERIFY = "docs/otchety/gl3v/VERIFY_R3_SIMP.md"
SIMPLE_WAIT = "ждёт Р3-V-SIMP"
KAL3_COLS = ("mode", "series", "h", "selected", "M17_full_KL0", "M17_full")


def read_kal3(path: Path, cal, num) -> tuple[dict, dict, list]:
    """`KAL/KAL3_OSN.csv`: (ряд, h) -> Cal выбора по правилу (24); (ряд, h) -> Cal «справочно (КЛ перенесена)»; отказы. Нет файла — пусто."""
    if not path.is_file():
        return {}, {}, []
    sel, ref = {}, {}
    with path.open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        probs = [f"KAL3_OSN: нет столбца {c}" for c in KAL3_COLS if c not in (rd.fieldnames or [])]
        for r in rd if not probs else []:
            dst = sel if r["mode"].startswith("выбор") else ref if r["mode"].startswith("справочно") else None
            k = (r["series"], int(r["h"]))
            if dst is None:
                probs.append(f"KAL3_OSN: неизвестный режим {r['mode']!r}")
            elif k in dst:
                probs.append(f"KAL3_OSN: повторная строка {k} ({r['mode']})")
            else:
                dst[k] = cal(r["selected"], num(r["M17_full_KL0"]) if r["M17_full_KL0"] else None, num(r["M17_full"]) if r["M17_full"] else None)
    return sel, ref, probs


def read_simple_verify(root: Path) -> tuple[object, list]:
    """VERIFY_R3_SIMP.md: «ждёт Р3-V-SIMP» или (sha12, строки (объект, вердикт) таблицы после заголовка «Вердикт»)."""
    p = root / SIMPLE_VERIFY
    if not p.is_file():
        return SIMPLE_WAIT, []
    raw = p.read_bytes()
    rows, on = [], False
    for ln in raw.decode("utf-8").split("\n"):
        if ln.startswith("#"):
            on = "ердикт" in ln
        elif on and ln.startswith("|"):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if len(c) >= 2 and set("".join(c[:2])) - set("-: "):
                rows.append((c[0], c[1].strip("*")))
    return (hashlib.sha256(raw).hexdigest()[:12], rows[1:] if rows else []), []  # первая строка таблицы — шапка


def simple_check(sv, sid: str | None) -> str:
    """Дописка к «Статус проверки» строки с простой версией."""
    if sid is None or sv is None:
        return ""
    if isinstance(sv, str):
        return f"простая версия: {sv}"
    sha, rows = sv
    pat = re.compile(r"(?<![\w.])" + re.escape(sid) + r"(?![\w])(?!\.\w)")
    for obj, verdict in rows:
        if pat.search(obj):
            return f"простая версия {sid}: {verdict} (VERIFY_R3_SIMP, sha {sha})"
    return f"простая версия {sid}: в VERIFY_R3_SIMP (sha {sha}) нет строки с этим рядом"
