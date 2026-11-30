"""Вывод таблиц OTD: csv и md с шапкой (статус, sha256 входов, код)."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .src import DASH, cell

PKG = Path(__file__).resolve().parent
STATUS = "разработка, после аудита"
GEN = "python3 -W ignore -m models_v2.gl3v.otd.build --write | --check | --check-known"
HEAD_RE = re.compile(r"Код: git [0-9a-f]{40}")


@dataclass
class Section:
    title: str
    cols: list
    rows: list
    note: str = ""
    hide: tuple = ()
    key: int = 1  # число ведущих столбцов — ключ строки (длинный csv)
    tag: str = ""  # значение столбца «раздел» в csv
    body: str = ""  # текст раздела вместо таблицы (вставляется как есть; столбцы и строки пусты)


@dataclass
class Doc:
    name: str  # OTD_T1 …
    title: str
    notes: list
    sections: list
    used: dict = field(default_factory=dict)  # входы: путь -> sha256
    long: bool = False  # csv в длинном виде (разделы с разными столбцами)


def code_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(PKG.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def head_sha(root: Path) -> str:
    """git sha HEAD репозитория корня; нет git — пометка (синтетический корень)."""
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return "нет git"
    out = r.stdout.strip()
    return out if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", out) else "нет git"


def csv_text(doc: Doc) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if doc.long:
        w.writerow(["раздел", "строка", "показатель", "значение", "источник"])
        for s in doc.sections:
            i_src = s.cols.index("Источник")
            for r in s.rows:
                key = " | ".join(r[:s.key])
                for j, c in enumerate(s.cols):
                    if j >= s.key and j != i_src:
                        w.writerow([s.tag or s.title, key, c, r[j], r[i_src]])
        return buf.getvalue()
    cols = doc.sections[0].cols
    multi = len(doc.sections) > 1
    w.writerow((["раздел"] if multi else []) + cols)
    for s in doc.sections:
        if s.cols != cols:
            raise ValueError(f"{doc.name}: разделы с разными столбцами нельзя писать широким csv")
        for r in s.rows:
            w.writerow(([s.tag or s.title] if multi else []) + r)
    return buf.getvalue()


CODE_RE = re.compile(r"sha256 модулей `models_v2/gl3v/otd/` ([0-9a-f]{12})")


def md_text(doc: Doc, head: str, code: str | None = None) -> str:
    """`code` — sha кода из записи уже написанного файла (класс № 230 а: правка модуля после записи не краснит `--check`); нет — sha живых модулей."""
    L = [f"# {doc.title}", "", f"Статус: **{STATUS}.**",
         f"Код: git {head}; sha256 модулей `models_v2/gl3v/otd/` {code or code_sha()[:12]}.",
         f"Генератор: `{GEN}`; времени в тексте нет, `--check` пересобирает и сверяет побайтно (строка «Код: git» — по формату).",
         "Входы (sha256, первые 12 знаков): " + "; ".join(f"`{k}` {v[:12]}" for k, v in sorted(doc.used.items())), ""]
    L += [*doc.notes, ""]
    for s in doc.sections:
        keep = [i for i, c in enumerate(s.cols) if c not in s.hide]
        L += [f"## {s.title}", ""] + ([s.note, ""] if s.note else [])
        if s.body:
            L += [s.body, ""]
            continue
        L.append("| " + " | ".join(cell(s.cols[i]) for i in keep) + " |")
        L.append("|" + "---|" * len(keep))
        for r in s.rows:
            L.append("| " + " | ".join(cell(r[i]) if r[i] != "" else DASH for i in keep) + " |")
        L.append("")
    return "\n".join(L)


def norm(text: str) -> str:
    """Сравнение при проверке: строка «Код: git <sha>» — только по формату (HEAD меняется при каждом коммите)."""
    return HEAD_RE.sub("Код: git HEAD", text).replace("Код: git нет git", "Код: git HEAD")
