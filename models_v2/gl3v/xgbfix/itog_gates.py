"""Реестр гейтов листов (разбор GATES.md) и вердикты независимых проверок (VERIFY_*.md); отступления листов дословно."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

GATE_HEAD = re.compile(r"^## (G\d+[a-z]?)\b(.*)$")
EVID = re.compile(r"^EVIDENCE\b(.*)$")
PAREN = re.compile(r"\([^)]*\)")


@dataclass
class Gate:
    gid: str
    title: str
    evidence: list[str] = field(default_factory=list)
    pending: int = 0
    abandon_open: bool = False

    @property
    def closed(self) -> bool:
        return bool(self.evidence) and self.pending == 0 and not self.abandon_open


def evidence_text(rest: str) -> str:
    """Содержимое строки EVIDENCE после необязательной скобки и двоеточия; пусто — значит не заполнено."""
    t = PAREN.sub("", rest, count=1).strip()
    return t[1:].strip() if t.startswith(":") else t


def is_pending(content: str) -> bool:
    return not content or content.lower().startswith("pending")


def parse_gates(text: str) -> list[Gate]:
    gates: list[Gate] = []
    cur: Gate | None = None
    abandon_at = None
    for line in text.splitlines():
        if line.startswith("## "):
            m = GATE_HEAD.match(line)
            cur = Gate(m.group(1), m.group(2).strip(" .—-")) if m else None
            abandon_at = None
            if cur:
                gates.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("ABANDON:"):
            cur.abandon_open, abandon_at = True, True
        elif abandon_at and re.match(r"^#{3,4} ", line) and "закрыт" in line:
            cur.abandon_open = False
        m = EVID.match(line)
        if m:
            c = evidence_text(m.group(1))
            if is_pending(c):
                cur.pending += 1
            else:
                cur.evidence.append(c)
    return gates


def sheet_registry_line(text: str) -> tuple[int, int] | None:
    """«закрыто N из M» из строки реестра самого листа."""
    m = re.findall(r"закрыто (\d+) из (\d+)", text)
    return (int(m[-1][0]), int(m[-1][1])) if m else None


def registry_claims(text: str) -> list[tuple[int, int]]:
    """Все записи «закрыто N из M» в файле (у листа с двумя кругами их две)."""
    return [(int(a), int(b)) for a, b in re.findall(r"закрыто (\d+) из (\d+)", text)]


def summarize(gates: list[Gate]) -> dict:
    return {
        "total": len(gates),
        "closed": sum(g.closed for g in gates),
        "abandon": sum(g.abandon_open for g in gates),
        "pending": sum(g.pending for g in gates),
        "open": [g.gid for g in gates if not g.closed],
    }


def first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def remark_titles(text: str) -> list[str]:
    """Заголовки замечаний проверяющего: нумерованные пункты раздела «Замечания …»."""
    out, inside = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = "Замечания" in line
            continue
        m = re.match(r"^\d+\.\s+(.*)$", line) if inside else None
        if m:
            out.append(_title(m.group(1)))
    return out


def _title(body: str) -> str:
    b = re.match(r"\*\*(.+?)\*\*(.*)$", body)
    if b:
        t = b.group(1).strip()
        if len(t) < 25:
            t = f"{t} {b.group(2).strip()}"
    else:
        t = body
    t = re.sub(r"\s+", " ", t.replace("**", "")).strip()
    return t if len(t) <= 160 else t[:157].rstrip() + "…"


def sections(text: str, pattern: str) -> list[tuple[str, str]]:
    """Разделы второго уровня, заголовок которых начинается с pattern: (заголовок, тело дословно)."""
    out, head, buf = [], None, []
    for line in text.splitlines() + ["## "]:
        if line.startswith("## "):
            if head is not None:
                out.append((head, "\n".join(buf).strip("\n")))
            head, buf = (line[3:].strip(), []) if re.match(pattern, line[3:].strip()) else (None, [])
        elif head is not None:
            buf.append(line)
    return out
