"""Разделы 7–8, дополнения круга 2: сверка дополнений с независимым расчётом аналитиков, оговорка об окне full (PRAVILA п. 0.5).
Числа — из csv; ссылки на гейты и файлы — разбором GATES.md и OTCHET.md листов."""
from __future__ import annotations

import re

from . import itog_gates as G
from .itog_base import Data, dec, intf
from .itog_s0 import HS, SPEC_ITOG

ANALYST = re.compile(r"аналитик", re.I)
K2 = {"h22": "cikly/K2_h22.md", "spec": "cikly/K2_spec.md", "h5": "cikly/K2_h5.md"}
NO_RECHECK = re.compile(r"Повторная независимая проверка[^.]*не проводилась")
RULES = "PRAVILA.md"
WIN_KEY = re.compile(r"в него входят (\d+) пар")


def blocks(text: str) -> list[tuple[str, str]]:
    out, cur, buf = [], None, []
    for line in text.splitlines():
        m = G.GATE_HEAD.match(line)
        if line.startswith("## "):
            if cur:
                out.append((cur, "\n".join(buf)))
            cur, buf = (m.group(1) if m else None), []
        elif cur:
            buf.append(line)
    if cur:
        out.append((cur, "\n".join(buf)))
    return out


def analyst_gates(D: Data, sheet: str) -> list[str]:
    text = (D.base / f"{sheet}/GATES.md").read_text(encoding="utf-8") if (D.base / f"{sheet}/GATES.md").exists() else ""
    head = {g.gid: g.title for g in G.parse_gates(text)}
    return [gid for gid, body in blocks(text) if ANALYST.search(head.get(gid, "") + "\n" + body)]


def analyst_block(D: Data) -> list[str]:
    rows, sheets_ok, sheets_no = [], [], []
    for sheet in ("h22", "spec", "h5", "razl"):
        ids = analyst_gates(D, sheet)
        otchet = (D.base / f"{sheet}/OTCHET.md").read_text(encoding="utf-8") if (D.base / f"{sheet}/OTCHET.md").exists() else ""
        (sheets_ok if ids and K2.get(sheet) and (D.base / K2[sheet]).exists() else sheets_no).append(sheet)
        rows.append(f"- {sheet}: " + (f"сверка с числами аналитика записана в гейтах {', '.join(ids)}" if ids else "записи о сверке с числами аналитика в `GATES.md` нет")
                    + (f"; файл аналитика `docs/plany/xgb/{K2[sheet]}`" if sheet in K2 else "; файла аналитика круга 2 для листа нет")
                    + ("; повторная независимая проверка правок не проводилась (запись листа)" if NO_RECHECK.search(otchet) else "") + ".")
    head = ("Дополнения круга 2 независимым агентом-проверяющим не перепроверялись построчно: сверены с независимым расчётом аналитиков круга 2 "
            f"(`docs/plany/xgb/{K2['h22']}`, `{K2['spec']}`) — запись о сверке найдена на листах: {', '.join(sheets_ok) or 'нет'}; "
            f"не найдена на листах: {', '.join(sheets_no) or 'нет'}.")
    return [head, ""] + rows


H22_BOOT_ROW = re.compile(r"^\|\s*мой собственный бутстрап, блок \S+: доля\s*\|")
H22_BOOT_NOTE = re.compile(r"^Мой бутстрап на B")
H22_HEAD = re.compile(r"^\|\s*величина\s*\|")


def quoted(lines: list[str], idx: int, rel: str) -> str:
    return f"> `{rel}:{idx + 1}`: {lines[idx]}"


def h22_boot_block(D: Data) -> list[str]:
    """Расхождение собственного бутстрапа проверяющего h22 с функцией проекта: строки файла проверки дословно (путь:строка), без чисел в генераторе."""
    rel = "docs/plany/xgb/proverki/VERIFY_H22.md"
    p = D.base / "proverki/VERIFY_H22.md"
    lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    row = next((i for i, ln in enumerate(lines) if H22_BOOT_ROW.search(ln)), None)
    if row is None:
        return [D.gap("proverki/VERIFY_H22.md", "нет строки «мой собственный бутстрап» в таблице раздела 1")]
    head = max((i for i in range(row) if H22_HEAD.search(lines[i])), default=None)
    note = next((i for i, ln in enumerate(lines) if H22_BOOT_NOTE.search(ln)), None)
    out = ["Независимая проверка h22: собственный бутстрап проверяющего даёт долю выборок, отличную от числа в csv листа (в файле проверки «автор» — csv `h22/`, «моё» — проверяющий; "
           "строки файла проверки дословно, путь:строка):", ""]
    out += [x for i in (head, row, note) if i is not None for x in (quoted(lines, i, rel), ">")]
    return out[:-1]


def window_note(D: Data) -> str:
    text = (D.base / RULES).read_text(encoding="utf-8") if (D.base / RULES).exists() else ""
    line = next((i for i, ln in enumerate(text.splitlines(), 1) if WIN_KEY.search(ln)), None)
    said = WIN_KEY.search(text)
    parts = []
    for h in HS:
        r = D.one(SPEC_ITOG, spec="cur", h=h)
        a, b = D.num(r, "n_rows"), D.num(r, "n_rows_strict")
        m, ms = D.num(r, "M17"), D.num(r, "M17_strict")
        if None not in (a, b, m, ms):
            parts.append(f"h{h}: {intf(a - b)} пар (М17 основного окна {dec(m)}, строгого {dec(ms)})")
    return (f"В `{RULES}` п. 0.5 (строка {line if line else '?'}) указано «{said.group(1) if said else '?'} пар» с датой цели в январе 2026 года для всех h; "
            f"по csv листа spec (`spec/S2_ITOG.csv`) число пар основного окна сверх строгого: {'; '.join(parts)}. Правила не правились; "
            "основное окно — по дате прогноза, как в выпуске R14, строгое показано рядом в каждой таблице.")
