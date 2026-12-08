"""Лист ЗК-Л3: список умолчаний У1–У14 со статусом после блока X-032 (`UMOLCHANIYA_U1_U14.md`).

Тексты — дословно из `krug_11/UMOLCHANIYA.md` (У1–У13) и записи журнала X-030 (У14); без пересказа. Запись журнала — первая запись X-026…X-030, где номер назван. Статус после X-032 — по тексту блока владельца
(`zadaniya/X032_blok.md`): названные в скобках в п. 1 — «принято владельцем»; «Правила У13 оставить как есть» — «оставлено как есть»; остальные — «техническое» (решения исполнителя о способе счёта, без решения владельца)."""
from __future__ import annotations

import re

from .st44_src import Doc

N = 14
OWNER, ASIS, TECH = "принято владельцем (X-032, 08.12.2026)", "оставлено как есть (X-032, 08.12.2026)", "техническое"
SECTION = re.compile(r"^## (X-\d+)\b", re.M)


def texts(doc: Doc) -> dict:
    """{номер: дословный текст} — У1–У13 из файла круга 11, У14 из журнала (строка «- Умолчание У14 (без владельца): …»)."""
    out, cur = {}, None
    for ln in doc.text("umol11").splitlines():
        m = re.match(r"- У(\d+)\. (.*)", ln)
        if m:
            cur = int(m.group(1))
            out[cur] = m.group(2).strip()
        elif cur and ln.startswith("  "):
            out[cur] += " " + ln.strip()
    j = re.search(r"^- Умолчание У14 \(без владельца\): (.*)$", doc.text("zhurnal"), re.M)
    if not j:
        raise ValueError("в журнале нет записи об У14")
    out[14] = j.group(1).strip()
    return out


def journal(doc: Doc) -> dict:
    """{номер: (запись журнала X-0NN, номер строки)} — первая строка записей X-026…X-030, где Уn определено: пункт «- Уn.», «- Умолчание Уn (…)» или «Уn — …» в перечне."""
    out, sec = {}, None
    for i, ln in enumerate(doc.text("zhurnal").splitlines(), 1):
        m = SECTION.match(ln)
        if m:
            sec = m.group(1)
        if sec and "X-026" <= sec <= "X-030":
            for k in range(1, N + 1):
                if k not in out and re.search(rf"(^- (Умолчание )?У{k}(?!\d)|(?<![\d–])У{k} — )", ln):
                    out[k] = (sec, i)
    return out


def decisions(doc: Doc) -> tuple:
    """(принято владельцем: {номера}, оставлено как есть: {номера}) — из текста блока X-032."""
    t = doc.text("blok")
    own = re.search(r"\((У\d+(?:, У\d+)+)\)", t)
    asis = re.search(r"Правила (У\d+) оставить как есть", t)
    if not own or not asis:
        raise ValueError("в блоке X-032 не нашлись решения об умолчаниях")
    nums = lambda s: {int(x) for x in re.findall(r"У(\d+)", s)}  # noqa: E731
    return nums(own.group(1)), nums(asis.group(1))


def status(doc: Doc) -> dict:
    own, asis = decisions(doc)
    return {k: OWNER if k in own else ASIS if k in asis else TECH for k in range(1, N + 1)}


def records(doc: Doc) -> list:
    t, j, s = texts(doc), journal(doc), status(doc)
    if sorted(t) != list(range(1, N + 1)) or sorted(j) != list(range(1, N + 1)):
        raise ValueError(f"умолчания: тексты {sorted(t)}, журнал {sorted(j)}")
    return [(k, t[k], j[k][0], j[k][1], s[k]) for k in range(1, N + 1)]


def md(doc: Doc) -> str:
    out = ["# Умолчания У1–У14 и их статус после блока X-032 (08.12.2026)", "",
           "Тексты — дословно из `krug_11/UMOLCHANIYA.md` и записи журнала X-030 (У14); запись журнала — `docs/plany/xgb/ZHURNAL.md`, первая запись, где номер назван (строка файла в скобках). "
           "Статус по решению владельца: «Версию круга 11 принимаю базовой, с опорой в логарифмической связи, общими наклонами и регрессорами прежней опоры (У12, У14, У1)»; «Правила У13 оставить как есть, версию не менять» "
           "(`zadaniya/X032_blok.md`). Остальные — техническое: решения исполнителя о способе счёта, без решения владельца.", ""]
    for k, text, rec, line, st in records(doc):
        out += [f"- **У{k}.** {text}", f"  Запись журнала: {rec} (строка {line}). Статус: {st}.", ""]
    return "\n".join(out)
