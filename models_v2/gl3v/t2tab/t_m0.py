"""Время известности значения, вердикт сдвига и доступность внешних рядов (таблицы 2.2–2.4, 2.6) — из отчёта М0 (25.10.2026).

Источники: `docs/otchety/2026-10-25_vneshnie_dannye.md` (п. 2, таблица «Лаг в коде / Требуемый лаг / Вердикт»), `docs/otchety/m0/inventar.csv`
(по ряду: время значения дня t, доля протянутых), `docs/otchety/m0/pit_changes.csv` (по признаку: что изменено при построении PIT-матрицы).
Сдвиг Д1 этим листом заново не считался: берётся проверка М0 (сверка матрицы с источником при сдвиге k = 0, 1, 2)."""
from __future__ import annotations

import csv
import re

from . import src

M0_MD = src.ROOT / "docs/otchety/2026-10-25_vneshnie_dannye.md"
M0_INV = src.ROOT / "docs/otchety/m0/inventar.csv"
M0_PIT = src.ROOT / "docs/otchety/m0/pit_changes.csv"
NONE = "без изменений"
HEAD = "| Ряд | Лаг в коде"
NO_DATE = "нет источника: точная дата публикации выпусков (искали: М0 п. 1–2, inventar.csv; в источнике даты публикации нет, PIT берёт конец периода + 30 дней)"


def _csv(path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def inventar(path=M0_INV) -> dict:
    return {r["ряд"]: r for r in _csv(path)}


def pit(path=M0_PIT) -> dict:
    return {r["признак"]: r for r in _csv(path)}


def verdict_rows(path=M0_MD) -> list:
    """Строки таблицы п. 2 М0: [{label, lag_code, lag_req, verdict}] — разбор markdown под заголовком «Ряд | Лаг в коде»."""
    out, on = [], False
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith(HEAD):
            on = True
            continue
        if on and ln.startswith("|") and not ln.startswith("|---"):
            c = [x.strip().replace("**", "") for x in ln.strip("|").split("|")]
            out.append({"label": c[0], "lag_code": c[1], "lag_req": c[2], "verdict": c[3]})
        elif on and not ln.startswith("|"):
            break
    return out


def pick_verdict(asset: str, group: str, rows: list) -> dict:
    """Строка вердикта: по имени ряда в подписи; иначе по группе (Yahoo; отраслевые индексы MOEX)."""
    for r in rows:
        if asset in re.split(r"[ ,+()]+", r["label"]):
            return r
    key = {"Yahoo": "Yahoo", "индекс MOEX": "отраслевых"}.get(group)  # группа из inventar.csv; прочие ряды без имени в таблице — без вердикта
    hit = [r for r in rows if key and key in r["label"]]
    return hit[0] if hit else {"label": "", "lag_code": "", "lag_req": "", "verdict": "нет источника: ряд не назван в таблице п. 2 М0"}


def asset_features(a: str, cols: list) -> list:
    return [c for c in cols if c == a or c in (f"rv_{a}", f"close_{a}") or c.startswith((f"idx_{a}_", f"yahoo_{a}_", f"{a}_"))]


def pit_summary(a: str, cols: list, table: dict) -> dict:
    fs = asset_features(a, cols)
    ch = [f for f in fs if float(table[f]["доля_строк_изменено"]) > 0]  # изменён хотя бы в одной строке матрицы
    sh = [float(table[f]["доля_строк_изменено"]) for f in ch]
    rng = f"{min(sh):.4g}–{max(sh):.4g}" if sh else "0"
    return {"pit_changed": f"{len(ch)} из {len(fs)}", "pit_share_rows": rng,
            "pit_rule": table[ch[0]]["стало"] if ch else NONE}


def availability(a: str, cols: list, inv: dict, rows: list, table: dict) -> dict:
    """Общие столбцы 2.2–2.4: время значения, вердикт сдвига М0, доля протянутых, изменение при PIT."""
    i = inv[a]
    v = pick_verdict(a, i["группа"], rows)
    return {"known_at_msk": i["время_t"], "lag_in_code": v["lag_code"], "lag_required": v["lag_req"], "m0_verdict": v["verdict"],
            "ffill_share": i["доля_протянуто"], **pit_summary(a, cols, table), "availability_source": "docs/otchety/2026-10-25_vneshnie_dannye.md п. 2; m0/inventar.csv; m0/pit_changes.csv"}


def availability_text(av: dict) -> str:
    return f"лаг в коде {av['lag_in_code']}; требуемый {av['lag_required']}; вердикт М0: {av['m0_verdict']}; изменено при PIT {av['pit_changed']} признаков"


def publication_text(av: dict) -> str:
    """Задержка публикации: время значения из inventar.csv; если М0 даты публикации не знает — «нет источника: …»."""
    note = NO_DATE if "даты публикации нет" in av["known_at_msk"] or "консервативно" in av["pit_rule"] else ""
    return "; ".join(x for x in (f"значение дня t известно: {av['known_at_msk']}", f"правило PIT: {av['pit_rule']}", note) if x)
