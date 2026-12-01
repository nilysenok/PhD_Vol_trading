"""Факты циклов из реестров и сводных таблиц: N по id цикла, статус проверки (последняя строка по объекту), М17 full, правило R1 по C10–C12 (в3)."""
from __future__ import annotations

import csv
import io
import re

from .src import DASH, P, T4, CycError, Src, fix_closed, flag, fmt, num

REESTR, VERIFY = P + "REESTR.csv", P + "VERIFY_STATUS_ITOG.csv"
REG_IDS = {n: [f"C{n}"] for n in range(0, 14)} | {11: ["C11", "C11A"], "ABL": ["ABL"]}
VERDICTS = ("воспроизведено", "не воспроизведено", "расхождение", "не проверено")
WAIT = "в реестре строк нет: ждёт проверки"
R1_3 = [(10, "C10/C10_R1.csv", None), (11, "C11/A/C11A_R1.csv", "1"), (11, "C11/V1/C11V1_R1.csv", "22"), (12, "C12/C12_R1.csv", None)]
FULL_FILES = {8: "C8/C8_FULL_STATS.csv", 9: "C9/C9_FULL_STATS.csv", 10: "C10/C10_FULL_STATS.csv"}


def reestr_counts(src: Src, key) -> dict:
    """Строки реестра команды T4 по своим id цикла (не по хвосту файла): число reg и res."""
    ids = REG_IDS[key]
    out = {"reg": 0, "res": 0}
    for r in src.csv(REESTR):
        if r["team"] == "T4" and r["cycle"] in ids and r["kind"] in out:
            out[r["kind"]] += 1
    return out


def is_cycle(n: int, r: dict) -> bool:
    obj, note = r.get("объект") or "", r.get("примечание") or ""
    return bool(re.search(rf"T4C{n}H|^C{n}(?![0-9])[A-Z0-9]*_", obj)) or bool(re.match(rf"VERIFY_C{n}(?![0-9])", note))


def verify_table(src: Src) -> list:
    """Строки реестра вердиктов: запятая внутри объекта без кавычек (напр. `HG1 h1, не принят`) сдвигает поля — объект склеивается до первого вердикта."""
    rows = list(csv.reader(io.StringIO(src.text(VERIFY))))
    out = []
    for f in rows[1:]:
        i = next((k for k in range(1, len(f)) if f[k].strip().startswith(VERDICTS)), None)
        if i is None:
            raise CycError(f"{VERIFY}: вердикт не найден в строке {f[0][:40]!r}")
        out.append({"объект": ",".join(f[:i]), "вердикт": f[i].strip(), "sha256": f[i + 1] if len(f) > i + 1 else "",
                    "время": f[i + 2] if len(f) > i + 2 else "", "примечание": ",".join(f[i + 3:])})
    return out


def verify_last(src: Src, n: int) -> dict:
    """{объект: вердикт} — последняя строка по объекту главнее."""
    last: dict = {}
    for r in verify_table(src):
        if is_cycle(n, r):
            last[r["объект"]] = r["вердикт"]
    return last


def status_text(last: dict) -> str:
    if not last:
        return WAIT
    rem = [o for o, v in last.items() if v.startswith("воспроизведено с замечани")]
    ok = [o for o, v in last.items() if v == "воспроизведено"]
    bad = sorted(f"{o[:40]}: {v}" for o, v in last.items() if o not in rem and o not in ok)
    return f"воспроизведено: {len(ok)}; с замечаниями: {len(rem)}; иной вердикт: {len(bad)}" + (f" ({'; '.join(bad)})" if bad else "")


def full_m17(src: Src) -> dict:
    """М17 full гибрида по (цикл, h) как в (в2): C7 — строка base = H; C8–C10 — первая строка h; C12+ — блок `hybrid` манифеста выпуска."""
    out = {}
    rel = T4 + "C7/C7_FULL_STATS.csv"
    for r in src.csv(rel):
        if r["base"] == "H":
            out[(7, r["h"])] = (num(r["m17_F"]), rel)
    for n, f in FULL_FILES.items():
        seen = set()
        for r in src.csv(T4 + f):
            if r["h"] not in seen:
                seen.add(r["h"])
                out[(n, r["h"])] = (num(r["m17_hyb"]), T4 + f)
    for h in (1, 5, 22):
        rel = P + f"FIX/FIX_h{h}.json"
        hy = src.json(fix_closed(rel)).get("hybrid") or {}
        m = re.match(r"T4C(\d+)H", hy.get("id", ""))
        if m and int(m.group(1)) >= 11:
            out[(int(m.group(1)), str(h))] = (float(hy["numbers"]["m17_full"]), rel)
    return out


def release_channels(src: Src) -> list:
    """Каналы гибрида выпуска FIX: (h, id, стадия, номер цикла, выпуск, commit[:8]) — из блока `hybrid` манифестов."""
    out = []
    for h in (1, 5, 22):
        d = src.json(fix_closed(P + f"FIX/FIX_h{h}.json"))
        hy = d.get("hybrid") or {}
        m = re.match(r"T4C(\d+)H", hy.get("id", ""))
        if not m:
            raise CycError(f"FIX_h{h}.json: у канала гибрида нет номера цикла")
        out.append({"h": str(h), "id": hy["id"], "stage": hy["stage"], "cycle": int(m.group(1)), "release": d["release"], "commit": d["commit"][:8]})
    return out


def r1_summary(src: Src) -> list:
    """(в3): по файлам R1 циклов 10–12 — кандидатов, прошли R1, лучший по adv_pct; h берётся из файла или из каталога."""
    rows = []
    for n, f, dh in R1_3:
        rel = T4 + f
        data = src.csv(rel)
        hs = sorted({r.get("h", dh) for r in data}, key=int)
        for h in hs:
            g = [r for r in data if r.get("h", dh) == h]
            best = max(g, key=lambda r: num(r["adv_pct"]))
            rows.append({"cycle": f"C{n}", "h": h, "cand": len(g), "passed": sum(1 for r in g if flag(r["pass"])),
                         "best": f"{best['name']}: {fmt(num(best['adv_pct']), 2)}", "source": rel})
    return rows
