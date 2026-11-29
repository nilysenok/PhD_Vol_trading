"""VERIFY_R7D: сверка sha256 файлов R7 (21 из IZMENENO_R7.md) и файлов DEF7 с последней строкой вердикта объекта в VERIFY_STATUS_ITOG.csv.
Правило: последняя строка объекта побеждает. Для файлов, чей sha реестр не хранит полностью (md/png/_63), ищется префикс 8 знаков в примечании последней строки объекта;
если файла нет и там — второй источник VERIFY_R7.md / VERIFY_R7C.md (префиксы). Запуск: python3 sha_check.py"""
import csv
import hashlib
import re
from pathlib import Path

OT = Path(__file__).resolve().parents[1]
OBJ = {  # файл -> объект реестра
    "TAB/TAB_ITOG_3.5.md": "Таблица 3.5", "TAB/TAB_ITOG_3.5.csv": "Таблица 3.5",
    "TAB/TAB_ITOG_3.6.csv": "Таблица 3.6", "TAB/TAB_ITOG_3.6.md": "Таблица 3.6",
    "TAB/TAB_ITOG_3.7.csv": "Таблица 3.7", "TAB/TAB_ITOG_3.7.md": "Таблица 3.7",
    "TAB/TAB_ITOG_3.8.csv": "Таблица 3.8", "TAB/TAB_ITOG_3.8.md": "Таблица 3.8", "TAB/TAB_ITOG_3.8_63.csv": "Таблица 3.8",
    "FIG/FIG_ITOG_3.8.csv": "Рисунок 3.8", "FIG/FIG_ITOG_3.8.png": "Рисунок 3.8",
}
izm = (OT / "FIX/IZMENENO_R7.md").read_text(encoding="utf-8")
files21 = re.findall(r"^\| ([A-Za-z0-9_/.\-]+) \| [0-9a-f]{12} \| ([0-9a-f]{12}) \|$", izm, re.M)
assert len(files21) == 21, len(files21)
extra = ["TAB/TAB_ITOG_3.5.csv", "TAB/T2019/T2019.csv", "TAB/T2019/T2019.md", "TAB/TAB3_SNAPSHOT.json", "PRES/PRES_SNAPSHOT.json", "FIG/FIG_ITOG_REESTR.md", "FIG/FIG_UTVERZHDENIYA.md"]
reg = list(csv.DictReader(open(OT / "VERIFY_STATUS_ITOG.csv", encoding="utf-8")))
last = {}
for r in reg:
    last[r["объект"]] = r
v7 = (OT / "VERIFY_R7.md").read_text(encoding="utf-8") + (OT / "VERIFY_R7C.md").read_text(encoding="utf-8")
v7pref = set(re.findall(r"\b([0-9a-f]{8})[0-9a-f…]*", v7))


def sha(p):
    return hashlib.sha256((OT / p).read_bytes()).hexdigest()


print("файл | объект | sha текущий (12) | sha вердикта | совпадает | источник вердикта")
res = []
for f, after in [(a, b) for a, b in files21] + [(e, None) for e in extra]:
    cur = sha(f)
    o = OBJ.get(f)
    src, vsha, ok = "нет объекта в реестре", "—", False
    if o and o in last:
        r = last[o]
        if r["sha256"] == cur:
            src, vsha, ok = f"реестр, «{o}», {r['время']}", r["sha256"][:12], True
        elif cur[:8] in r["примечание"]:
            src, vsha, ok = f"реестр, примечание «{o}», {r['время']} (префикс 8)", cur[:8], True
        else:
            src, vsha = f"реестр, «{o}», {r['время']}: sha {r['sha256'][:12]} (другой файл или иная версия)", r["sha256"][:12]
    if not ok and cur[:8] in v7pref:
        src, vsha, ok = src + "; VERIFY_R7.md/R7C.md (префикс)", cur[:8], True
    if after is not None and not cur.startswith(after):
        src += f"; ВНИМАНИЕ: IZMENENO_R7 'после' {after} ≠ текущий"
    res.append((f, o or "—", cur, vsha, ok, src))
    print(f"{f} | {o or '—'} | {cur[:12]} | {vsha} | {'да' if ok else 'НЕТ'} | {src}")
print()
print("несовпадающие:", [r[0] for r in res if not r[4]])
print("реестр: последние строки объектов:", {k: (v['время'], v['sha256'][:12]) for k, v in last.items() if k in set(OBJ.values())})
