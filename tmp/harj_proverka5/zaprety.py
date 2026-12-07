"""П5, G14: запреты. (1) В моих скриптах нет путей запрещённых каталогов и файлов; (2) панель читается с фильтром даты на чтении, позже 03.02.2026 в памяти ничего;
(3) в читаемых мной рядах пакета нет дат с 02.03.2026; (4) git: отслеживаемые файлы копии не изменены, HEAD на месте; файлы в docs, models_v2, tests, templates,
изменённые после начала моей работы (07.12.2026 12:28), — только моего владения (и владения П4, который работает одновременно).
Запуск из корня копии: python3 tmp/harj_proverka5/zaprety.py"""
import datetime
import glob
import os
import re
import subprocess
import sys

import pandas as pd

sys.path.insert(0, "tmp/harj_proverka3")
import plib as L  # noqa: E402

bad = []
START = datetime.datetime(2026, 12, 7, 12, 28, 0)
pat = re.compile("|".join(["data/" + "fwd", "/" + "OTL", "test_" + "locked", r"\." + "env" + r"\b"]))
scripts = sorted(glob.glob("tmp/harj_proverka5/*.py"))
for p in scripts:
    hits = [i for i, x in enumerate(open(p, encoding="utf-8").read().split("\n"), 1) if pat.search(x)]
    if hits:
        bad.append(f"{p}: упоминание запрещённого пути, строки {hits}")
print(f"скриптов проверено: {len(scripts)}; упоминаний запрещённых путей: {len(bad)}")
panel = L.read_panel()
mx = max(g["date"].max() for g in panel.values())
print(f"панель {L.PANEL}: фильтр даты <= 03.02.2026 на чтении; наибольшая дата в памяти {mx.date()}")
if mx > L.LIMIT:
    bad.append("в панели дата позже 03.02.2026")
late = 0
files = sorted(glob.glob("data/regen/gl3v/HARJ/OKNO2/*.parquet"))
for p in files:
    d = pd.read_parquet(p, columns=["date", "tp"])
    late += int((pd.to_datetime(d["date"]) > L.LIMIT).sum() + (pd.to_datetime(d["tp"]) > L.LIMIT).sum())
print(f"ряды окон пакета: файлов {len(files)}, строк с датой прогноза или цели позже 03.02.2026: {late}")
if late:
    bad.append("в рядах окон есть даты позже 03.02.2026")


def git(*a):
    return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout.strip()


head = git("rev-parse", "--short=9", "HEAD")
tracked = [x for x in git("status", "--short", "--untracked-files=no").split("\n") if x]
print(f"git: HEAD {head}; изменённых отслеживаемых файлов: {len(tracked)}")
if head != "39967a3d2":
    bad.append(f"HEAD сдвинут: {head}")
if tracked:
    bad.append(f"изменены отслеживаемые файлы: {tracked[:10]}")
fresh = []
for root in ("docs", "models_v2", "tests", "templates"):
    for dp, dn, fn in os.walk(root):
        dn[:] = [x for x in dn if x != "__pycache__" and not x.startswith(".")]
        for f in fn:
            p = os.path.join(dp, f)
            if not f.startswith(".") and datetime.datetime.fromtimestamp(os.path.getmtime(p)) >= START:
                fresh.append(p)
mine = [x for x in fresh if x in ("docs/plany/harj/OKNO2/GATES_P5.md", "docs/plany/harj/OKNO2/PROVERKA_BLOK11_P5.md")]
p4 = [x for x in fresh if x in ("docs/plany/harj/ITOG2/GATES_P4.md", "docs/plany/harj/ITOG2/PROVERKA_BLOK11_P4.md")]
alien = [x for x in fresh if x not in mine + p4]
print(f"файлы docs, models_v2, tests, templates, изменённые с 12:28: мои {mine}; П4 {p4}; прочие {alien}")
if alien:
    bad.append(f"после начала работы изменены файлы вне владения П5 и П4: {alien[:10]}")
print("G14 OK" if not bad else f"G14 НЕ OK: {bad}")
raise SystemExit(1 if bad else 0)
