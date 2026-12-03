"""Сверка PROTOKOL_PROEKT.md с первичными файлами. Только чтение отчётных таблиц:
FIX/FIX_h{1,5,22}.json, COVERAGE/TSELI_12.csv, VERIFY_STATUS_ITOG.csv и текст документа.
Данные и выборка 2026 не читаются. Запуск: python3 -I check_protokol.py g2|g2h|g7|g8|g9
Числа берутся из файлов, не константами; состав ступени - из поля id версии в FIX.
"""
import csv
import json
import os
import re
import sys

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/docs"
REP = ROOT + "/otchety/gl3v"
DOC = ROOT + "/plany/protokol_2026/PROTOKOL_PROEKT.md"
SELF = os.path.abspath(__file__)


def fmt(x, nd=4):
    return f"{round(x, nd):.{nd}f}".replace(".", ",")


def text():
    return open(DOC, encoding="utf-8").read()


def section(t, start, end):
    i = t.index(start)
    j = t.index(end, i + len(start)) if end else len(t)
    return t[i:j]


def goals():
    out = {}
    with open(REP + "/COVERAGE/TSELI_12.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["Модель"], int(r["h"].split("=")[1]))] = float(r["Цель"].replace(",", "."))
    return out


def fix(h):
    return json.load(open(f"{REP}/FIX/FIX_h{h}.json", encoding="utf-8"))


def g2():
    t = text()
    sec = section(t, "### 1.2.", "### 1.3.")
    goal = goals()
    checked = bad = 0

    def need(cond, msg):
        nonlocal checked, bad
        checked += 1
        if not cond:
            bad += 1
            print("BAD", msg)

    for line in sec.splitlines():
        m = re.match(r"\| (HAR-J|XGBoost|LightGBM) h(\d+) \|", line)
        if not m:
            continue
        model, h = m.group(1), int(m.group(2))
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        g = goal[(model, h)]
        need(fmt(g, 3) in cells[1], f"{model} h{h}: цель {fmt(g, 3)}")
        versions = {v["series_id"]: v for v in fix(h)["versions"]}
        for idx in (2, 3):
            for sid in re.findall(r"`([^`]+)`", cells[idx]):
                if sid not in versions:
                    continue
                v = versions[sid]
                nums = v["numbers"]
                full = v.get("m17_full_cal") or nums["m17_full"]
                dev = v.get("m17_dev") or nums.get("m17_dev")
                need(v["code_sha"][:12] in cells[idx], f"{sid} h{h}: sha")
                need(fmt(full) in cells[idx], f"{sid} h{h}: full {fmt(full)}")
                if dev is not None:
                    need(fmt(dev) in cells[idx], f"{sid} h{h}: dev {fmt(dev)}")
                if idx == 3:
                    s = (g - full) / g * 100
                    need(fmt(s, 1) + " %" in cells[idx], f"{sid} h{h}: S {fmt(s, 1)}")
                    need(full <= 0.97 * g, f"{sid} h{h}: ворота 0,97 x цель")
        if "**нет**" in cells[3]:
            exact = [v for v in versions.values() if v["role"] == "exact"][0]
            full = exact.get("m17_full_cal") or exact["numbers"]["m17_full"]
            s = (g - full) / g * 100
            need(s < 3.0, f"{model} h{h}: «простой нет» при S {s:.1f} % >= 3")
    print(f"checked {checked} bad {bad}")
    return bad


def g2h():
    t = text()
    sec = section(t, "### 1.3.", "### 1.4.")
    rows = {}
    with open(REP + "/VERIFY_STATUS_ITOG.csv", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) > 1:
                rows[r[0]] = r[1]
    checked = bad = 0

    def need(cond, msg):
        nonlocal checked, bad
        checked += 1
        if not cond:
            bad += 1
            print("BAD", msg)

    for h in (1, 5, 22):
        hy = fix(h)["hybrid"]
        line = [l for l in sec.splitlines() if l.startswith(f"| {h} |")][0]
        need(f"`{hy['id']}`" in line, f"h{h}: id")
        need(fmt(hy["numbers"]["m17_full"]) in line, f"h{h}: full")
        fullfile = [k for k in hy["series"] if "full" in k][0]
        need(hy["series"][fullfile][:8] in line, f"h{h}: sha ряда")
        for ref in hy["verify"]["refs"]:
            mm = re.match(r"VERIFY_STATUS_ITOG\.csv: (.+?) — (.+?) \(", ref)
            name, status = mm.group(1), mm.group(2)
            need(rows.get(name) == status, f"h{h}: {name} в csv = {rows.get(name)!r}, FIX = {status!r}")
            need(status in line, f"h{h}: статус {status!r} в документе")
        need(hy["verify"]["status"] == "с замечаниями", f"h{h}: итог FIX")
    b0 = fix(5)["hybrid"]["numbers"]["m17_full_b0"]
    need(fmt(b0) in sec and "T4C8H5.F" in sec, "B0 h5 = P5½ T4C8H5.F, full из FIX")
    print(f"checked {checked} bad {bad}")
    return bad


def g7():
    t = text()
    sec = section(t, "## 6.", "## 7.")
    nums = [int(m.group(1)) for m in re.finditer(r"^\| (\d+) \| ", sec, re.M)]
    ok = nums == list(range(1, len(nums) + 1))
    print(f"rows {len(nums)} consecutive {ok}")
    import time
    mt = os.stat(REP + "/PROTOKOL_OTLOZH.md").st_mtime
    print("PROTOKOL_OTLOZH.md mtime", time.strftime("%Y-%m-%d", time.localtime(mt)))
    return 0 if ok and len(nums) == 9 and time.strftime("%Y-%m-%d", time.localtime(mt)) < "2026-12-03" else 1


def g8():
    t = text()
    sec = section(t, "## 8.", None)
    qs = re.findall(r"^(\d)\. \*\*(.+?)\*\*(.*)$", sec, re.M)
    withdef = [q for q in qs if "Умолчание" in q[2] or "Умолчание" in q[1]]
    print(f"questions {len(qs)} with_default {len(withdef)}")
    return 0 if len(qs) == 3 and len(withdef) == 3 else 1


def g9():
    src = open(SELF, encoding="utf-8").read()
    opens = re.findall(r"(?:open|REP \+|ROOT \+|f\")\s*\(?\s*f?\"?([^\"]*(?:data/|fwd|OTL)[^\"]*)", src)
    bad = [p for p in opens if "data/regen" in p or "fwd" in p or "test_locked" in p]
    n_ref = len(re.findall(r"/(?:data|fwd)\b", "".join(l for l in src.splitlines() if "open(" in l)))
    print(f"data-paths in open() calls: {n_ref}; suspicious: {len(bad)}")
    return 0 if n_ref == 0 and not bad else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.exit(1 if {"g2": g2, "g2h": g2h, "g7": g7, "g8": g8, "g9": g9}[cmd]() else 0)
