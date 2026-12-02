"""G2: версии выпуска (R13) из манифестов и их числа в правленой копии совпадают; версии названы в OTCHET_R13.md."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

SECT = {"HAR-J": "## 2.2.", "XGBoost": "## 2.3.", "LightGBM": "## 2.4."}


def section(doc, head):
    i = doc.index(head)
    j = doc.find("\n## ", i + 3)
    return doc[i:j if j > 0 else len(doc)]


def check(doc=None):
    doc = doc if doc is not None else open(lib.GL2 + "CH2_MODELI_R12.md", encoding="utf-8").read()
    otchet = open(lib.G + "OTCHET_R13.md", encoding="utf-8").read()
    n, bad = 0, []
    for m in lib.MODELS:
        sec = section(doc, SECT[m])
        for h in lib.HS:
            for role, word in (("exact", "точная"), ("simple", "простая")):
                vs = lib.pick(h, m, role)
                if len(vs) > 1:
                    bad.append("%s h%d %s: версий %d" % (m, h, role, len(vs)))
                    continue
                row = [ln for ln in sec.splitlines() if ln.startswith("| h = %d | %s |" % (h, word))]
                if len(row) != 1:
                    bad.append("%s h%d %s: строк в тексте %d" % (m, h, word, len(row)))
                    continue
                cells = [c.strip() for c in row[0].strip("|").split("|")]
                if not vs:
                    if cells[4] != "—":
                        bad.append("%s h%d %s: версии нет, а в тексте есть" % (m, h, word))
                    continue
                v = vs[0]
                n += 1
                if v["series_id"] not in otchet:
                    bad.append("%s: %s не назван в OTCHET_R13.md" % (m, v["series_id"]))
                if cells[4] != lib.ru(float(v["n_inputs"]), 0):
                    bad.append("%s h%d %s: входов %s != %s" % (m, h, word, cells[4], v["n_inputs"]))
                mm = lib.m17dev(v)
                if mm is not None and cells[5] != lib.ru(mm, 4):
                    bad.append("%s h%d %s: М17 %s != %s" % (m, h, word, cells[5], lib.ru(mm, 4)))
                if cells[2] != ("да" if v.get("recommended") else "нет"):
                    bad.append("%s h%d %s: флаг рекомендованной" % (m, h, word))
        for h in lib.HS:  # у каждой пары ровно одна рекомендованная версия (HAR-J h22: точная)
            rec = lib.pick(h, m, "recommended")
            if len(rec) != 1:
                bad.append("%s h%d: рекомендованных %d" % (m, h, len(rec)))
    return n, bad


if __name__ == "__main__":
    n, bad = check()
    print("версий %d, расхождений %d%s" % (n, len(bad), (": " + "; ".join(bad)) if bad else ""))
    sys.exit(1 if bad else 0)
