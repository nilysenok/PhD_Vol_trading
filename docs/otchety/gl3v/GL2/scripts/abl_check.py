"""G5: состав и классы абляции в тексте равны ABL.md разд. 1; оговорка «по релизу R11» есть."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import lib  # noqa: E402

CLS = {"Необходимы": "необходима", "Кандидаты на исключение": "кандидат на исключение",
       "Не приняты по устойчивости": "не принято: устойчивость", "Не приняты по значимости": "не принято: значимость"}


def md_classes():
    """h -> {класс: [id]} из разд. 1 ABL.md."""
    t = lib.text("T4/ABL/ABL.md")
    t = t[t.index("## 1. Итог"):t.index("## 2. Дерево")]
    out = {}
    for ln in t.splitlines():
        m = re.match(r"- \*\*h = (\d+) ", ln)
        if not m:
            continue
        h = m.group(1)
        out[h] = {}
        for name, cls in CLS.items():
            mm = re.search(name + r"[^:]*?(?:\([^)]*\))?: ([^.]*)\.", ln)
            if mm and "нет" != mm.group(1).strip():
                ids = [x.strip() for x in re.split(r",\s*", mm.group(1)) if re.fullmatch(r"[A-Za-z_0-9]+", x.strip())]
                out[h][cls] = ids
    return out


def check(doc=None):
    doc = doc if doc is not None else open(lib.GL2 + "CH2_MODELI_R12.md", encoding="utf-8").read()
    tab = lib.rcsv("T4/ABL/ABL_TABLE.csv")
    md = md_classes()
    bad, comps = [], 0
    for h in lib.HS:
        rs = [r for r in tab if r["h"] == str(h) and r["id"] != "BASE"]
        comps += len(rs)
        by = {}
        for r in rs:
            by.setdefault(r["final"], set()).add(r["id"])
        for cls, ids in by.items():
            if ids != set(md[str(h)].get(cls, [])):
                bad.append("h%d %s: таблица %s, ABL.md %s" % (h, cls, sorted(ids), sorted(md[str(h)].get(cls, []))))
        # в тексте: число строк таблицы абляции и их классы
        i = doc.index("**Горизонт h = %d.**" % h)
        j = doc.find("**Горизонт h =", i + 5)
        blk = doc[i:j if j > 0 else doc.index("Независимая проверка абляции")]
        rows = [ln for ln in blk.splitlines() if ln.startswith("| ") and not ln.startswith("| Выключено") and not ln.startswith("|---")]
        if len(rows) != len(rs):
            bad.append("h%d: строк в тексте %d, в таблице %d" % (h, len(rows), len(rs)))
        for r in rs:
            lab = build.ABL_LABEL.get((str(h), r["id"])) or ("без признака " + r["id"][2:])
            hit = [x for x in rows if x.startswith("| %s | %s |" % (lab, r["final"]))]
            if len(hit) != 1:
                bad.append("h%d %s: класс «%s» в тексте не найден" % (h, r["id"], r["final"]))
    if "релизу R11" not in doc or "HS22ss" not in doc:
        bad.append("нет оговорки «по релизу R11»")
    return comps, bad


if __name__ == "__main__":
    c, bad = check()
    print("компонентов %d, расхождений %d%s; оговорка %s" % (c, len(bad), (": " + "; ".join(bad)) if bad else "", "есть" if not any("оговорки" in b for b in bad) else "НЕТ"))
    sys.exit(1 if bad else 0)
