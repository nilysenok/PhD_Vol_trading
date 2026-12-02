"""G4: девять решений UPR8/UPR10: победитель и «до» сложности в тексте совпадают с UPR8.md, UPR10.md и json."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import lib  # noqa: E402


def md_cells(path):
    """cell -> (winner или None, features, trees, leaves) из md-отчёта."""
    t = lib.text(path)
    out = {}
    for sec in t.split("\n### ")[1:]:
        hd = re.match(r".*\(`(\w+)`\)", sec.splitlines()[0])
        m = re.search(r"База: (.*?)\. Решение клетки: \*\*(.*?)\*\*", sec)
        if not hd or not m:
            continue
        cell, base, dec = hd.group(1), m.group(1), m.group(2)
        w = re.search(r"принята (UPR\d+\.\w+\.\w+)", dec)
        def g(pat):
            mm = re.search(pat, base)
            return int(mm.group(1)) if mm else None
        out[cell] = (w.group(1) if w else None, g(r"(\d+) вх") or g(r"(\d+) призн"), g(r"(\d+) дер"), g(r"(\d+) лист"))
    return out


def upr11_check(sec, model, h, p, w):
    """Строка 2.5 версии `w` серии UPR11 (HAR-J h1, h5): ровно одна, с идентификатором версии; сложность «до → после», потеря и граница равны решению клетки; версия есть среди шагов."""
    d = lib.jload(p)
    s = [x for x in d["steps"] if x["id"] == w]
    row = [ln for ln in sec.splitlines() if ln.startswith("| %s | h = %d |" % (model, h)) and ("`%s`" % w) in ln]
    if len(s) != 1 or len(row) != 1:
        return ["%s: шагов %d, строк в тексте %d" % (w, len(s), len(row))]
    cells = [c.strip() for c in row[0].strip("|").split("|")]
    s, bad = s[0], []
    want = "%s → %s" % (lib.ru(d["base"]["cx"]["params"], 0), lib.ru(s["cx"]["params"], 0))
    for name, got, exp in (("параметры", cells[6], want), ("потеря", cells[7], lib.ru(s["vs_base"]["loss_pct"], 2)), ("граница", cells[8], lib.ru(s["vs_base"]["upper90_pct"], 2))):
        if got != exp:
            bad.append("%s: %s текст %s, json %s" % (w, name, got, exp))
    return bad


def check(doc=None):
    doc = doc if doc is not None else open(lib.GL2 + "CH2_MODELI_R12.md", encoding="utf-8").read()
    i = doc.index("## 2.5.")
    sec = doc[i:doc.index("\n## ", i + 3)]
    md = {}
    md.update(md_cells("UPR8/UPR8.md"))
    md.update(md_cells("UPR10/UPR10.md"))
    bad, n = [], 0
    for model, h, p, w in [(m, h, p, build.CHOSEN[(m, h)]) for m, h, p in build.CELLS if (m, h) in build.CHOSEN] + list(build.EXTRA):   # HAR-J h1, h5 (R14): версии серии UPR11
        bad += upr11_check(sec, model, h, p, w)
    for model, h, p in [c for c in build.CELLS if (c[0], c[1]) not in build.CHOSEN]:
        d = lib.jload(p)
        cell = d["cell"]
        n += 1
        if cell not in md:
            bad.append("%s: нет в md" % cell)
            continue
        w, feat, trees, leaves = md[cell]
        if w != d["winner"]:
            bad.append("%s: победитель json %s, md %s" % (cell, d["winner"], w))
        bc = d["base_cx"]
        for name, mdv, key in (("признаки", feat, "features"), ("деревья", trees, "trees"), ("листья", leaves, "leaves")):
            if mdv is not None and key in bc and round(bc[key]) != mdv:
                bad.append("%s: %s json %s, md %s" % (cell, name, round(bc[key]), mdv))
        row = [ln for ln in sec.splitlines() if ln.startswith("| %s | h = %d |" % (model, h))]
        if len(row) != 1:
            bad.append("%s: строк в тексте %d" % (cell, len(row)))
            continue
        cells = [c.strip() for c in row[0].strip("|").split("|")]
        if d["winner"]:
            s = [x for x in d["steps"] if x["id"] == d["winner"]][0]
            want = lib.ru(s["vs_base"]["loss_pct"], 2)
            if cells[7] != want:
                bad.append("%s: потеря текст %s, json %s" % (cell, cells[6], want))
            if cells[2] != build.DIM[s["dim"]]:
                bad.append("%s: что упрощено" % cell)
            if "features" in bc and cells[3].split(" → ")[0] != lib.ru(bc["features"], 0):
                bad.append("%s: признаков до" % cell)
        elif "не принято" not in cells[2]:
            bad.append("%s: победителя нет, а в тексте есть" % cell)
    return n, bad


if __name__ == "__main__":
    n, bad = check()
    print("решений %d из 7 (UPR8: HJ22, XG1, XG5, XG22, LG5; UPR10: LG1, LG22) и 3 версии UPR11 (HJ1 R9, HJ5 S1, HJ5 C1); расхождений %d%s" % (n, len(bad), (": " + "; ".join(bad)) if bad else ""))
    sys.exit(1 if bad or n != 7 else 0)
