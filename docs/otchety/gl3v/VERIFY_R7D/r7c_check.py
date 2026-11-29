"""R7C: сверка изменений DEF7 (3.5, T2019, слайд 3) с коммитом 4ff399fd; ячейки; подписи резерва.
Запуск: python3 -I r7c_check.py [--mutant N]   (мутанты в памяти: 1 — число в 3.5 изменено; 2 — слайд 3 резерв подписан гибридом)"""
import csv, hashlib, io, re, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parents[4]
G = "docs/otchety/gl3v/"
BASE = "4ff399fd"
MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
BAD = []
OKN = {"5", "7", "109", "46", "47", "2017", "2018", "2019", "2025"}


def old(p):
    return subprocess.run(["git", "show", f"{BASE}:{G}{p}"], cwd=R, capture_output=True, text=True, check=True).stdout


def new(p):
    return (R / G / p).read_text(encoding="utf-8")


def rows(t):
    return list(csv.reader(io.StringIO(t)))


def nums(s):
    return re.findall(r"\d+[.,]\d+|\d+", s)


def diff_cells(name, o, n):
    ro, rn = rows(o), rows(n)
    ch = []
    if len(ro) != len(rn) or ro[0] != rn[0]:
        BAD.append((name, "форма"))
    for i, (a, b) in enumerate(zip(ro, rn)):
        for j, (x, y) in enumerate(zip(a, b)):
            if x != y:
                ch.append((i, ro[0][j], x, y))
                if nums(x) != nums(y) and not ("C7 ANC" in y and set(t for t in nums(y) if t not in nums(x)) <= OKN):
                    BAD.append((name, i, ro[0][j], "число изменено"))
                elif nums(x) != nums(y):
                    # числа в тексте: допускается только добавление «109», «46»
                    extra = [t for t in nums(y) if t not in nums(x)]
                    if set(extra) - OKN:
                        BAD.append((name, i, "новые числа", extra))
    return len(ro) * len(ro[0]), ch


def main():
    n35 = new("TAB/TAB_ITOG_3.5.csv")
    if MUT == 1:
        n35 = n35.replace("0.405000,0.405000", "0.406000,0.406000")
    cells, ch = diff_cells("3.5", old("TAB/TAB_ITOG_3.5.csv"), n35)
    print("3.5 csv ячеек", cells, "изменено", len(ch))
    for c in ch:
        print("  ", c[0], c[1], "|", c[3][:90])
    cells2, ch2 = diff_cells("T2019", old("TAB/T2019/T2019.csv"), new("TAB/T2019/T2019.csv"))
    print("T2019 csv ячеек", cells2, "изменено", len(ch2))
    for c in ch2:
        print("  ", c[0], c[1], "|", c[3][:90])
    # md: числа построчно
    for p in ["TAB/TAB_ITOG_3.5.md", "TAB/T2019/T2019.md", "PRES/SLAJD_3.md"]:
        lo, ln = old(p).splitlines(), new(p).splitlines()
        d = [(a, b) for a, b in zip(lo, ln) if a != b] if len(lo) == len(ln) else None
        print(p, "строк", len(lo), len(ln), "изменённых", None if d is None else len(d))
        if p == "PRES/SLAJD_3.md":
            add = [t for t in nums("\n".join(ln)) if t not in nums("\n".join(lo))]
            print("  новые числа в слайде 3:", add)
            if set(add) - {"0,6106", "17"}:
                BAD.append((p, "новые числа", add))
        elif d is not None:
            for a, b in d:
                ex = [t for t in nums(b) if t not in nums(a)]
                if set(ex) - OKN:
                    BAD.append((p, "числа", ex))
        else:
            BAD.append((p, "число строк"))
    # (2) все ячейки: 3.5 итог == T2019 csv; md == csv
    t19 = {(r[4], r[3]): r for r in rows(new("TAB/T2019/T2019.csv"))[1:]}
    h = rows(new("TAB/T2019/T2019.csv"))[0]
    ip = h.index("qlike_pool")
    c35 = rows(n35)
    hh = c35[0]
    cnt = 0
    byc = {(r[0], r[1], r[2]): r for r in c35[1:]}
    for r in c35[1:]:
        if r[1] == "первое место":
            continue
        cnt += 1
    # сверка 3.5 с T2019 по (модель, h)
    t19m = [r for r in rows(new("TAB/T2019/T2019.csv"))[1:]]
    for r in c35[1:]:
        if r[1] == "первое место":
            continue
        hv = r[2].split("=")[1].strip()
        cand = [t for t in t19m if t[0] == r[1] and t[3] == hv and t[ip]]
        vals = {round(float(t[ip]), 4) for t in cand}
        if round(float(r[6]), 4) not in vals:
            BAD.append(("3.5", r[1], r[2], "итоговый не из T2019", r[6], vals))
    mdp = "TAB/TAB_ITOG_3.5.md"
    mdt = [l for l in new(mdp).splitlines() if l.startswith("| ") and "H = " in l]
    for l in mdt:
        c = [x.strip() for x in l.strip("|").split("|")]
        key = (c[0], c[1])
        r = [x for x in c35[1:] if x[1] == c[0] and x[2] == c[1]][0]
        cnt += 1
        if r[1] != "первое место" and abs(float(r[6]) - float(c[5].replace(",", "."))) > 5e-5:
            BAD.append((mdp, key, "md≠csv"))
        if r[1] != "первое место" and r[7] != c[6] or r[11] != c[8]:
            BAD.append((mdp, key, "статус/объяснение md≠csv"))
    print("ячеек-строк 3.5 проверено (csv+md)", cnt + len(mdt))
    # слайд 3 против источников
    s3 = new("PRES/SLAJD_3.md")
    if MUT == 2:
        s3 = s3.replace("QLIKE резерва HAR-C h5 — справочно, не гибрид", "QLIKE гибрида HAR-C h5")
    f5 = {(r[1]): r for r in rows(new("STAT/FINAL_ZH5.csv"))[1:] if r[0].startswith("H1 (")}
    f7 = [r for r in rows(new("STAT/FINAL_ZH7.csv"))[1:] if r[0] == "reserve" and r[1] == "full" and r[2] == "5"][0]
    chk = [("0,6166", f5["h5"][3]), ("0,6106", f7[10]), ("0,3689", f5["h1"][3]), ("0,9280", f5["h22"][3])]
    for t, s in chk:
        v = f"{float(s):.4f}".replace(".", ",")
        if v != t or t not in s3:
            BAD.append(("slajd3", t, v))
    print("слайд 3: 4 числа сверены с FINAL_ZH5/ZH7")
    # (3) подписи резерва
    res_bad = []
    for p in ["PRES/SLAJD_3.md", "TAB/TAB_ITOG_3.5.csv", "TAB/TAB_ITOG_3.5.md", "TAB/T2019/T2019.csv", "TAB/T2019/T2019.md"]:
        txt = s3 if p.endswith("SLAJD_3.md") else (n35 if p.endswith("3.5.csv") else new(p))
        for ln in txt.splitlines():
            if re.search(r"0[.,]6106", ln) or ("резерв" in ln and re.search(r"0[.,]4050", ln)):
                ok = "справочно" in ln or "расчёта нет" in ln
                bad = re.search(r"QLIKE гибрида[^|]*0[.,]6106", ln) or re.search(r"гибрид\w*[^|]*0[.,]6106 *\|", ln.replace("резерв", "")) and "резерв" not in ln
                print("  резерв:", p, "| справочно/расчёта нет:", ok, "|", ln[:70])
                if not ok or bad:
                    res_bad.append((p, ln[:80]))
    for p in ["PRES/SLAJD_3.md"]:
        for ln in s3.splitlines():
            if "QLIKE гибрида" in ln and re.search(r"0[.,]6106", ln):
                res_bad.append((p, ln[:80]))
    # число 0,6106 в таблице гибрида: столбец гибрида 0,6166/0,6193, строка-резерв — отдельная
    BAD.extend(res_bad)
    # sha csv
    print("sha256 TAB_ITOG_3.5.csv", hashlib.sha256((R / G / "TAB/TAB_ITOG_3.5.csv").read_bytes()).hexdigest())
    print("РАСХОЖДЕНИЙ", len(BAD), BAD)
    sys.exit(1 if BAD else 0)


main()
