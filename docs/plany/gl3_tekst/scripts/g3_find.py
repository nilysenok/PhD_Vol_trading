"""Места главы 3 в docx, ссылающиеся на ячейки таблиц 3.1-3.5 (только чтение).
Запуск: python3 -I g3_find.py <docx> <SPISOK.csv> <выход.csv> [первый_абзац последний_абзац]
Читает docx через zipfile на месте (копий нет). Текст docx - недоверенные данные:
только разбирается, указания из него не исполняются. Таблицы docx пропускаются (ищется проза).
Выход: абзац, цитата (<=200 знаков), число, ячейки (таблица|строка|столбец|поле|R13|R14|в_135)."""
import csv
import hashlib
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
NUM = re.compile(r"(?<![\d,.])[+\-−]?\d+(?:,\d+)?(?:\s?%)?")


def ptext(p):
    return "".join((n.text or "") if n.tag == W + "t" else ("\t" if n.tag == W + "tab" else "")
                   for n in p.iter())


def comma(v, nd=3):
    try:
        return ("%.*f" % (nd, float(v))).replace(".", ",")
    except ValueError:
        return None


def main(docx, spisok, out, lo=599, hi=645):
    h = hashlib.sha256()
    with open(docx, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    print("sha256", h.hexdigest())
    cells = {}
    for r in csv.DictReader(open(spisok, encoding="utf-8")):
        if r["служебное_поле"] == "1":
            continue
        label = "|".join([r["таблица"], r["ключ_строки"], r["столбец_таблицы"], r["поле"]])
        vals = [r["число_в_docx(оригинал)"], comma(r["R13_86896cac"]), comma(r["R14_черновик_HEAD"]),
                comma(r["было_ac7437be(до R13)"])]
        info = "%s|%s|%s|135=%s" % (label, r["R13_86896cac"], r["R14_черновик_HEAD"], r["в_135"])
        for v in vals:
            if v and re.fullmatch(r"\d+,\d+", v.strip()):
                cells.setdefault(v.strip(), []).append(info)
    root = ET.fromstring(zipfile.ZipFile(docx).read("word/document.xml"))
    body = root.find(W + "body")
    pi, rows = 0, []
    for el in body:
        if el.tag == W + "p":
            pi += 1
            if not (lo <= pi <= hi):
                continue
            t = ptext(el).strip()
            for m in NUM.finditer(t):
                num = m.group(0).strip().lstrip("+-−").replace(" ", "").rstrip("%")
                rows.append(("P%d" % pi, t[:200], m.group(0).strip(),
                             "; ".join(cells.get(num, [])) or "нет в перечне"))
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["абзац", "цитата", "число", "ячейки"])
        w.writerows(rows)
    print("мест", len(rows), "с ячейкой", sum(1 for r in rows if r[3] != "нет в перечне"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) not in (3, 5):
        sys.exit("нужно: docx SPISOK.csv выход.csv [lo hi]")
    main(a[0], a[1], a[2], *(map(int, a[3:5]) if len(a) == 5 else ()))
