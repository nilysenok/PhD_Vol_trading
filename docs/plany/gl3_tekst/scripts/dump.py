"""Выгрузка абзацев и таблиц docx (копия) в текст. Только чтение docx.
Запуск: python3 -I dump.py <docx> <par.tsv> <tbl.txt>
Нумерация P — абзацы верхнего уровня тела документа (как в DISS/ISHODNYE.md)."""
import sys
import zipfile
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def ptext(p):
    return "".join((n.text or "") if n.tag == W + "t" else ("\t" if n.tag == W + "tab" else "")
                   for n in p.iter())


def style(p):
    s = p.find(W + "pPr/" + W + "pStyle")
    return s.get(W + "val") if s is not None else ""


root = ET.fromstring(zipfile.ZipFile(sys.argv[1]).read("word/document.xml"))
body = root.find(W + "body")
pi = ti = 0
out = open(sys.argv[2], "w", encoding="utf-8")
tout = open(sys.argv[3], "w", encoding="utf-8")
for el in body:
    if el.tag == W + "p":
        pi += 1
        out.write("P%d\t%s\t%s\n" % (pi, style(el), ptext(el).replace("\n", " ").replace("\t", " ").strip()))
    elif el.tag == W + "tbl":
        ti += 1
        out.write("TBL%d\tafterP%d\t\n" % (ti, pi))
        tout.write("=== TBL%d afterP%d\n" % (ti, pi))
        for tr in el.iter(W + "tr"):
            tout.write(" | ".join(" ".join(ptext(p).strip() for p in tc.iter(W + "p"))
                                  for tc in tr.findall(W + "tc")) + "\n")
print(pi, ti)
