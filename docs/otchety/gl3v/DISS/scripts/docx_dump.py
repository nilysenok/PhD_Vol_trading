"""Разбор docx (stdlib): порядок блоков, абзацы и таблицы -> текстовый дамп.
Использование: python3 -I docx_dump.py <docx> <выход.txt>
Только чтение исходного docx; копия не нужна (zipfile читает на месте)."""
import sys
import zipfile
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def ptext(p):
    out = []
    for n in p.iter():
        if n.tag == W + "t" and n.text:
            out.append(n.text)
        elif n.tag == W + "tab":
            out.append("\t")
        elif n.tag == W + "br":
            out.append(" ")
    return "".join(out)


def blocks(src):
    """Список блоков тела: ('p', номер, текст, есть_рисунок) и ('t', номер, строки, номер_последнего_абзаца)."""
    z = zipfile.ZipFile(src)
    root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    out = []
    pi = 0
    ti = 0
    for el in body:
        if el.tag == W + "p":
            pi += 1
            has_img = any(n.tag.endswith("}drawing") or n.tag.endswith("}pict") for n in el.iter())
            out.append(("p", pi, ptext(el), has_img))
        elif el.tag == W + "tbl":
            ti += 1
            rows = []
            for tr in el.iter(W + "tr"):
                rows.append([" ".join(ptext(p) for p in tc.iter(W + "p")).strip()
                             for tc in tr.findall(W + "tc")])
            out.append(("t", ti, rows, pi))
    return out


def main(src, dst):
    lines = []
    pi = ti = 0
    for b in blocks(src):
        if b[0] == "p":
            pi = b[1]
            if b[2].strip() or b[3]:
                lines.append("P%d%s\t%s" % (b[1], "[IMG]" if b[3] else "", b[2]))
        else:
            ti = b[1]
            lines.append("T%d BEGIN (после абзаца P%d)" % (b[1], b[3]))
            for ri, r in enumerate(b[2], 1):
                lines.append("T%dR%d\t%s" % (b[1], ri, " | ".join(r)))
            lines.append("T%d END" % b[1])
    open(dst, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("абзацев", pi, "таблиц", ti, "строк дампа", len(lines))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("самопроверка: нужны два аргумента <docx> <выход>")
        sys.exit(0)
    main(sys.argv[1], sys.argv[2])
