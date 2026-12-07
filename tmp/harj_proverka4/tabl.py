"""П4: разбор таблиц markdown и сверка напечатанного числа с моим значением.

Число в тексте считается равным моему, если |напечатанное − моё| <= половины единицы последнего напечатанного знака
(с запасом 1e-9 на двоичное представление) — то есть напечатанное есть верное округление моего значения.
"""
import re

MINUS = {"−": "-", "–": "-", "−": "-"}


def tablicy(path):
    """Список таблиц файла: {'stroka': номер строки шапки, 'shapka': [...], 'stroki': [(номер, [ячейки])], 'pered': [текст перед таблицей]}."""
    lines = open(path, encoding="utf-8").read().split("\n")
    out, i, pered = [], 0, []
    while i < len(lines):
        s = lines[i]
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-| :]+\|\s*$", lines[i + 1]):
            t = {"stroka": i + 1, "shapka": yach(s), "stroki": [], "pered": pered, "shirina": [len(s), len(lines[i + 1])]}
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                t["stroki"].append((i + 1, yach(lines[i])))
                t["shirina"].append(len(lines[i]))
                i += 1
            posle = []
            j = i
            while j < len(lines) and not lines[j].startswith("|") and not lines[j].startswith("#"):
                if lines[j].strip():
                    posle.append((j + 1, lines[j]))
                j += 1
            t["posle"] = posle
            out.append(t)
            pered = []
            continue
        if s.strip():
            pered.append((i + 1, s))
        i += 1
    return out


def yach(s):
    return [c.strip() for c in s.strip().strip("|").split("|")]


def chislo(s):
    """(значение, число знаков после запятой) или None для прочерка и нечисла."""
    t = s.strip().replace("**", "").replace("%", "").replace(" ", "").strip()
    for a, b in MINUS.items():
        t = t.replace(a, b)
    t = t.replace(",", ".")
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?", t):
        return None
    nd = len(t.split(".")[1]) if "." in t else 0
    return float(t), nd


class Sverka:
    def __init__(self):
        self.vsego, self.osh = 0, []

    def chislo(self, fajl, stroka, chto, tekst, moe):
        """Напечатанное tekst против моего значения moe (None — должно быть прочерком)."""
        self.vsego += 1
        p = chislo(tekst)
        if moe is None:
            if p is not None:
                self.osh.append((fajl, stroka, chto, tekst, "прочерк"))
            return
        if p is None:
            self.osh.append((fajl, stroka, chto, tekst, repr(moe)))
            return
        v, nd = p
        if abs(v - moe) > 0.5 * 10 ** (-nd) * (1 + 1e-6) + 1e-12:
            self.osh.append((fajl, stroka, chto, tekst, f"{moe:.{nd + 3}f}"))

    def tekst(self, fajl, stroka, chto, napisano, nado):
        self.vsego += 1
        if napisano != nado:
            self.osh.append((fajl, stroka, chto, napisano, nado))

    def itog(self, imya):
        print(f"{imya}: сверено ячеек {self.vsego}, расхождений {len(self.osh)}")
        for f, s, c, n, m in self.osh:
            print(f"  РАСХОЖДЕНИЕ {f}:{s} [{c}] написано «{n}», получилось {m}")
        return len(self.osh)
