"""G6: подача K1 — отдельный подраздел, K1 не в составе гибрида, запрещённых формулировок нет."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

POINTS = [
    ("Ж-325 п. 1: K1 не в самостоятельных моделях", r"K1 не включается в самостоятельные модели"),
    ("Ж-325 п. 2: отдельный подраздел «механический компонент цели»", r"(?m)^## \d+\.\d+\. Механический компонент цели"),
    ("Ж-325 п. 2 / (137) п. 2: дивидендные даты не исключаются", r"дивидендные даты не исключаются"),
    ("Ж-325 п. 2: K1 отдельными строками", r"отдельными строками"),
    ("(137) п. 1: контрольная строка «гибрид + K1 против модели + K1s»", r"гибрид \+ K1 против модели \+ K1s"),
    ("(137) п. 3: потолок идеального знания", r"[Пп]отолок идеального знания"),
]
FORBIDDEN = [r"K1 (улучшает|повышает точность)", r"гибрид с K1 (превосходит|лучше)", r"(?<!если )(?<!не )K1 входит в (выпускаемый )?гибрид",
             r"K1 вошёл", r"(?<!а не )улучшени[ея] прогноза волатильности", r"K1 в самостоятельных моделях (улучшает|учтён)"]


def check(doc=None):
    doc = doc if doc is not None else open(lib.GL2 + "CH2_MODELI_R12.md", encoding="utf-8").read()
    ok = [name for name, pat in POINTS if re.search(pat, doc)]
    miss = [name for name, pat in POINTS if not re.search(pat, doc)]
    forb = []
    for pat in FORBIDDEN:
        for m in re.finditer(pat, doc):
            ctx = doc[max(0, m.start() - 4):m.end()]
            if "не входит в" in doc[max(0, m.start() - 4):m.end() + 0] or doc[max(0, m.start() - 3):m.start()] == "не ":
                continue
            forb.append(m.group(0))
    # K1 не в составе гибрида: ни в манифестах, ни в базе абляции
    inh = []
    for h in lib.HS:
        hy = lib.manifest(h)["hybrid"]
        for key in ("id", "form"):
            if re.search(r"K1(?!s)", str(hy.get(key, ""))) or re.search(r"K1", str(hy["simple"].get(key, ""))):
                inh.append("h%d %s" % (h, key))
    return len(ok), len(POINTS), miss, forb, inh


if __name__ == "__main__":
    ok, tot, miss, forb, inh = check()
    print("пунктов (137) п. 1–3 и Ж-325 п. 1–2: %d из %d%s; запрещённых формулировок: %d%s; K1 в составе гибрида: %s" % (
        ok, tot, (" (нет: " + "; ".join(miss) + ")") if miss else "", len(forb), (" (" + "; ".join(forb) + ")") if forb else "", ", ".join(inh) or "нет"))
    sys.exit(1 if miss or forb or inh else 0)
