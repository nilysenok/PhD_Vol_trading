"""Р5-PRESV, G2: числа слайдов PRES против таблиц-источников (копирование). Свой код проверяющего; модули авторов не импортируются.

Запуск из корня репозитория: python3 docs/otchety/gl3v/VERIFY_R5_PRES/v1_slides.py
Печатает по слайду: число проверенных ячеек и список расхождений. rc 0 всегда (расхождения — результат, не отказ); rc 1 при неразобранном слайде.
Самопроверка (`--selftest`): известный ответ и мутант (подменённое число должно ловиться).
"""
import csv
import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
G = ROOT / "docs/otchety/gl3v"
PRES = Path(os.environ.get("PRES_DIR", G / "PRES"))  # PRES_DIR — каталог копии слайдов для мутантов


def rows(p):
    with open(G / p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def comma(x):
    return str(x).replace(".", ",")


def md_tables(text):
    """Все таблицы markdown: список (заголовок, [строки-списки ячеек])."""
    out, cur = [], None
    for ln in text.splitlines():
        if ln.startswith("|"):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if cur is None:
                cur = [c, []]
            elif all(re.fullmatch(r":?-+:?", x) for x in c):
                continue
            else:
                cur[1].append(c)
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


class Rep:
    def __init__(self):
        self.n, self.bad = {}, {}

    def chk(self, sl, what, got, exp):
        self.n[sl] = self.n.get(sl, 0) + 1
        if got != exp:
            self.bad.setdefault(sl, []).append(f"{what}: слайд «{got}» ≠ источник «{exp}»")

    def note(self, sl, msg):
        self.bad.setdefault(sl, []).append(msg)


FINAL = rows("STAT/FINAL_ZH5.csv")


def final_row(hyp, h):
    key = {"H1": "H1 (официальная"}.get(hyp, hyp + ":" if re.fullmatch(r"H1\.\d", hyp) else hyp)
    for r in FINAL:
        if r["Гипотеза"].startswith(key) and r["Горизонт"] == h:
            return r
    return None


def fmt_final(r, col):
    v = r[col]
    return comma(v) if col != "Вывод" else v


def verdict_ok(slide_txt, src_txt):
    """Слайд может сокращать вывод до первой части до «:»/«(»; полный текст источника должен начинаться с него."""
    first = lambda s: re.split(r"[;:(]", s)[0].strip()  # noqa: E731
    return slide_txt in src_txt or (first(slide_txt) == first(src_txt) and ("Ж7" in slide_txt) == ("Ж7" in src_txt))


REF = re.compile(r"`STAT/FINAL_ZH5\.csv` · (H1(?:\.\d)?|Гибрид против [\w-]+), (h\d+|все три горизонта) · «([^»]+)»")


def check_value_tables(sl, text, rep):
    """Таблицы «величина | значение | ячейка-источник»: значения со ссылкой на FINAL_ZH5 и TAB_ITOG_3.7/3.6."""
    for head, body in md_tables(text):
        if head[:3] != ["величина", "значение", "ячейка-источник"]:
            continue
        for c in body:
            m = REF.search(c[2])
            if m:
                hyp, h, col = m.groups()
                if h.startswith("все"):
                    r = [x for x in FINAL if x["Горизонт"].startswith("h1, h5")][0]
                else:
                    r = final_row(hyp, h)
                if r is None:
                    rep.note(sl, f"нет строки источника {hyp},{h}")
                    continue
                if col == "Вывод":
                    rep.chk(sl, f"{c[0]} (Вывод)", verdict_ok(c[1], r["Вывод"]), True)
                else:
                    rep.chk(sl, c[0], c[1], fmt_final(r, col))
            elif "TAB_ITOG_3.7.csv" in c[2] and "воспроизведённый" in c[2]:
                hh = re.search(r"строка=h=(\d+)", c[2]).group(1)
                r = [x for x in rows("TAB/TAB_ITOG_3.7.csv") if x["строка"] == f"h={hh}" and x["столбец"].startswith("t (оригинал")][0]
                rep.chk(sl, c[0], c[1], comma(f"{float(r['воспроизведённый']):.2f}"))
            elif "TAB_ITOG_3.6.csv" in c[2] and "объяснение" in c[2]:
                r = [x for x in rows("TAB/TAB_ITOG_3.6.csv") if x["строка"] == "LightGBM" and x["столбец"] == "H = 5"][0]
                rep.chk(sl, c[0], c[1], r["объяснение"])


def check_slide13(text, rep):
    for head, body in md_tables(text):
        if head[0] != "гипотеза":
            continue
        for c in body:
            name, h = c[0], c[1]
            if name.startswith("H1 (официальная"):
                r = final_row("H1", h)
            elif re.match(r"H1\.\d:", name):
                r = final_row(name[:4], h)
            else:
                r = final_row(name, h)
            if r is None:
                rep.note("13", f"нет строки источника: {name} {h}")
                continue
            exp = [comma(r["QLIKE эталона"]), comma(r["QLIKE новой"]), comma(r["Δ, %"]), comma(r["DM"]), comma(r["p скорр."]), r["Вывод"]]
            for lab, g, e in zip(["QLIKE эталона", "QLIKE новой", "Δ", "DM", "p Холма"], c[2:7], exp):
                rep.chk("13", f"{name} {h} {lab}", g, e)
            rep.chk("13", f"{name} {h} вывод", verdict_ok(c[7], r["Вывод"]) or c[7] == r["Вывод"], True)


def check_slide7(text, rep):
    fig = rows("FIG/FIG_ITOG_3.6.csv")
    t36 = rows("TAB/TAB_ITOG_3.6.csv")
    t37 = rows("TAB/TAB_ITOG_3.7.csv")
    tabs = md_tables(text)
    for head, body in tabs:
        if head[0] == "модель" and "было h1" in head:  # график
            for c in body:
                for i, h in enumerate(("1", "5", "22")):
                    r = [x for x in fig if x["ряд"] == c[0] and x["x"] == h][0]
                    rep.chk("7", f"график {c[0]} h{h} было", c[1 + 2 * i], comma(f"{float(r['первоначальная']):.3f}"))
                    rep.chk("7", f"график {c[0]} h{h} итог", c[2 + 2 * i], comma(f"{float(r['итоговая']):.4f}"))
        if head[0] == "модель, h":
            for c in body:
                m = re.match(r"(HAR-J|Гибрид) h(\d+)", c[0])
                r = [x for x in t36 if x["строка"] == m.group(1) and x["столбец"] == f"H = {m.group(2)}"][0]
                rep.chk("7", f"{c[0]} было", c[1], r["оригинал"])
                rep.chk("7", f"{c[0]} воспроизведено", c[2], comma(f"{float(r['воспроизведённый']):.4f}"))
                rep.chk("7", f"{c[0]} итог", c[3], comma(f"{float(r['итоговый']):.4f}"))
                rep.chk("7", f"{c[0]} n", c[4], r["n"])
                if m.group(1) == "HAR-J":
                    rep.chk("7", f"{c[0]} пояснение", c[5], r["объяснение"])
        if head[0] == "горизонт":
            for c in body:
                h = re.search(r"h(\d+)", c[0]).group(1)
                f = final_row("H1", f"h{h}")
                o = [x for x in t37 if x["строка"] == f"h={h}" and x["столбец"].startswith("t (оригинал")][0]
                rep.chk("7", f"DM h{h} t старое", c[1], o["оригинал"])
                rep.chk("7", f"DM h{h} t воспр", c[3], comma(f"{float(o['воспроизведённый']):.2f}"))
                for lab, g, col in (("DM", c[4], "DM"), ("p", c[5], "p"), ("p Холма", c[6], "p скорр."), ("Δ", c[7], "Δ, %")):
                    rep.chk("7", f"DM h{h} {lab}", g, comma(f[col]))
    gj = {h: [x for x in fig if x["ряд"] == "GJR-GARCH" and x["x"] == h][0] for h in ("1", "5", "22")}
    hj = {h: [x for x in fig if x["ряд"] == "HAR-J" and x["x"] == h][0] for h in ("1", "5", "22")}
    for h in ("1", "5", "22"):
        pc = (float(gj[h]["итоговая"]) - float(hj[h]["итоговая"])) / float(hj[h]["итоговая"]) * 100
        m = re.search(rf"GJR-GARCH к HAR-J, % \(тест 2019, h{h}\) \| \+(\d+)", text)
        rep.chk("7", f"GJR/HAR-J % h{h} (пересчёт {pc:.1f})", m.group(1), str(round(pc)))


def check_slide25(text, rep):
    t = {(r["строка"], r["столбец"]): r for r in rows("TAB/TAB_ITOG_3.8.csv")}
    for head, body in md_tables(text):
        if head[0] != "метрика":
            continue
        for c in body:
            nm = {"QLIKE": "QLIKE", "RMSE ×10⁴": "RMSE (×10⁴)", "MAE ×10⁴": "MAE (×10⁴)"}[c[0]]
            mod = "HAR-J" if c[1] == "HAR-J" else "Гибридная"
            for i, h in enumerate(("1", "5", "22")):
                r = t[(f"{nm} {mod}", f"h = {h} день")]
                dp = 4 if nm == "QLIKE" else 2
                rep.chk("25", f"{c[0]} {c[1]} h{h} было", c[2 + 2 * i], r["оригинал"])
                rep.chk("25", f"{c[0]} {c[1]} h{h} итог", c[3 + 2 * i], comma(f"{float(r['итоговый']):.{dp}f}"))


def check_slide25_docx(text, rep):
    """«Было» слайда 25 против DISS/ISHODNYE.csv (docx табл. 3.9): блоки строк QLIKE (3–4), RMSE (6–7), MAE (9–10)."""
    ish = {}
    for r in rows("DISS/ISHODNYE.csv"):
        m = re.match(r"строка (\d+): ", r["строка"]) if r["таблица"] == "Таблица 3.9" else None
        if m and r["столбец"].startswith("h = "):
            ish[(int(m.group(1)), re.search(r"\d+", r["столбец"]).group())] = r["значение"]
    first = {"QLIKE": 3, "RMSE ×10⁴": 6, "MAE ×10⁴": 9}
    for head, body in md_tables(text):
        if head[0] != "метрика":
            continue
        for c in body:
            ln = first[c[0]] + (0 if c[1] == "HAR-J" else 1)
            for i, h in enumerate(("1", "5", "22")):
                rep.chk("25", f"docx 3.9 строка {ln} h{h}: было", c[2 + 2 * i], ish[(ln, h)])


def sostav_sets():
    lines = (G / "DATA/SOSTAV_17.md").read_text(encoding="utf-8").splitlines()
    rows_ = {}
    for ln in lines:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 7 and re.fullmatch(r"[A-Z]{4}", c[0]):
            rows_[c[0]] = c
    arch = {t for t, c in rows_.items() if c[6].replace("*", "") == "да"}
    sl24 = {t for t, c in rows_.items() if c[3].replace("*", "") == "да"}
    return arch, sl24


def check_slide24_6(rep):
    arch, sl24 = sostav_sets()
    text = (PRES / "SLAJD_24.md").read_text(encoding="utf-8")
    block = (ROOT / "docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md").read_text(encoding="utf-8")
    m = re.search(r"SBER, GAZP, LKOH, ROSN[^.\n]+", block)
    orig = set(re.findall(r"[A-Z]{4}", m.group(0)))
    rep.chk("24", "исходный слайд 24 в блоке = SOSTAV_17 (столбец слайда 24)", orig, sl24)
    rep.chk("24", "число архивных", len(arch), 17)
    rep.chk("24", "убрать", sorted(orig - arch), ["GAZP", "GMKN", "ROSN"])
    rep.chk("24", "добавить", sorted(arch - orig), ["IRAO", "LSRG", "OGKB"])
    data_py = (ROOT / "models_v2/gl3v/common/data.py").read_text(encoding="utf-8")
    tick = set(re.findall(r'"([A-Z]{4})"', re.search(r"TICKERS = \(([^)]*)\)", data_py, re.S).group(1)))
    rep.chk("24", "data.py TICKERS = архивный состав", tick, arch)
    for head, body in md_tables(text):
        if head[0] == "№":
            tk = {c[1] for c in body}
            rep.chk("24", "таблица слайда: состав", tk, arch)
            for c in body:
                rep.chk("24", f"{c[1]} есть на исходном слайде", c[4], "да" if c[1] in orig else "нет")
            # название/сектор против DISS/ISHODNYE (docx 2.1)
            ish = {}
            for r in rows("DISS/ISHODNYE.csv"):
                if r["таблица"] == "Таблица 2.1":
                    t = r["строка"].split(": ")[-1]
                    ish.setdefault(t, {})[r["столбец"]] = r["значение"]
            for c in body:
                d = ish.get(c[1])
                if d is None:
                    rep.chk("24", f"{c[1]} название", c[2], "нет в первоисточнике")
                else:
                    rep.chk("24", f"{c[1]} название", c[2], d["Компания"])
                    rep.chk("24", f"{c[1]} сектор", c[3], d["Сектор"])
    t6 = (PRES / "SLAJD_6.md").read_text(encoding="utf-8")
    m6 = re.search(r"Выборка расчётов — 17 бумаг архивного состава: ([A-Z, ]+)", t6)
    rep.chk("6", "тикеры в формулировке слайда 6 = архив", set(re.findall(r"[A-Z]{4}", m6.group(1))), arch)
    rep.chk("6", "порядок тикеров слайда 6 = порядок слайда 24", re.findall(r"[A-Z]{4}", m6.group(1)),
            [c[1] for _, b in md_tables(text) if _[0] == "№" for c in b])
    orig6 = set(re.findall(r"[A-Z]{4}", "SBER, GAZP, LKOH, GMKN, ROSN, NVTK, MGNT, MTSS, ALRS, CHMF, NLMK, PLZL, TATN, VTBR, MOEX, IRAO, SNGS"))
    v8 = (ROOT / "moex_volatility/scripts/create_presentation_v8.py").read_text(encoding="utf-8")
    rep.chk("6", "первоначальные тикеры слайда 6 есть в v8", all(t in v8 for t in orig6), True)
    for line in re.findall(r"(?:qlike|dm|slide|слайд)", ""):
        pass
    t37 = (G / "TAB/TAB_ITOG_3.7.md").read_text(encoding="utf-8")
    t35 = (G / "TAB/TAB_ITOG_3.5.md").read_text(encoding="utf-8")
    for key, src in (("период и агрегация", t37), ("протокол теста 2019", t35)):
        for head, body in md_tables(t6):
            for c in body:
                if c[0] == key:
                    rep.chk("6", key, c[1].rstrip(".") in src, True)
    for ln in t6.splitlines():
        if "periods" in ln:
            pass


NUM = re.compile(r"(?<![\w.])[+−-]?\d+,\d+")


def check_bullets(sl, text, rep):
    """Каждое десятичное число в «Предлагаемая формулировка» должно быть в таблицах слайда или в его блоке «Новые числа» — иначе «нет источника на слайде»."""
    m = re.search(r"## Предлагаемая формулировка(.*?)(?=\n## |\Z)", text, re.S)
    new = re.search(r"## Новые числа(.*?)## Предлагаемая формулировка", text, re.S)
    if not m or not new:
        return
    pool = set(x.lstrip("+−-") for x in NUM.findall(new.group(1)))
    for b in m.group(1).splitlines():
        for n in NUM.findall(re.sub(r"\(\d+\)", "", b)):
            if n.lstrip("+−-") not in pool:
                rep.note(sl, f"число «{n}» в формулировке отсутствует в таблицах слайда: {b.strip()[:90]}")
            else:
                rep.n[sl] = rep.n.get(sl, 0) + 1


def registry_sha(rep):
    last = {}
    for r in rows("VERIFY_STATUS_ITOG.csv"):
        last[r["объект"]] = r
    for k, f in (("Таблица 3.6", "TAB/TAB_ITOG_3.6.csv"), ("Таблица 3.7", "TAB/TAB_ITOG_3.7.csv"), ("Таблица 3.8", "TAB/TAB_ITOG_3.8.csv"),
                 ("Рисунок 3.6", "FIG/FIG_ITOG_3.6.csv")):
        r = last.get(k)
        ok = r and hashlib.sha256((G / f).read_bytes()).hexdigest() == r["sha256"]
        print(f"реестр VERIFY_STATUS_ITOG: {k}: вердикт «{r['вердикт'] if r else '—'}», sha файла {'совпал' if ok else 'НЕ совпал'}")


def run():
    rep = Rep()
    for sl in ("3", "4", "5", "6", "7", "13", "14", "16", "24", "25"):
        text = (PRES / f"SLAJD_{sl}.md").read_text(encoding="utf-8")
        check_value_tables(sl, text, rep)
        check_bullets(sl, text, rep)
        if sl == "7":
            check_slide7(text, rep)
        if sl == "13":
            check_slide13(text, rep)
        if sl == "25":
            check_slide25(text, rep)
            check_slide25_docx(text, rep)
    check_slide24_6(rep)
    return rep


def selftest():
    rep = Rep()
    rep.chk("x", "известный", comma("0.3689"), "0,3689")
    rep.chk("x", "мутант: подменённое число", "0,3690", "0,3689")
    assert len(rep.bad.get("x", [])) == 1 and rep.n["x"] == 2
    assert verdict_ok("недостаточно данных", "недостаточно данных: гибрид не построен") and not verdict_ok("не подтверждена", "подтверждена по критерию")
    assert not verdict_ok("подтверждена по принятому критерию", "подтверждена частично; окно (Ж7)")  # мутант: подмена статуса
    assert comma("<0.0001") == "<0,0001"
    print("самопроверка ок")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        sys.exit(0)
    rep = run()
    for sl in ("3", "4", "5", "6", "7", "13", "14", "16", "24", "25"):
        print(f"Слайд {sl}: проверено ячеек/значений {rep.n.get(sl, 0)}; замечаний {len(rep.bad.get(sl, []))}")
        for b in rep.bad.get(sl, []):
            print("   -", b)
    registry_sha(rep)
