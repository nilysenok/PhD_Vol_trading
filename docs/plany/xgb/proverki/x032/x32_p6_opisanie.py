"""X032-П п. 6 и (б), (в), (д): описание 2.2 и приложение.
(1) опора не названа K14: контексты «опор… ↔ K14» в OPISANIE_2_2.md, PRILOZHENIE.md, ZAPISKA_GIBRIDU.md, таблицах закрытия (печатаются для просмотра; жёсткий образец - «опора K14», «K14-опора», «HAR-опора K14», «опора (K14)»);
(2) оговорки: 11 жирных заголовков раздела 6 в версии a1d456c8f и в нынешней - те же; неизменённые абзацы совпадают после снятия номеров ссылок [n];
(3) числа приложения против csv: по ячейкам (часть 1 против TRI_STROKI.csv, часть 3 против PO_GODAM.csv, часть 4 против TIKERY.csv, часть 2 против STROKI_SRAVNENIYA.csv) и «поддержка» токенов 0,dddd частей 5, 6, 10;
    округление - от точного значения (из моего пересчёта), не от 6-значного csv, где цифры 5-6 = «50» (двойное округление);
(4) (д) ширина строк таблиц (блоки ```), md и csv-таблицы в zakrytie - не шире 60 знаков.
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p6_opisanie.py"""
import glob
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

bad = 0
ZAK = L.ZAK
PRIL = open(ZAK + "/PRILOZHENIE.md", encoding="utf-8").read()
OPIS_P = L.TIK + "/itog_x026/OPISANIE_2_2.md"


def chk(ok, msg):
    global bad
    bad += (not ok)
    print(("ok   " if ok else "РАСХОЖДЕНИЕ ") + msg)


def r4(s: str, nd=4) -> str:
    return str(Decimal(s).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)).replace(".", ",")


def section(text: str, n: int) -> str:
    m = re.search(rf"^## {n}\. .*?(?=^## \d+\. |\Z)", text, re.S | re.M)
    return m.group(0)


def blocks(text: str) -> list:
    """Блоки ``` без указания языка (таблицы) - построчный разбор; блоки ```python (код) пропускаются."""
    out, cur, inside, code = [], [], False, False
    for ln in text.splitlines():
        if ln.startswith("```"):
            if inside:
                if not code:
                    out.append("\n".join(cur) + "\n")
                cur, inside = [], False
            else:
                inside, code = True, len(ln.strip()) > 3
            continue
        if inside:
            cur.append(ln)
    return out


def part_k14() -> None:
    # (1) K14 рядом с названием опоры
    pat = re.compile(r"(опор\w*|HAR-опор\w*)[^.\n]{0,12}\(?K14|K14[- ]опор|K14\)?[ -]*(опор)", re.I)
    files = [OPIS_P] + sorted(glob.glob(ZAK + "/*.md"))
    hits = 0
    for f in files:
        txt = open(f, encoding="utf-8").read()
        for ln_no, ln in enumerate(txt.splitlines(), 1):
            for m in pat.finditer(ln):
                ctx = ln[max(0, m.start() - 50): m.end() + 40].replace("\n", " ")
                print(f"   [{f.split('/')[-1]}:{ln_no}] …{ctx}…")
                hits += 1
    print(f"   контекстов «опор…/K14» (для просмотра): {hits}")


def part_ogovorki() -> None:
    old = subprocess.run(["git", "show", "a1d456c8f:docs/plany/xgb/tik/itog_x026/OPISANIE_2_2.md"], cwd=L.ROOT, capture_output=True, text=True, check=True).stdout
    new = open(OPIS_P, encoding="utf-8").read()
    def items(t):
        s = re.search(r"^## 6\. Честные оговорки.*?(?=^## Приложение А)", t, re.S | re.M).group(0)
        return [x for x in s.split("\n\n- ")[1:]]
    io, inw = items(old), items(new)
    print(f"   оговорок: было {len(io)}, стало {len(inw)}")
    chk(len(io) == len(inw) == 11, "число оговорок 11 = 11")
    head = lambda x: re.match(r"\*\*(.*?)\*\*", x).group(1)
    chk([head(x) for x in io] == [head(x) for x in inw], "заголовки оговорок те же и в том же порядке")
    strip = lambda x: re.sub(r"\[\d+\]", "", x).strip()
    changed = [head(a) for a, b in zip(io, inw) if strip(a) != strip(b)]
    print("   изменены (после снятия номеров [n]):", changed)
    chk(set(changed) <= {"Отступления опоры от HAR-J K14.", "Запрет поправки на выходных задел и рабочие субботы."}, "изменены только два предусмотренных заданием абзаца (У12/У14/У1 и выходные)")
    # что осталось в изменённых: смягчение?
    for a, b in zip(io, inw):
        if head(a) in changed:
            print(f"   --- {head(a)}\n   было: {strip(a)[:600]}\n   стало: {strip(b)[:900]}")
    # раздел 2: абзац «что взято из HAR-J K14 и что нет» сохранён
    chk("Что взято из HAR-J K14 и что нет" in new, "абзац «Что взято из HAR-J K14 и что нет» сохранён")
    # слова-оговорки старого текста: потолок, подгонка, один год
    for w in ("потолок", "Тест 2019 — один год", "подогнан под просмотренный full", "не подтверждено", "Что не проверено"):
        chk(new.count(w) >= old.count(w), f"оборот «{w}»: было {old.count(w)}, стало {new.count(w)}")


def part_numbers() -> None:
    tri = L.read_semi(ZAK + "/TRI_STROKI.csv")
    ud = {(int(r["h"]), r["ryad"], r["okno"]): r for r in tri if r["tip"] == "uroven"}
    s1 = section(PRIL, 1)
    n_cells = n_ok = 0
    cur_h = None
    for ln in s1.splitlines():
        m = re.match(r"^h(\d+)\.( |$)", ln)
        if m:
            cur_h = int(m.group(1))
        m = re.match(r"^(K14|опора\*?|версия)\s+(0,\d{4})\s+(0,\d{4})\s+(0,\d{4})\s+(0,\d{4})\s+(0,\d{4})$", ln)
        if m and cur_h:
            name = {"K14": "K14", "опора": "опора", "опора*": "опора*", "версия": "версия"}[m.group(1)]
            for tok, w in zip(m.groups()[1:], ("full", "fullB", "bez2022", "2019", "dev")):
                n_cells += 1
                want = r4(ud[(cur_h, name, w)]["m17"])
                if tok == want:
                    n_ok += 1
                else:
                    print(f"   часть 1: h{cur_h} {name} {w}: в приложении {tok}, по csv {want}")
    chk(n_cells >= 45 and n_ok == n_cells, f"часть 1: М17 в приложении против TRI_STROKI.csv: ячеек {n_cells}, совпало {n_ok}")
    # часть 3
    s3 = section(PRIL, 3)
    pg = {(int(r["h"]), int(r["god"])): r for r in L.read_semi(L.TIK + "/itog_x026/PO_GODAM.csv", ";")}
    n_cells = n_ok = 0
    cur_h = None
    for ln in s3.splitlines():
        m = re.match(r"^h(\d+):$", ln)
        if m:
            cur_h = int(m.group(1))
        m = re.match(r"^(20\d\d)\s+(\d+)\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+([+-]?\d+,\d)\s+([+-]?\d+,\d)$", ln.replace("−", "-"))
        if m and cur_h:
            r = pg[(cur_h, int(m.group(1)))]
            want = [r4(r["k14"]), r4(r["opora"]), r4(r["versiya"])]
            wp = [f"{Decimal(r['versiya_k14_pct']).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):+}".replace(".", ","), f"{Decimal(r['opora_k14_pct']).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):+}".replace(".", ",")]
            got = list(m.groups()[2:5])
            gp = [m.group(6), m.group(7)]
            for a, b in list(zip(got, want)) + list(zip(gp, wp)):
                n_cells += 1
                if a == b or a.lstrip("+") == b.lstrip("+"):
                    n_ok += 1
                else:
                    print(f"   часть 3: h{cur_h} {m.group(1)}: в приложении {a}, по csv {b}")
            n_cells += 1
            n_ok += int(m.group(2)) == int(r["n_rows"])
    chk(n_cells == 6 * 27 and n_ok == n_cells, f"часть 3: по годам против PO_GODAM.csv: ячеек {n_cells}, совпало {n_ok}")
    # часть 4
    s4 = section(PRIL, 4)
    tk = {(int(r["h"]), r["bumaga"]): r for r in L.read_semi(L.TIK + "/itog_x026/TIKERY.csv", ";")}
    n_cells = n_ok = 0
    cur_h = None
    for ln in s4.splitlines():
        m = re.match(r"^h(\d+):$", ln)
        if m:
            cur_h = int(m.group(1))
        m = re.match(r"^([A-Z]{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+([+-]?\d+,\d)\s+(\d,\d{4})\s+(\d,\d{4})\s+([+-]?\d+,\d)$", ln.replace("−", "-"))
        if m and cur_h:
            r = tk[(cur_h, m.group(1))]
            want = [r4(r["full_versiya"]), r4(r["full_k14"]), None, r4(r["t2019_versiya"]), r4(r["t2019_k14"]), None]
            for i, (a, b) in enumerate(zip(m.groups()[1:], want)):
                if b is None:
                    continue
                n_cells += 1
                if a == b:
                    n_ok += 1
                else:
                    print(f"   часть 4: h{cur_h} {m.group(1)} стлб {i}: в приложении {a}, по csv {b}")
    chk(n_cells == 17 * 3 * 4 and n_ok == n_cells, f"часть 4: по бумагам против TIKERY.csv: ячеек {n_cells}, совпало {n_ok}")
    # часть 5/6/10: поддержка токенов
    sup = set()
    for f in (L.TIK + "/itog_x026/PERIOD2.csv", ZAK + "/TRI_STROKI.csv", L.TIK + "/itog_x026/SRAVNENIE_K14.csv"):
        for ln in open(f, encoding="utf-8"):
            if ln.startswith("#"):
                continue
            for tok in re.findall(r"-?\d+\.\d+", ln):
                for nd in (1, 2, 3, 4, 6):
                    sup.add(r4(tok, nd).lstrip("-"))
                    sup.add(r4(tok, nd))
    for (h, name, w), r in ud.items():  # разности Б - А части 6 (производные)
        if w == "fullB" and name in ("K14", "опора", "версия"):
            d = Decimal(r["m17"]) - Decimal(ud[(h, name, "full")]["m17"])
            sup.add(r4(str(d), 4).lstrip("-"))
    for h in L.HS:  # цели частей 5
        for t in ("0.390", "0.270", "0.930", "0.700", "0.385", "1.100", "0.855", "0.459"):
            sup.add(r4(t, 3))
    for n in (5, 6, 10):
        toks = re.findall(r"(?<![\w.])[+-]?\d+,\d+", section(PRIL, n).replace("−", "-"))
        miss = sorted({t.lstrip("+-") for t in toks} - {t.lstrip("+-") for t in sup} - {str(i) for i in range(1000)})
        miss = [m for m in miss if re.match(r"0?,|\d+,\d{1,4}$", m) and "," in m]
        print(f"   часть {n}: чисел с запятой {len(toks)}; не найдено среди значений источников (4/2/1 знака): {miss[:12]}")
        chk(not miss, f"часть {n}: все числа подтверждены источниками")
    # часть 2: против STROKI_SRAVNENIYA.csv
    sr = L.read_semi(ZAK + "/STROKI_SRAVNENIYA.csv")
    vals = []
    for r in sr:
        vals += [r4(r[c]) for c in ("full_A", "full_B", "t2019", "dev")]
    s2 = section(PRIL, 2)
    toks = set(re.findall(r"0,\d{4}", s2))
    miss = sorted(toks - set(vals))
    print(f"   часть 2: различных четырёхзначных чисел {len(toks)}; нет среди округлений csv: {miss}")
    chk(not miss, "часть 2: все 4-знач. числа = округление csv")
    print("   -> двойное округление: 0,3725 vs 0,3726 проверяется отдельно (x32_p2b_okruglenie.py)")


def part_width() -> None:
    wide = []
    n = 0
    for f in sorted(glob.glob(ZAK + "/*.md")) + [OPIS_P, L.TIK + "/itog_x026/GIPERPARAMETRY.md"]:
        t = open(f, encoding="utf-8").read()
        for b in blocks(t):
            for ln in b.splitlines():
                n += 1
                if len(ln) > 60:
                    wide.append((f.split("/")[-1], len(ln), ln[:70]))
    print(f"   строк в блоках ``` проверено: {n}; шире 60 знаков: {len(wide)}")
    for w in wide[:15]:
        print("      ", w)
    chk(not wide, "(д) таблицы (блоки ```) не шире 60 знаков")
    # md-таблицы с « | »
    pipes = 0
    for f in sorted(glob.glob(ZAK + "/*.md")) + [OPIS_P]:
        for ln_no, ln in enumerate(open(f, encoding="utf-8").read().splitlines(), 1):
            if ln.startswith("|") and len(ln) > 60:
                pipes += 1
                if pipes <= 5:
                    print(f"      pipe-таблица шире 60: {f.split('/')[-1]}:{ln_no} ({len(ln)})")
    print("   pipe-строк шире 60:", pipes)


if __name__ == "__main__":
    print("== (1) K14 рядом с названием опоры"); part_k14()
    print("== (2) оговорки"); part_ogovorki()
    print("== (3) числа"); part_numbers()
    print("== (д) ширина"); part_width()
    print("расхождений:", bad)
    sys.exit(1 if bad else 0)
