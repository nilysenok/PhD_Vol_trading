"""X032-П (б): округление ячеек строк сравнения. Все строки вида «h  ступень · форма  full А full Б 2019 dev  n/m» из STROKI_SRAVNENIYA.md, PRILOZHENIE.md, OPISANIE_2_2.md:
сравниваются между документами (одна и та же пара на одном h - те же четыре числа) и с точным значением (мой пересчёт из ячеек, чтение А для пар с ячейками круга 10-11; для T12_18gp12, T12_20v100
чтение А в ячейках отсутствует - у них full А берётся из krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv, остальные три числа - мой счёт). Округление - half-up от точного значения.
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p2b_okruglenie.py"""
import csv
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

PAT = re.compile(r"^\s*(\d+)\s+(T\S+) · (\S+)\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d)/(\d)\s*$")
DOCS = {"STROKI_SRAVNENIYA.md": L.ZAK + "/STROKI_SRAVNENIYA.md", "PRILOZHENIE.md": L.ZAK + "/PRILOZHENIE.md", "OPISANIE_2_2.md": L.TIK + "/itog_x026/OPISANIE_2_2.md"}


def q4(x: float) -> str:
    return str(Decimal(repr(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)).replace(".", ",")


def old_full_a() -> dict:
    out = {}
    for r in csv.DictReader(open(L.TIK + "/krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv", encoding="utf-8")):
        if r["okno"] == "full" and r["kod"] in ("П1", "П2", "П3"):
            out[(int(r["h"]), r["stupen"], r["forma"])] = float(r["A"])
    return out


def main() -> int:
    got = {}
    for name, path in DOCS.items():
        rows = [PAT.match(ln).groups() for ln in open(path, encoding="utf-8") if PAT.match(ln)]
        got[name] = rows
        print(f"{name}: строк «h ступень · форма …» {len(rows)}")
    base = got["STROKI_SRAVNENIYA.md"]
    bad = 0
    # 1. между документами: у PRILOZHENIE и OPISANIE пары названы под таблицей, строки вида «h5   0,6592  0,6597  0,3925  0,3725   2/3» - сравниваем мультимножества (h, 4 числа, n/m)
    pat2 = re.compile(r"^h(\d+)\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d)/(\d)\s*$")
    from collections import Counter
    def sec(path, start, end):
        t = open(path, encoding="utf-8").read()
        i = t.index(start)
        j = t.index(end, i + 5)
        return t[i:j]
    ref = Counter((r[0],) + r[3:9] for r in base)
    # версия-справка входит в таблицы: добавлена в обеих (h1-h22 строки версии) - в STROKI md она тоже есть (блок 0)
    pages = {"PRILOZHENIE.md": sec(DOCS["PRILOZHENIE.md"], "## 2. Строки сравнения", "## 3. По годам"),
             "OPISANIE_2_2.md": sec(DOCS["OPISANIE_2_2.md"], "### 5.8", "### 5.9") if "### 5.9" in open(DOCS["OPISANIE_2_2.md"], encoding="utf-8").read() else sec(DOCS["OPISANIE_2_2.md"], "### 5.8", "## 6.")}
    for name, text in pages.items():
        c = Counter(tuple(m.groups()) for m in (pat2.match(ln) for ln in text.splitlines()) if m)
        extra, miss = sorted((c - ref).elements()), sorted((ref - c).elements())
        print(f"{name} против STROKI_SRAVNENIYA.md: строк {sum(c.values())}; только здесь {len(extra)}, только там {len(miss)}")
        for r in extra:
            print("   только в", name, r)
        for r in miss:
            print("   только в STROKI_SRAVNENIYA.md:", r)
        bad += len(extra) + len(miss)
    # 2. с точным значением
    oldA = old_full_a()
    n = 0
    for h, st, fm, a, b, c, d, k, m in base:
        h = int(h)
        w = L.pair_windows(st, fm, h)
        fullA = oldA.get((h, st, fm), w["full"])
        exact = [fullA, w["fullB"], w["2019"], w["dev"]]
        for i, (tok, ex) in enumerate(zip((a, b, c, d), exact)):
            n += 1
            if tok != q4(ex):
                print(f"   STROKI_SRAVNENIYA.md: h{h} {st} · {fm} столбец {('full А', 'full Б', '2019', 'dev')[i]}: в тексте {tok}, по точному {ex!r} -> {q4(ex)}")
                bad += 1
    print(f"сверено чисел STROKI_SRAVNENIYA.md с точным значением: {n}; расхождений округления в этом документе: {bad}")
    # 3. общее правило: все 6-значные значения csv вида xxxx50 (и xxxx50.. рядом), где half-up от 6 знаков != half-up от точного, - только эта таблица
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
