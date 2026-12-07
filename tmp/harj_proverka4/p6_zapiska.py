"""П4, G9: записка ITOG2/ZAPISKA_CHATAM.md — имя версии, пути существуют, чтение названо, числа равны моему счёту, sha256 верны."""
import glob
import hashlib
import itertools
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakty as FK
import moj as M
import tabl as T

put = f"{M.ITOG2}/ZAPISKA_CHATAM.md"
fajl = "ITOG2/ZAPISKA_CHATAM.md"
txt = open(put, encoding="utf-8").read()
stroki = txt.split("\n")
osh = []


def bad(s):
    osh.append(s)
    print("РАСХОЖДЕНИЕ:", s)


def nomer(frag):
    return next(i + 1 for i, s in enumerate(stroki) if frag in s)


# ---- имя версии и описание
imena = set(re.findall(r"K\d+\.L\d+\.J[\d-]+\.W\d+\.U\d+", txt))
print(f"имена версий в записке: {sorted(imena)}")
if imena != {M.VERSIYA}:
    bad(f"{fajl}: имена версий {sorted(imena)}, ожидалось только {M.VERSIYA}")
opis = stroki[nomer("**Версия:**") - 1]
nado = ["степень 0,625", "J_t и лаги 5, 6, 8, 10, 12", "окно 62 мес.", "порог фильтра 1,25", "10 параметров на бумагу", "Переоценка раз в год", "до конца Y−2"]
for n in nado:
    if n not in opis:
        bad(f"{fajl}:{nomer('**Версия:**')}: в описании версии нет «{n}»")
print(f"описание версии: найдено {sum(n in opis for n in nado)} из {len(nado)} признаков спецификации")

# ---- пути
def raskryt(p):
    chasti = re.split(r"(\{[^}]*\})", p)
    var = [c[1:-1].split(",") if c.startswith("{") else [c] for c in chasti]
    return ["".join(x) for x in itertools.product(*var)]


puti = re.findall(r"`(/Users/[^`]+)`", txt)
vsego = 0
for p in puti:
    for q in raskryt(p):
        if "*" in q:
            n = len(glob.glob(q))
            vsego += n
            print(f"  шаблон {os.path.basename(q)}: файлов {n}")
            if n == 0 or ("K11.Jl15_*" in q and n != 24):
                bad(f"{fajl}: по шаблону {q} файлов {n}")
        else:
            vsego += 1
            if not os.path.exists(q):
                bad(f"{fajl}: пути нет: {q}")
            if q.endswith(".parquet") and "(и `.csv`)" in stroki[nomer(p) - 1] and not os.path.exists(q[:-8] + ".csv"):
                bad(f"{fajl}: нет csv рядом с {q}")
for p in ("ITOG2/ITOG.md", "ryady/README.md"):
    q = f"{M.ROOT}/docs/plany/harj/{p}" if p.startswith("ITOG2") else f"{M.ITOG2}/{p}"
    if f"`{p}`" not in txt or not os.path.exists(q):
        bad(f"{fajl}: ссылка {p}")
print(f"абсолютных путей в записке {len(puti)}, после раскрытия проверено файлов {vsego}; все существуют: {not any('пути нет' in o or 'шаблону' in o for o in osh)}")
if "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/" not in txt or "gl3-v-harj" not in txt:
    bad(f"{fajl}: не названа рабочая копия или ветка")

# ---- чтение названо
for n in ("**Каноническое чтение А:** по ГОДУ ДАТЫ прогноза 2017–2025, rv > 0", "строки `v_m17`", "среднее по 17 бумагам среднего QLIKE бумаги", "**Чтение чата XGBoost (Б):** отсечка по дате ЦЕЛИ (`tp` ≤ 31.12.2025)", "чтение А, два периода"):
    if n not in txt:
        bad(f"{fajl}: чтение не названо: нет «{n}»")
print("чтение названо: каноническое А (год даты прогноза, rv > 0, v_m17), Б (дата цели ≤ 31.12.2025), определение М17")

# ---- схема
sh = stroki[nomer("Схема:") - 1]
for h in (1,):
    P = f"{M.ITOG2}/ryady/HARJ_{M.VERSIYA}"
    kol = {"ryad": list(pd.read_parquet(f"{P}_h{h}.parquet").columns), "t": list(pd.read_parquet(f"{P}_T2019_h{h}.parquet").columns), "pot": list(pd.read_parquet(f"{P}_POTERI_full_h{h}.parquet").columns)}
if "`ticker, date, tp, f, rv, step, repl`" not in sh or kol["ryad"] != ["ticker", "date", "tp", "f", "rv", "step", "repl"] or kol["t"] != kol["ryad"] + ["rol"] or kol["pot"] != kol["ryad"] + ["loss", "god", "v_m17", "tp_le_2025"] or "`loss, god, v_m17, tp_le_2025`" not in sh:
    bad(f"{fajl}: схема не равна столбцам файлов")
print(f"схема записки равна столбцам файлов: {kol['ryad']}; тест +rol; потери +loss, god, v_m17, tp_le_2025")

# ---- числа
F = {h: FK.fakty(h) for h in M.GORIZONTY}
S = T.Sverka()
tt = T.tablicy(put)
assert len(tt) == 2 and tt[0]["shapka"] == ["число", "чтение А", "чтение Б", "строк снято"] and tt[1]["shapka"] == ["число", "цель", "до 2025", "откл,%", "до 03.02", "откл,%"], [t["shapka"] for t in tt]
for n, y in tt[0]["stroki"]:
    h = int(re.fullmatch(r"h(\d+) full", y[0]).group(1))
    for k, v in enumerate((F[h]["do2025"]["m17"], F[h]["B"]["m17"], F[h]["B"]["snyato"]), 1):
        S.chislo(fajl, n, f"{y[0]} {tt[0]['shapka'][k]}", y[k], v)
for n, y in tt[1]["stroki"]:
    m = re.fullmatch(r"h(\d+) (full|т2019)", y[0])
    h, test = int(m.group(1)), m.group(2) == "т2019"
    cel = M.CEL_TEST[h] if test else M.CEL_FULL[h]
    a = F[h]["T"] if test else F[h]["do2025"]["m17"]
    b = F[h]["T"] if test else F[h]["do0302"]["m17"]
    for k, v in enumerate((cel, a, M.otkl(a, cel), b, M.otkl(b, cel)), 1):
        S.chislo(fajl, n, f"{y[0]} {tt[1]['shapka'][k]}", y[k], v)
assert len(tt[0]["stroki"]) == 3 and len(tt[1]["stroki"]) == 6
o1 = S.itog("таблицы записки")

# ---- sha256
zap = re.findall(r"^(HARJ_\S+\.parquet) — ([0-9a-f]{64})$", txt, flags=re.M)
ne = 0
for n, s in zap:
    q = f"{M.ITOG2}/{'ryady_2026' if '_Y2026_' in n else 'ryady'}/{n}"
    if hashlib.sha256(open(q, "rb").read()).hexdigest() != s:
        ne += 1
        bad(f"{fajl}: sha256 {n}")
print(f"sha256 в записке: записей {len(zap)}, не равных фактическим {ne}")
if len(zap) != 15:
    bad(f"{fajl}: записей sha256 {len(zap)}, ожидалось 15 (ряды, тест, потери, 2026 — по три горизонта)")
print(f"строк в записке {len(stroki)}; расхождений: {len(osh) + o1}")
if osh or o1:
    print("G9 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G9 OK")
