"""П4, G10: согласованность чисел между файлами и округления.

Таблицы ITOG, GLAVA3, записки и приложения б–е уже сверены с моим счётом поячеечно (p1, p3, p4, p5, p6) — значит,
между собой они согласованы. Здесь:
 1) ITOG2/OTCHET_BLOK11.md — таблица «цель / факт», строка окна 62 мес., фразы с числами базовой;
 2) фразы с числами в ITOG.md (первая строка сверена в p1; раздел 1, оговорки раздела 9, раздел 10) — пересобираю и сравниваю дословно;
 3) README рядов — числа самопроверки;
 4) поиск «почти тех же» чисел: во всех файлах пакета ищу десятичные числа, которые близки к одному из опорных
    (девять чисел, чтение Б, янв–фев 2026, среднее девяти, D), но не являются его верным округлением и не являются
    верным округлением ни одного другого числа пакета (csv) или моего счёта. Такие — на ручной разбор.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakty as FK
import moj as M
import tabl as T

H = M.ROOT + "/docs/plany/harj"
F = {h: FK.fakty(h) for h in M.GORIZONTY}
osh = []
G = M.GORIZONTY


def bad(f, n, napisano, nado):
    osh.append((f, n, napisano, nado))
    print(f"РАСХОЖДЕНИЕ {f}:{n}: написано «{napisano}», получилось «{nado}»")


def zap(x, nd, plus=False):
    """Число с запятой и знаком «−» (как в отчёте владельцу и приложении)."""
    s = f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def est(fajl, stroki, frag):
    """Фрагмент frag (моя сборка) обязан встретиться в файле дословно; возвращает номер строки."""
    for i, s in enumerate(stroki):
        if frag in s:
            return i + 1
    bad(fajl, "—", "фрагмент не найден", frag)
    return None


def tri(fn, razd=" / "):
    return razd.join(fn(h) for h in G)


def D6(kl):
    o = [M.otkl(F[h][kl]["m17"], M.CEL_FULL[h]) for h in G] + [M.otkl(F[h]["T"], M.CEL_TEST[h]) for h in G]
    return max(abs(x) for x in o)


D25, D26 = D6("do2025"), D6("do0302")
D9 = max(abs(x) for x in [M.otkl(F[h]["sr9"]["m17"], M.CEL_FULL[h]) for h in G] + [M.otkl(F[h]["T"], M.CEL_TEST[h]) for h in G])
DB = max(abs(x) for x in [M.otkl(F[h]["B"]["m17"], M.CEL_FULL[h]) for h in G] + [M.otkl(F[h]["T"], M.CEL_TEST[h]) for h in G])

# K11.Jl15 — из файлов её пакета
K11 = {}
us = pd.read_csv(f"{M.ITOG2}/USTOJCH_SRAVNENIE.csv", comment="#")
for h in G:
    p = pd.read_parquet(f"{H}/SRAVN_K11/ryady/HARJ_K11.Jl15_POTERI_full_h{h}.parquet")
    y = pd.read_parquet(f"{H}/SRAVN_K11/ryady_2026/HARJ_K11.Jl15_Y2026_h{h}.parquet")
    K11[h] = {"full": float(p[p["v_m17"]].groupby("ticker")["loss"].mean().mean()), "jf": M.m17(y, [2026])}
K11_bez1 = float(us[(us["id"] == "K11.Jl15") & (us["фильтр"] == "без фильтра")]["F1"].iloc[0])
dmc = pd.read_csv(f"{M.ITOG2}/DM_S_K11.csv", comment="#")
dmf = dmc[dmc["окно"].str.startswith("full")].set_index(["вариант", "h"])

# ================= 1) OTCHET_BLOK11.md
fo = "ITOG2/OTCHET_BLOK11.md"
so = open(f"{M.ITOG2}/OTCHET_BLOK11.md", encoding="utf-8").read().split("\n")
S = T.Sverka()
tt = T.tablicy(f"{M.ITOG2}/OTCHET_BLOK11.md")
t = next(x for x in tt if x["shapka"] == ["число", "цель", "факт", "откл., %", "статус"])
assert len(t["stroki"]) == 9
for n, y in t["stroki"]:
    m = re.fullmatch(r"h(\d+) (full|т2019|до 02\.2026)", y[0])
    h, vid = int(m.group(1)), m.group(2)
    x = {"full": F[h]["do2025"]["m17"], "т2019": F[h]["T"], "до 02.2026": F[h]["do0302"]["m17"]}[vid]
    cel = M.CEL_TEST[h] if vid == "т2019" else M.CEL_FULL[h]
    S.chislo(fo, n, f"{y[0]} цель", y[1], cel)
    S.chislo(fo, n, f"{y[0]} факт", y[2], x)
    S.chislo(fo, n, f"{y[0]} откл.", y[3], M.otkl(x, cel))
    S.tekst(fo, n, f"{y[0]} статус", y[4], FK.status(M.otkl(x, cel)))
t = next(x for x in tt if x["shapka"] == ["окно", "h1", "h5", "h22"])
for n, y in t["stroki"]:
    if y[0].startswith("62 мес."):
        for k, h in enumerate(G, 1):
            S.chislo(fo, n, f"окно 62 мес. h{h}", y[k], F[h]["do2025"]["m17"])
o1 = S.itog("OTCHET_BLOK11.md: таблица «цель / факт» и строка окна 62 мес.")
est(fo, so, f"Наибольшее отклонение: {zap(D25, 2)} % (2017–2025) и {zap(D26, 2)} % (до 03.02.2026); в чтении чата XGBoost — {zap(DB, 2)} %; по среднему девяти годовых — {zap(D9, 2)} %.")
est(fo, so, "Соседи базовой: в ±2 % — 2 из 15, в ±3 % — 4 из 15.")
est(fo, so, "все шесть чисел в пределах ±1,5 % от целей за 2017–2025 и в пределах ±2 % за 2017 — 03.02.2026")
assert D25 <= 1.5 and 1.5 < D26 <= 2
est(fo, so, "`ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_*` (24 файла")
est(fo, so, "Базовая HAR-J — `K14.L6250.J5-6-8-10-12.W62.U125`")

# ================= 2) фразы ITOG.md
fi = "ITOG2/ITOG.md"
si = open(f"{M.ITOG2}/ITOG.md", encoding="utf-8").read().split("\n")
ob = pd.read_csv(f"{M.OUT}/moj_obuchenie_full_h1.csv")
n17 = ob[ob["Y"] == 2017]["n"]
par = 1 + 3 + 1 + len(M.LAGI)
est(fi, si, f"В якоре 2017 года у версии {n17.min()}–{n17.max()} пар на регрессию, то есть {n17.min() // par}–{n17.max() // par} на параметр")
est(fi, si, f"(D до 2025 — {D25:.2f} %, до 03.02.2026 — {D26:.2f} %, чтение Б — {DB:.2f} %)")
est(fi, si, f"Среднее девяти годовых (2017–2025) даёт D = {D9:.2f} %")
f1 = F[1]["do2025"]
bez_k_celi = M.otkl(f1["bez"], 0.48)
est(fi, si, f"с фильтром {f1['m17']:.4f}, без замен {f1['bez']:.4f} (+{bez_k_celi:.0f} % к цели 0.480); заменено строк h1: {f1['zamen']} из {f1['strok']} ({f1['dolya']:.2f} %). У K11.Jl15 — {K11[1]['full']:.4f} с фильтром и {K11_bez1:.4f} без замен.")
otn = {h: 100.0 * (F[h]["do2025"]["m17"] / K11[h]["full"] - 1.0) for h in G}
para = {h: f"{F[h]['do2025']['m17']:.4f} / {K11[h]['full']:.4f} ({zap(otn[h], 2, True)} %)" for h in G}
est(fi, si, f"h5 {para[5]}; h22 {para[22]}; на h1 — {para[1]}")


def dmtxt(v):
    return ", ".join((f"h{h}: {dmf.loc[(v, h), 'DM_HLN']:+.2f}" + f" (p {dmf.loc[(v, h), 'p']:.3f})").replace(".", ",") for h in G)


est(fi, si, f"Вариант проекта (`stat/core.py`): {dmtxt('проект')}. Вариант карточки окон (`OKNO/OKNO.md`, раздел 6): {dmtxt('карточка')}.")
est(fi, si, "М17 года у K14.W62 ниже, чем у K11.Jl15, в " + tri(lambda h: str(int(dmf.loc[("проект", h), "версия_лучше_в_годах"]))) + " из 9 годах (h1 / h5 / h22)")
dat26 = tri(lambda h: str(F[h]["god"][2026]["dat"]))
jf14 = tri(lambda h: "%.4f" % F[h]["god"][2026]["m17"])
jf11 = tri(lambda h: "%.4f" % K11[h]["jf"])
est(fi, si, f"({dat26} дат прогноза на h1 / h5 / h22 — мало): QLIKE K14.W62 {jf14} против K11.Jl15 {jf11}")
sch = json.load(open(f"{H}/CENTR/SCHET.json", encoding="utf-8"))
ploskij = json.dumps(sch, ensure_ascii=False)
print("CENTR/SCHET.json:", ploskij[:300])
for z in ("4650", "4527", "2916"):
    if z not in ploskij:
        bad(fi, "раздел 10", z, "нет в CENTR/SCHET.json")
est(fi, si, "Просмотров full нарастающим итогом — 4650 (к моменту выбора K11.Jl15 было 330); актов теста 2019 — 4527 (было 207; без новой информации по хэшам рядов — 2916)")

# ================= 3) README рядов
fr = "ITOG2/ryady/README.md"
sr = open(f"{M.ITOG2}/ryady/README.md", encoding="utf-8").read().split("\n")
sA = tri(lambda h: "h%d = %.6f" % (h, F[h]["do2025"]["m17"]), "; ")
sB = tri(lambda h: "h%d = %.6f" % (h, F[h]["B"]["m17"]), "; ")
sT = tri(lambda h: "h%d = %.6f" % (h, F[h]["T"]), "; ")
est(fr, sr, f"чтение А, 2017–2025: {sA}. Чтение Б (без строк с датой цели после 31.12.2025): {sB}. Тест 2019: {sT}.")
est(fr, sr, "Строк: " + tri(lambda h: "h%d %d (замен %d)" % (h, F[h]["do2025"]["strok"], F[h]["do2025"]["zamen"]), ", ") + ".")
est(fr, sr, "# чтение А: %.6f" % K11[22]["full"])
fr2 = "ITOG2/ryady_2026/README.md"
sr2 = open(f"{M.ITOG2}/ryady_2026/README.md", encoding="utf-8").read().split("\n")
est(fr2, sr2, tri(lambda h: "h%d = %.6f" % (h, F[h]["god"][2026]["m17"]), "; ") + ".")

# ================= 4) «почти те же» числа
opor = {}
for h in G:
    f = F[h]
    opor[f"full h{h}"], opor[f"тест 2019 h{h}"], opor[f"до 03.02.2026 h{h}"] = f["do2025"]["m17"], f["T"], f["do0302"]["m17"]
    opor[f"чтение Б h{h}"], opor[f"янв–фев 2026 h{h}"], opor[f"среднее девяти h{h}"] = f["B"]["m17"], f["god"][2026]["m17"], f["sr9"]["m17"]
opor.update({"D до 2025": D25, "D до 03.02.2026": D26, "D девяти": D9})
izv = set()
spisok = glob.glob(f"{M.ITOG2}/*.csv") + glob.glob(f"{H}/GLAVA3/*.csv") + glob.glob(f"{H}/SRAVN_K11/*.csv") + glob.glob(f"{H}/KANDIDAT2/*.csv") + glob.glob(f"{H}/CENTR/SOSEDI_*.csv") + glob.glob(f"{H}/OKNO2/*.csv") + glob.glob(f"{H}/OKNO/*.csv")
for p in spisok:
    for z in re.findall(r"(?<![\w.])-?\d+\.\d+(?:e-?\d+)?", open(p, encoding="utf-8").read()):
        izv.add(abs(float(z)))
for h in G:
    f = F[h]
    for d in [f["do2025"], f["do0302"], f["sr9"]] + list(f["god"].values()):
        izv.update(abs(float(v)) for v in d.values())
    izv.update(np.abs(f["bum"].to_numpy()).ravel().tolist())
    for k in ("t2019", "v2018", "obsh"):
        izv.update(f["test"][k].abs().tolist())
izv = np.array(sorted(izv))


def vernoe(tok, nd):
    """Есть ли среди известных чисел такое, чьим верным округлением до nd знаков является tok."""
    i = np.searchsorted(izv, tok)
    return any(abs(izv[j] - tok) <= 0.5 * 10 ** (-nd) * (1 + 1e-6) for j in (i - 1, i, i + 1) if 0 <= j < len(izv))


fajly = [f"{M.ITOG2}/ITOG.md", f"{M.ITOG2}/OTCHET_BLOK11.md", f"{M.ITOG2}/ZAPISKA_CHATAM.md", f"{M.ITOG2}/ryady/README.md", f"{M.ITOG2}/ryady_2026/README.md", f"{H}/GLAVA3/GLAVA3.md"]
fajly += [f"{H}/PRILOZHENIE/P_{b}.md" for b in ("b_bumagi", "v_goda", "g_filtr", "d_ustojchivost", "e_sravnenie")]
podozr, vsego_tok = [], 0
for p in fajly:
    for n, s in enumerate(open(p, encoding="utf-8").read().split("\n"), 1):
        for m in re.finditer(r"(?<![\w.,])(\d+[.,]\d{3,6})(?![\d])", s):
            z = m.group(1).replace(",", ".")
            tok, nd = float(z), len(z) - z.index(".") - 1
            vsego_tok += 1
            for im, v in opor.items():
                if abs(tok - v) <= 1.5 * 10 ** (-nd) and abs(tok - v) > 0.5 * 10 ** (-nd) * (1 + 1e-6) and not vernoe(tok, nd):
                    podozr.append((os.path.relpath(p, H), n, m.group(1), im, v))
print(f"поиск «почти тех же» чисел: файлов {len(fajly)}, десятичных чисел просмотрено {vsego_tok}, известных значений {len(izv)}, подозрительных {len(podozr)}")
for p, n, tok, im, v in podozr:
    print(f"  ПОДОЗРИТЕЛЬНО {p}:{n}: «{tok}» рядом с «{im}» = {v:.6f}")

print(f"расхождений: {len(osh) + o1}; подозрительных на ручной разбор: {len(podozr)}")
if osh or o1 or podozr:
    print("G10 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G10 OK")
