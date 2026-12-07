"""П4, G2: мой счёт по 17 бумагам и по годам против ITOG2/ITOG.md (разделы до фильтра), GLAVA3/GLAVA3.md, P_b_bumagi.md, P_v_goda.md.

Каждая числовая ячейка таблиц сверяется с моим значением (правило — tabl.Sverka.chislo: напечатанное есть верное округление).
Мои значения — из моих рядов (главный скрипт), не из csv пакета. Цели по годам берутся из ITOG2/GODA.csv (это вход, не счёт).
Столбцы GLAVA3 «оригинал» и «пред. версия» — внешние числа: проверяется только арифметика процентов от них.
Запуск с аргументом «мутация» портит моё число full h1 на 0,1 % — проверка, что сверка ловит расхождение (код возврата 1).
"""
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
if len(sys.argv) > 1 and sys.argv[1] == "мутация":
    F[1]["do2025"]["m17"] *= 1.001
    print("МУТАЦИЯ: моё число full h1 умножено на 1,001 — сверка обязана упасть")
cg = pd.read_csv(f"{M.ITOG2}/GODA.csv", comment="#")
CEL_G = {(int(r["h"]), int(r["год"])): float(r["цель_табл_3_2"]) for _, r in cg.iterrows() if str(r["год"]).isdigit()}
S = T.Sverka()
HH = {"h1": 1, "h5": 5, "h22": 22}
ORIG = {}


def stroka_goda(h, metka):
    """Мои числа строки таблицы «по годам» по её метке; None — такой строки нет."""
    f = F[h]
    m = metka.replace("**", "")
    if re.fullmatch(r"20\d\d", m):
        g = int(m)
        return dict(f["god"][g], cel=CEL_G[(h, g)], vid="god", g=g)
    if m.startswith("янв–фев"):
        return dict(f["god"][2026], cel=None, vid="jf")
    if m.startswith("до 2025"):
        return dict(f["do2025"], cel=M.CEL_FULL[h], vid="do2025")
    if m.startswith("среднее") or m.startswith("ср. по годам"):
        d = dict(f["do2025"])
        d.update(m17=f["sr9"]["m17"], pul=f["sr9"]["pul"], cel=M.CEL_FULL[h], vid="sr9")
        return d
    if m.startswith("до 03.02"):
        return dict(f["do0302"], cel=None, vid="do0302")
    return None


def bumagi(fajl, t, h, karta):
    """Таблица «бумага × столбцы»: karta — {имя столбца: столбец F[h]['bum'] или функция строки}."""
    pb = F[h]["bum"]
    for n, y in t["stroki"]:
        b = y[0]
        for k, c in enumerate(t["shapka"][1:], 1):
            if c not in karta:
                raise SystemExit(f"{fajl}:{t['stroka']}: неизвестный столбец «{c}»")
            v = karta[c]
            if b in pb.index:
                moe = float(pb.loc[b, v]) if isinstance(v, str) else v(pb.loc[b])
            elif b == "М17":
                moe = float(pb[v].mean()) if isinstance(v, str) else v(pb.mean())
            else:
                raise SystemExit(f"{fajl}:{n}: неизвестная строка «{b}»")
            S.chislo(fajl, n, f"h{h} {b} {c}", y[k], moe)


# ================= ITOG.md
fajl = "ITOG2/ITOG.md"
put = f"{M.ITOG2}/ITOG.md"
txt = open(put, encoding="utf-8").read().split("\n")
konec = next(i + 1 for i, s in enumerate(txt) if s.startswith("## 5. "))
n_cf = 0
for t in T.tablicy(put):
    if t["stroka"] >= konec:
        continue
    sh = t["shapka"]
    if sh[0] in HH:
        h = HH[sh[0]]
        if sh[1] == "до 2025":
            bumagi(fajl, t, h, {"до 2025": "do2025", "по годам": "po_godam", "до 03.02.26": "do0302", "янв–фев 26": "jf"})
        elif sh[1] == "2019 отд.":
            te = F[h]["test"]
            for n, y in t["stroki"]:
                for k, kl in ((1, "t2019"), (2, "v2018"), (3, "obsh")):
                    S.chislo(fajl, n, f"h{h} {y[0]} {sh[k]}", y[k], float(te[kl][y[0]]))
        else:
            karta = {"М17": "m17", "пул": "pul", "цель": "cel", "дат": "dat", "строк": "strok", "замен": "zamen", "замен, %": "dolya"}
            for n, y in t["stroki"]:
                r = stroka_goda(h, y[0])
                for k, c in enumerate(sh[1:], 1):
                    S.chislo(fajl, n, f"h{h} {y[0]} {c}", y[k], r[karta[c]])
    elif sh[0] == "h":
        for n, y in t["stroki"]:
            h = int(y[0])
            f = F[h]
            for k, c in enumerate(sh[1:], 1):
                if c == "цель":
                    S.chislo(fajl, n, f"h{h} {c}", y[k], M.CEL_TEST[h])
                elif c == "2019 отд.":
                    S.chislo(fajl, n, f"h{h} {c}", y[k], f["T"])
                elif c == "откл., %":
                    S.chislo(fajl, n, f"h{h} {c}", y[k], M.otkl(f["T"], M.CEL_TEST[h]))
                elif c == "статус":
                    S.tekst(fajl, n, f"h{h} {c}", y[k], FK.status(M.otkl(f["T"], M.CEL_TEST[h])))
                elif c == "2018 вал.":
                    S.chislo(fajl, n, f"h{h} {c}", y[k], f["V"])
                elif c == "2019 общ.":
                    S.chislo(fajl, n, f"h{h} {c}", y[k], f["O"])
                elif c == "общ., %":
                    S.chislo(fajl, n, f"h{h} {c}", y[k], 100.0 * (f["T"] / f["O"] - 1.0))
                else:
                    raise SystemExit(f"{fajl}:{t['stroka']}: столбец «{c}»")
    elif sh[0] == "число":
        if sh[1:] == ["цель", "факт", "откл., %", "статус"]:
            n_cf += 1
        for n, y in t["stroki"]:
            m = re.fullmatch(r"h(\d+) (full|т2019)", y[0])
            h, test = int(m.group(1)), m.group(2) == "т2019"
            f = F[h]
            cel = M.CEL_TEST[h] if test else M.CEL_FULL[h]
            do25 = f["T"] if test else f["do2025"]["m17"]
            do26 = f["T"] if test else f["do0302"]["m17"]
            sr9 = f["T"] if test else f["sr9"]["m17"]
            chtB = f["T"] if test else f["B"]["m17"]
            if sh[1:] == ["цель", "факт", "откл., %", "статус"]:
                x = do25 if n_cf == 1 else do26
                moe = [cel, x, M.otkl(x, cel), FK.status(M.otkl(x, cel))]
            elif sh[1:] == ["до 2025", "откл., %", "до 03.02.2026", "откл. %"]:
                moe = [do25, M.otkl(do25, cel), do26, M.otkl(do26, cel)]
            elif sh[1:] == ["по бумагам", "по годам (9)", "откл. по годам, %"]:
                moe = [do25, sr9, M.otkl(sr9, cel)]
            elif sh[1:] == ["А", "Б", "Б − А", "строк Б снимает"]:
                moe = [do25, chtB, chtB - do25, 0 if test else f["B"]["snyato"]]
            elif sh[1:] == ["цель", "чтение Б", "откл., %"]:
                moe = [cel, chtB, M.otkl(chtB, cel)]
            else:
                raise SystemExit(f"{fajl}:{t['stroka']}: шапка {sh}")
            for k, v in enumerate(moe, 1):
                if isinstance(v, str):
                    S.tekst(fajl, n, f"{y[0]} {sh[k]}", y[k], v)
                else:
                    S.chislo(fajl, n, f"{y[0]} {sh[k]}", y[k], v)
    elif sh[0] == "параметров":
        par = 1 + 3 + 1 + len(M.LAGI)
        for (n, y), v in zip(t["stroki"], (par, par * 17, par * 17 * 9)):
            S.chislo(fajl, n, f"параметров {y[0]}", y[1], v)
    else:
        raise SystemExit(f"{fajl}:{t['stroka']}: неизвестная таблица {sh}")

# строки текста ITOG: первая строка, D, лучшие и худшие, худшие теста
Dv = {}
for im, kl in (("do2025", "do2025"), ("do0302", "do0302")):
    o = [M.otkl(F[h][kl]["m17"], M.CEL_FULL[h]) for h in M.GORIZONTY] + [M.otkl(F[h]["T"], M.CEL_TEST[h]) for h in M.GORIZONTY]
    Dv[im] = (max(abs(x) for x in o), o)
o9 = [M.otkl(F[h]["sr9"]["m17"], M.CEL_FULL[h]) for h in M.GORIZONTY] + Dv["do2025"][1][3:]
oB = [M.otkl(F[h]["B"]["m17"], M.CEL_FULL[h]) for h in M.GORIZONTY] + Dv["do2025"][1][3:]
D9, DB = max(abs(x) for x in o9), max(abs(x) for x in oB)
print(f"D, %: до 2025 {Dv['do2025'][0]:.6f}; до 03.02.2026 {Dv['do0302'][0]:.6f}; среднее девяти годовых {D9:.6f}; чтение Б {DB:.6f}")
perv = txt[0]
m = re.search(r"отклонения от целей \(full ×3; тест ×3\), %: ([-+\d. ]+); D = ([\d.]+) %", perv)
for k, (z, v) in enumerate(zip(m.group(1).split(), Dv["do2025"][1])):
    S.chislo(fajl, 1, f"отклонение {k + 1}", z, v)
S.chislo(fajl, 1, "D до 2025", m.group(2), Dv["do2025"][0])
m = re.search(r"чат XGBoost\) D = ([\d.]+) %.*?отклонения full, %: ([-+\d. ]+), D = ([\d.]+) %.*?годовых D = ([\d.]+) %", perv)
S.chislo(fajl, 1, "D чтение Б", m.group(1), DB)
for k, (z, v) in enumerate(zip(m.group(2).split(), Dv["do0302"][1][:3])):
    S.chislo(fajl, 1, f"отклонение до 03.02.2026 {k + 1}", z, v)
S.chislo(fajl, 1, "D до 03.02.2026", m.group(3), Dv["do0302"][0])
S.chislo(fajl, 1, "D среднее девяти", m.group(4), D9)
nd = next(i + 1 for i, s in enumerate(txt) if s.startswith("D и планки:"))
m = re.search(r"до 2025 — ([\d.]+) % \(планка (\d)\); до 03.02.2026 — ([\d.]+) % \(планка (\d)\); среднее девяти годовых — ([\d.]+) % \(планки нет\); чтение Б[^—]*— ([\d.]+) % \(планка (\d)\)", txt[nd - 1])
planka = lambda d: 2 if d <= 1 else 1 if d <= 1.5 else 0 if d <= 2 else None
for z, v, im in ((m.group(1), Dv["do2025"][0], "D до 2025"), (m.group(3), Dv["do0302"][0], "D до 03.02.2026"), (m.group(5), D9, "D девяти"), (m.group(6), DB, "D чтение Б")):
    S.chislo(fajl, nd, im, z, v)
for z, v, im in ((m.group(2), planka(Dv["do2025"][0]), "планка до 2025"), (m.group(4), planka(Dv["do0302"][0]), "планка до 03.02.2026"), (m.group(7), planka(DB), "планка Б")):
    S.tekst(fajl, nd, im, z, str(v))
assert planka(D9) is None
nl = next(i + 1 for i, s in enumerate(txt) if s.startswith("Лучшие и худшие по full до 2025:"))
moe = "; ".join(f"h{h}: лучшие {', '.join(F[h]['bum']['do2025'].nsmallest(3).index)}, худшие {', '.join(F[h]['bum']['do2025'].nlargest(3).index)}" for h in M.GORIZONTY)
S.tekst(fajl, nl, "лучшие и худшие", txt[nl - 1], f"Лучшие и худшие по full до 2025: {moe}.")
nh = next(i + 1 for i, s in enumerate(txt) if s.startswith("Худшие бумаги теста 2019"))
moe = "; ".join(f"h{h}: " + ", ".join(f"{b} {v:.3f}" for b, v in F[h]["test"]["t2019"].nlargest(3).items()) for h in M.GORIZONTY)
S.tekst(fajl, nh, "худшие теста 2019", txt[nh - 1], f"Худшие бумаги теста 2019 (отдельный прогон): {moe}.")
n2 = next(i + 1 for i, s in enumerate(txt) if s.startswith("2019 год в общем ряду full"))
moe = "; ".join(f"h{h}: по бумагам {F[h]['god'][2019]['m17']:.4f}, пул года {F[h]['god'][2019]['pul']:.4f} (цель {CEL_G[(h, 2019)]:.3f})" for h in M.GORIZONTY)
S.tekst(fajl, n2, "2019 в общем ряду", txt[n2 - 1].split("): ", 1)[1], moe + ".")
print(f"строк 2019 (rv > 0) теста: {[F[h]['test']['strok2019'] for h in M.GORIZONTY]}; валидации 2018: {[F[h]['test']['strok2018'] for h in M.GORIZONTY]}")
o1 = S.itog("ITOG.md (разделы до фильтра)")

# ================= GLAVA3.md
S = T.Sverka()
fajl = "GLAVA3/GLAVA3.md"
nomer = 0
for t in T.tablicy(f"{H}/GLAVA3/GLAVA3.md"):
    sh = t["shapka"]
    if sh[0] in HH:
        h = HH[sh[0]]
        f = F[h]
        for n, y in t["stroki"]:
            r = stroka_goda(h, y[0])
            vid = r["vid"]
            st = dict(zip(sh, y))
            if "оригинал" in st:
                og = T.chislo(st["оригинал"])
                ORIG[(h, y[0])] = None if og is None else og[0]
            for k, c in enumerate(sh[1:], 1):
                ch = f"h{h} {y[0]} {c}"
                if c == "М17" or c == "текущее":
                    S.chislo(fajl, n, ch, y[k], r["m17"])
                elif c == "пул":
                    S.chislo(fajl, n, ch, y[k], None if vid == "do2025" else r["pul"])
                elif c == "строк":
                    S.chislo(fajl, n, ch, y[k], r["strok_rv"])
                elif c == "цель":
                    S.chislo(fajl, n, ch, y[k], r["cel"])
                elif c == "откл. М17, %":
                    S.chislo(fajl, n, ch, y[k], None if r["cel"] is None else M.otkl(r["m17"], r["cel"]))
                elif c == "откл. пул, %":
                    S.chislo(fajl, n, ch, y[k], None if r["cel"] is None or vid == "do2025" else M.otkl(r["pul"], r["cel"]))
                elif c == "дат":
                    S.chislo(fajl, n, ch, y[k], r["dat"])
                elif c == "строк ряда":
                    S.chislo(fajl, n, ch, y[k], r["strok"])
                elif c == "замен":
                    S.chislo(fajl, n, ch, y[k], r["zamen"])
                elif c == "замен, %":
                    S.chislo(fajl, n, ch, y[k], r["dolya"])
                elif c in ("оригинал", "пред. версия"):
                    pass  # внешние числа, проверяется арифметика от них
                elif c == "к ориг. М17, %":
                    og = ORIG[(h, y[0])]
                    S.chislo(fajl, n, ch, y[k], None if og is None else 100.0 * (r["m17"] / og - 1.0))
                elif c == "к ориг. пул, %":
                    og = ORIG[(h, y[0])]
                    S.chislo(fajl, n, ch, y[k], None if og is None or vid == "do2025" else 100.0 * (r["pul"] / og - 1.0))
                elif c == "к пред., %":
                    pv = T.chislo(st["пред. версия"])
                    S.chislo(fajl, n, ch, y[k], None if pv is None else 100.0 * (r["m17"] / pv[0] - 1.0))
                elif c == "вклад года":
                    S.chislo(fajl, n, ch, y[k], f["vklad"][r["g"]] if vid == "god" else r["m17"] if vid == "do2025" else None)
                elif c == "доля вклада, %":
                    S.chislo(fajl, n, ch, y[k], 100.0 * f["vklad"][r["g"]] / f["do2025"]["m17"] if vid == "god" else 100.0 if vid == "do2025" else None)
                elif c == "вклад в откл.":
                    S.chislo(fajl, n, ch, y[k], f["vklad"][r["g"]] - f["ves"][r["g"]] * M.CEL_FULL[h] if vid == "god" else r["m17"] - M.CEL_FULL[h] if vid == "do2025" else None)
                else:
                    raise SystemExit(f"{fajl}:{t['stroka']}: столбец «{c}»")
    elif sh[0] == "таблица":
        for n, y in t["stroki"]:
            for k, h in enumerate(M.GORIZONTY, 2):
                S.chislo(fajl, n, f"табл. {y[0]} h{h}", y[k], F[h]["T"])
    elif sh[0] == "№":
        nomer += 1
        for n, y in t["stroki"]:
            for k, h in enumerate(M.GORIZONTY, 1):
                f, i = F[h], int(y[0])
                if nomer == 1:
                    moe = {1: f["test"]["strok2019"], 2: f["V"], 3: f["test"]["strok2018"], 4: f["O"], 6: M.CEL_TEST[h], 7: M.otkl(f["T"], M.CEL_TEST[h])}
                    og = {1: 0.305, 5: 0.424, 22: 0.467}[h]
                    moe[5], moe[8] = og, 100.0 * (f["T"] / og - 1.0)
                elif nomer == 2:
                    moe = {1: f["do2025"]["m17"], 2: f["sr9"]["pul"], 4: M.CEL_FULL[h], 5: M.otkl(f["do2025"]["m17"], M.CEL_FULL[h]), 6: M.otkl(f["sr9"]["pul"], M.CEL_FULL[h]),
                           7: f["do2025"]["strok_rv"], 8: f["do0302"]["m17"], 9: M.otkl(f["do0302"]["m17"], M.CEL_FULL[h]), 10: f["sr9"]["m17"], 11: f["do0302"]["strok_rv"]}
                else:
                    moe = {9: f["do2025"]["m17"], 10: f["sr9"]["pul"], 11: f["do2025"]["rmse"], 12: f["do2025"]["mae"], 13: f["do2025"]["strok_rv"],
                           19: f["do0302"]["m17"], 20: f["do0302"]["rmse"], 21: f["do0302"]["mae"], 22: f["do0302"]["strok_rv"]}
                if i in moe:
                    S.chislo(fajl, n, f"раздел {nomer + 2}, строка {i}, h{h}", y[k], moe[i])
    else:
        raise SystemExit(f"{fajl}:{t['stroka']}: неизвестная таблица {sh}")
print("GLAVA3: не сверялись (внешние источники, не мой счёт): столбцы «оригинал», «пред. версия»; раздел 4 строка 3; раздел 5 строки 1–8 (общие ключи семи моделей) и 14–18")
o2 = S.itog("GLAVA3.md")

# ================= P_b, P_v
S = T.Sverka()
fajl = "PRILOZHENIE/P_b_bumagi.md"
tt = T.tablicy(f"{H}/{fajl}")
assert len(tt) == 3
for t, h in zip(tt, M.GORIZONTY):
    assert f"горизонт h{h}," in t["pered"][-1][1], t["pered"][-1]
    bumagi(fajl, t, h, {"2017–2025": "do2025", "до 03.02.26": "do0302", "разн., %": lambda r: 100.0 * (r["do0302"] / r["do2025"] - 1.0)})
fajl = "PRILOZHENIE/P_v_goda.md"
tt = T.tablicy(f"{H}/{fajl}")
assert len(tt) == 3
karta = {"М17": "m17", "пул": "pul", "цель": "cel", "дат": "dat"}
for t, h in zip(tt, M.GORIZONTY):
    assert f"горизонт h{h}," in t["pered"][-1][1], t["pered"][-1]
    for n, y in t["stroki"]:
        r = stroka_goda(h, y[0])
        for k, c in enumerate(t["shapka"][1:], 1):
            S.chislo(fajl, n, f"h{h} {y[0]} {c}", y[k], r[karta[c]])
o3 = S.itog("P_b_bumagi.md и P_v_goda.md")

print(f"расхождений всего: {o1 + o2 + o3}")
if o1 + o2 + o3:
    print("G2 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G2 OK")
