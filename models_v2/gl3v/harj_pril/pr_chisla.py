"""HARJ-PRIL: числа файлов приложения против источников (гейт G3). Файл на диске разбирается обратно в числа (`pr_fmt.parse`), каждая ячейка сравнивается с источником, прочитанным отдельно от сборки: csv пакетов, `SCHET.json`, `SCHET_SPRAVKA.json`, текст `ITOG2/ITOG.md`.
Допуск — полполовины последнего знака ячейки. Расхождение — замечание; пусто — ok."""
from __future__ import annotations

import json
import re

import pandas as pd

from . import pr_fmt as F, pr_src as R, pr_spravka as SP

H = R.H


def tabs(name: str) -> list:
    return F.parse((R.PRIL / name).read_text(encoding="utf-8"))


def near(cell: str, x: float, bad: list, what: str) -> None:
    nd = len(cell.split(",")[1]) if "," in cell else 0
    if abs(F.val(cell) - x) > 0.5 * 10 ** (-nd) + 1e-9:
        bad.append(f"{what}: в файле {cell}, в источнике {x}")


def pair(cell: str) -> tuple:
    a, b = cell.split(" ")
    return a, b


def a_file() -> list:
    bad, t = [], tabs("P_a_okna.md")
    m, tt, dm, ras = R.csv("OKNO2/OKNO2_M17.csv"), R.csv("OKNO2/OKNO2_T2019.csv"), R.csv("OKNO2/OKNO2_DM.csv"), R.csv("OKNO2/OKNO2_RAS.csv")
    ids = ["O2.W12", "O2.W18", "O2.W24", "O2.W36", "O2.W48", "O2.W62", "O2.RAS"]
    src = [m[m["period"] == "A"], m[m["period"] == "B"], tt, m[m["period"] == "2026"]]
    col = ["m17", "m17", "m17_test2019", "m17"]
    for k in range(4):
        for r, w in zip(t[k]["rows"], ids):
            for j, h in enumerate(H):
                s = src[k][(src[k]["okno"] == w) & (src[k]["h"] == h)].iloc[0]
                a, b = pair(r[j + 1])
                near(a, s[col[k]], bad, f"П.а.{k + 1} {w} h{h} М17")
                near(b, s["otkl_ot_bazy_pct"], bad, f"П.а.{k + 1} {w} h{h} откл.")
    for k, (per, var) in enumerate([("A", "карточка"), ("A", "проект"), ("B", "карточка"), ("B", "проект")], 4):
        for r, w in zip(t[k]["rows"], ids):
            if w == "O2.W62":
                continue
            for j, h in enumerate(H):
                s = dm[(dm["okno"] == w) & (dm["h"] == h) & (dm["period"] == per) & (dm["variant"] == var)].iloc[0]
                a, b = pair(r[j + 1])
                near(a, s["dm_hln"], bad, f"П.а.{k + 1} {w} h{h} DM")
                near(b, s["p2_holm"], bad, f"П.а.{k + 1} {w} h{h} p Холма")
    for r, y in zip(t[8]["rows"], sorted(ras["god"].unique())):
        for j, h in enumerate(H):
            s = ras[(ras["god"] == y) & (ras["h"] == h)].iloc[0]
            if r[j + 1] != f"{int(s['n_par_med_okno62'])}/{int(s['n_par_med_rasshir'])}":
                bad.append(f"П.а.9 {y} h{h}: {r[j + 1]}")
    return bad


def b_file() -> list:
    bad, t, b = [], tabs("P_b_bumagi.md"), R.csv("ITOG2/PERIOD_BUMAGI.csv")
    for tab, h in zip(t, H):
        for r in tab["rows"]:
            s = b[(b["h"] == h) & (b["бумага"] == r[0])].iloc[0]
            near(r[1], s["до_2025"], bad, f"П.б h{h} {r[0]} до 2025")
            near(r[2], s["до_03.02.2026"], bad, f"П.б h{h} {r[0]} до 03.02.2026")
    return bad


def v_file() -> list:
    bad, t, g = [], tabs("P_v_goda.md"), R.csv("ITOG2/PERIOD_GODA.csv")
    lab = {"до 2025": "до 2025 (М17)", "ср. по годам": "среднее по годам (9)", "до 03.02.26": "до 03.02.2026 (М17)", "янв–фев 26": "янв–фев 2026"}
    for tab, h in zip(t, H):
        for r in tab["rows"]:
            s = g[(g["h"] == h) & (g["строка"].astype(str) == lab.get(r[0], r[0]))].iloc[0]
            near(r[1], s["М17"], bad, f"П.в h{h} {r[0]} М17")
            near(r[2], s["пул_строк"], bad, f"П.в h{h} {r[0]} пул")
            if r[4] != str(int(s["дат"])):
                bad.append(f"П.в h{h} {r[0]} дат: {r[4]}")
    return bad


def g_file() -> list:
    bad, t, f, g = [], tabs("P_g_filtr.md"), R.csv("ITOG2/PERIOD_FILTR.csv"), R.csv("ITOG2/PERIOD_FILTR_GODA.csv")
    for r in t[0]["rows"]:
        h, per = r[0].split(" ", 1)
        per = {"до 2025": "до 2025", "янв–фев 26": "янв–фев 2026", "до 03.02.26": "до 03.02.2026"}[per]
        s = f[(f["h"] == int(h[1:])) & (f["период"] == per)].iloc[0]
        if (r[1], r[2]) != (str(int(s["прогнозов"])), str(int(s["замен"]))):
            bad.append(f"П.г.1 {r[0]}: строки/замены {r[1]}/{r[2]}")
        near(r[3], s["доля_замен_%"], bad, f"П.г.1 {r[0]} доля")
        near(r[4], s["М17_с_фильтром"], bad, f"П.г.1 {r[0]} с ф.")
        near(r[5], s["М17_без_замен_А"], bad, f"П.г.1 {r[0]} без")
    for tab, h in zip(t[1:], H):
        for r in tab["rows"]:
            y = "янв–фев 2026" if r[0] == "янв–фев 26" else r[0]
            s = g[(g["h"] == h) & (g["год"].astype(str) == y)].iloc[0]
            if (r[1], r[2]) != (str(int(s["строк"])), str(int(s["замен"]))):
                bad.append(f"П.г h{h} {y}: строки/замены")
            near(r[3], s["доля_замен_%"], bad, f"П.г h{h} {y} доля")
            near(r[4], s["М17_с_фильтром"], bad, f"П.г h{h} {y} с ф.")
            near(r[5], s["М17_без_замен_А"], bad, f"П.г h{h} {y} без")
    return bad


def d_file() -> list:
    bad, t, s = [], tabs("P_d_ustojchivost.md"), R.csv("CENTR/SOSEDI_KANDIDAT.csv")
    for r in t[0]["rows"]:
        x = s[s["nomer"] == int(r[0])].iloc[0]
        for j, h in enumerate(H):
            near(r[2 + j], x[f"otkl_full_h{h}_%"], bad, f"П.д.1 №{r[0]} F{h}")
        if (r[5], r[6]) != tuple("да" if x[c] else "нет" for c in ("v_2", "v_3")):
            bad.append(f"П.д.1 №{r[0]}: флаги")
    for r in t[1]["rows"]:
        x = s[s["nomer"] == int(r[0])].iloc[0]
        for j, h in enumerate(H):
            near(r[2 + j], x[f"otkl_test2019_h{h}_%"], bad, f"П.д.2 №{r[0]} T{h}")
    n = s[s["nomer"] > 0]
    if t[2]["rows"][0][1:] != [str(len(n)), str(int(n["poschitano"].sum())), str(int(n["v_2"].sum())), str(int(n["v_3"].sum()))]:
        bad.append("П.д.3: доли соседей базовой")
    for tab, f in ((t[3], "ITOG2/USTOJCH_DO2025.csv"), (t[4], "ITOG2/PERIOD_USTOJCH.csv")):
        u = R.csv(f)
        u = u[(u["фильтр"] == "с фильтром") & (u["вид"] == "бумага")].set_index("исключено")
        for r in tab["rows"][1:]:
            for j, c in enumerate(("F1", "F5", "F22")):
                near(r[1 + j], u.loc[r[0], c], bad, f"П.д {f} без {r[0]} {c}")
            near(r[4], u.loc[r[0], "D_%"], bad, f"П.д {f} без {r[0]} D")
    return bad


def e_file() -> list:
    bad, t, s = [], tabs("P_e_sravnenie.md"), R.csv("ITOG2/PERIOD_SRAVNENIE.csv")
    for i, r in enumerate(t[0]["rows"]):
        for j, h in enumerate(H):
            near(r[1 + j], s.iloc[i][f"F{h}_до_2025"], bad, f"П.е.1 {r[0]} F{h}")
        near(r[4], s.iloc[i]["D_до_2025_%"], bad, f"П.е.1 {r[0]} D")
    for i, r in enumerate(t[2]["rows"][:4]):
        for j, h in enumerate(H):
            near(r[1 + j], s.iloc[i][f"T{h}"], bad, f"П.е.3 {r[0]} T{h}")
    md = R.text("ITOG2/ITOG.md")
    tb = re.search(r"\| на бумагу \| (\d+) \| (\d+) \|\n\| на якорь \(17 бумаг\) \| (\d+) \| (\d+) \|\n\| на горизонт \(9 якорей\) \| (\d+) \| (\d+) \|", md)
    got = [r[1:] for r in t[3]["rows"][:2]]
    if not tb or got != [[tb.group(1), tb.group(3), tb.group(5)], [tb.group(2), tb.group(4), tb.group(6)]]:
        bad.append(f"П.е.4: параметры K14 / K11 не равны таблице ITOG2/ITOG.md: {got}")
    return bad


def zh_file() -> list:
    bad, t, sch = [], tabs("P_zh_otbor.md"), R.jsn("CENTR/SCHET.json")
    for r in t[0]["rows"][1:]:
        k = sch["krugi"][r[0].split()[0]]
        if r[2:] != [str(k["full_v_kruge"]), str(k["full_nakopl"]), str(k["t2019_v_kruge"]), str(k["t2019_nakopl"])]:
            bad.append(f"П.ж.1 круг {r[0]}: просмотры не равны SCHET.json")
    if (t[0]["rows"][0][3], t[0]["rows"][0][5]) != (str(sch["nachalo"]["full"]), str(sch["nachalo"]["t2019"])):
        bad.append("П.ж.1: начало не равно SCHET.json")
    rg = pd.read_csv(R.HARJ / "CENTR/REESTR.csv", dtype=str)
    for r in t[1]["rows"]:
        x = rg[rg["krug"] == r[0]]
        want = [x[x["kind"] == "reg"]["time"].min(), x[x["kind"] == "res"]["time"].min(), x[x["kind"] == "res"]["time"].max()]
        if r[2:5] != [w[11:] for w in want]:
            bad.append(f"П.ж.2 круг {r[0]}: время регистрации/счёта не равно REESTR.csv")
    for r in t[2]["rows"]:
        k = R.jsn(f"CENTR/K{r[0]}/KARTA.json")
        if r[1:] != [k["card_sha"][:12], k["code_sha"][:12], str(k["par"])]:
            bad.append(f"П.ж.3 круг {r[0]}: хэши не равны KARTA.json")
    return bad


def z_file() -> list:
    bad, t = [], tabs("P_z_irao.md")
    sp = json.loads(SP.FILE.read_text(encoding="utf-8"))
    src = R.csv("ITOG2/PERIOD_CHISLA.csv")
    for i, r in enumerate(t[2]["rows"]):
        kind, key = ("full", "full") if i < 3 else ("тест 2019", "t2019")
        h = H[i % 3]
        s = src[(src["число"] == kind) & (src["h"] == h)].iloc[0]
        near(r[1], s["до_2025"], bad, f"П.з.3 {r[0]} с исключением (ITOG2)")
        near(r[2], sp["без_исключения"][key][str(h)], bad, f"П.з.3 {r[0]} без исключения (SCHET_SPRAVKA)")
    return bad + SP.check()


CHECKS = (("P_a_okna.md", a_file), ("P_b_bumagi.md", b_file), ("P_v_goda.md", v_file), ("P_g_filtr.md", g_file), ("P_d_ustojchivost.md", d_file), ("P_e_sravnenie.md", e_file), ("P_zh_otbor.md", zh_file), ("P_z_irao.md", z_file))


def run() -> tuple:
    out, ok = [], True
    for name, fn in CHECKS:
        bad = fn()
        ok &= not bad
        out.append(f"{name}: {'ok' if not bad else 'ОШИБКА'}" + "".join(f"\n  {x}" for x in bad[:10]))
    return ok, out
