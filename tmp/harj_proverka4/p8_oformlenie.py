"""П4, G11: оформление приложения б–е (P_b_bumagi, P_v_goda, P_g_filtr, P_d_ustojchivost, P_e_sravnenie).

 - ни одна строка таблиц не шире 60 знаков;
 - у каждой таблицы подпись «Таблица П.<буква>.<n>» (номера подряд) и ровно одна строка «Вывод:» сразу после таблицы;
 - фраза вывода следует из таблицы: для б, в, г фраза пересобирается из моего счёта и сравнивается дословно;
   для д, е каждое число фразы ищется в ячейках той же таблицы, проценты вида «k из n (p %)» пересчитываются;
 - текста для диссертации нет: печатаются все строки файла вне таблиц, подписей и выводов (на ручной просмотр).
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakty as FK
import moj as M
import tabl as T

H = M.ROOT + "/docs/plany/harj/PRILOZHENIE"
F = {h: FK.fakty(h) for h in M.GORIZONTY}
osh = []


def bad(f, n, s):
    osh.append((f, n, s))
    print(f"РАСХОЖДЕНИЕ {f}:{n}: {s}")


def z(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def moi_vyvody(bukva):
    """Фразы вывода, собранные из моего счёта (для б, в, г)."""
    o = []
    if bukva == "б":
        for h in M.GORIZONTY:
            s = F[h]["bum"]["do2025"]
            o.append(f"Вывод: На h{h} наименьший QLIKE за 2017–2025 у {s.idxmin()} ({z(s.min(), 4)}), наибольший у {s.idxmax()} ({z(s.max(), 4)}); М17 — {z(F[h]['do2025']['m17'], 4)} против {z(F[h]['do0302']['m17'], 4)} до 03.02.2026.")
    if bukva == "в":
        for h in M.GORIZONTY:
            g = {y: F[h]["god"][y]["m17"] for y in range(2017, 2026)}
            mx, mn = max(g, key=g.get), min(g, key=g.get)
            j = F[h]["god"][2026]
            o.append(f"Вывод: На h{h} наибольший QLIKE по бумагам в {mx} году ({z(g[mx], 4)}), наименьший в {mn} ({z(g[mn], 4)}); январь–февраль 2026 — {z(j['m17'], 4)} на {j['dat']} датах.")
    if bukva == "г":
        d = {h: F[h]["do2025"] for h in M.GORIZONTY}
        o.append(f"Вывод: Доля замен за 2017–2025 — {z(d[1]['dolya'], 4)} % на h1, {z(d[5]['dolya'], 4)} % на h5, {z(d[22]['dolya'], 4)} % на h22; без замен QLIKE на h1 равен {z(d[1]['bez'], 4)} против {z(d[1]['m17'], 4)} с фильтром.")
        for h in M.GORIZONTY:
            g = {y: F[h]["god"][y] for y in range(2017, 2026)}
            mx = max(g, key=lambda y: g[y]["zamen"])
            assert sum(g[y]["zamen"] == g[mx]["zamen"] for y in g) == 1
            o.append(f"Вывод: На h{h} больше всего замен в {mx} году ({g[mx]['zamen']} из {g[mx]['strok']} строк, {z(g[mx]['dolya'], 4)} %), в {sum(g[y]['zamen'] == 0 for y in g)} из 9 лет замен нет.")
    return o


vsego_tabl = 0
for imya, bukva in (("P_b_bumagi", "б"), ("P_v_goda", "в"), ("P_g_filtr", "г"), ("P_d_ustojchivost", "д"), ("P_e_sravnenie", "е")):
    fajl = f"PRILOZHENIE/{imya}.md"
    stroki = open(f"{H}/{imya}.md", encoding="utf-8").read().split("\n")
    tt = T.tablicy(f"{H}/{imya}.md")
    vsego_tabl += len(tt)
    shir = max(max(t["shirina"]) for t in tt)
    moi = moi_vyvody(bukva)
    v_tabl, zan = 0, set()
    for k, t in enumerate(tt, 1):
        if max(t["shirina"]) > 60:
            bad(fajl, t["stroka"], f"таблица шире 60 знаков: {max(t['shirina'])}")
        for i in range(t["stroka"], t["stroka"] + len(t["stroki"]) + 2):
            zan.add(i)
        # подпись
        np_, podp = t["pered"][-1] if t["pered"] else (0, "")
        zan.add(np_)
        if not re.fullmatch(rf"\*\*Таблица П\.{bukva}\.{k}\. [^*]+\*\*", podp):
            bad(fajl, t["stroka"], f"нет подписи «Таблица П.{bukva}.{k}» перед таблицей: «{podp[:80]}»")
        # вывод
        vyv = [(n, s) for n, s in t["posle"] if s.startswith("Вывод:")]
        if len(vyv) != 1 or t["posle"][0][0] != vyv[0][0]:
            bad(fajl, t["stroka"], f"строк «Вывод:» после таблицы {len(vyv)} (нужна одна, сразу после таблицы)")
            continue
        nv, sv = vyv[0]
        zan.add(nv)
        v_tabl += 1
        if len(re.findall(r"[.!?]\s+[А-ЯA-Z]", sv[len("Вывод: "):])) > 0:
            bad(fajl, nv, f"вывод — больше одной фразы: «{sv}»")
        if moi:
            if sv != moi[k - 1]:
                bad(fajl, nv, f"фраза вывода написана «{sv}», из моего счёта получилось «{moi[k - 1]}»")
        else:
            yach = {c.replace("−", "-").replace("+", "") for _, y in t["stroki"] for c in y}
            for m in re.finditer(r"(?<![\w.,])[−-]?\d+(?:,\d+)?", sv[len("Вывод: "):]):
                tok = m.group(0).replace("−", "-")
                pered = sv[len("Вывод: "):][:m.start()]
                if tok in yach or tok.lstrip("-") in {c.lstrip("-") for c in yach}:
                    continue
                print(f"  {fajl}:{nv}: число вывода «{tok}» не напечатано в ячейках таблицы — ручной разбор (контекст: «…{pered[-28:]}{m.group(0)}»)")
            for m in re.finditer(r"(\d+) из (\d+) \((\d+,\d) %\)", sv):
                if z(100.0 * int(m.group(1)) / int(m.group(2)), 1) != m.group(3):
                    bad(fajl, nv, f"процент «{m.group(0)}» посчитан неверно")
    n_vyv = sum(s.startswith("Вывод:") for s in stroki)
    if n_vyv != len(tt) or v_tabl != len(tt):
        bad(fajl, "—", f"таблиц {len(tt)}, строк «Вывод:» {n_vyv}")
    if not any("текста для диссертации нет" in s for s in stroki):
        bad(fajl, "—", "нет пометки «текста для диссертации нет»")
    prochie = [(i + 1, s) for i, s in enumerate(stroki) if s.strip() and (i + 1) not in zan]
    print(f"{fajl}: таблиц {len(tt)}, подписей {len(tt) - sum(1 for o in osh if o[0] == fajl and 'подписи' in o[2])}, выводов {n_vyv}, наибольшая ширина строки таблицы {shir}; строк вне таблиц, подписей и выводов: {len(prochie)}")
    for n, s in prochie:
        print(f"    {n}: {s[:150]}{'…' if len(s) > 150 else ''}")
print(f"таблиц всего {vsego_tabl}; расхождений: {len(osh)}")
if osh:
    print("G11 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G11 OK (числовые проверки); ручной разбор — в отчёте")
