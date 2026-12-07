"""П5, G2 (приложение а и раздел 3 отчёта владельцу), G8 (приложение з), G12 (подписи, одна фраза вывода, ширина, счётные утверждения выводов).
Источник чисел — csv и json пакета; дефектный день IRAO — исходная панель (чтение до 03.02.2026). Запуск из корня копии: python3 tmp/harj_proverka5/sverka_pril.py"""
import json
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "tmp/harj_proverka5")
sys.path.insert(0, "tmp/harj_proverka3")
import plib as L  # noqa: E402
import sverka_tablic as S  # noqa: E402

H3, IDS, M, T, DM, f, s, chk, bad = (1, 5, 22), S.IDS, S.M, S.T, S.DM, S.f, S.s, S.chk, S.bad
PR = f"{S.H}/PRILOZHENIE"


def pz0(x, n):
    return f(0.0, n) if round(x, n) == 0 else s(x, n)


def blocks(path):
    """Таблицы приложения: подпись, строки, выводы (строки «Вывод:» между этой таблицей и следующей подписью)."""
    lines = open(path, encoding="utf-8").read().split("\n")
    tabs = S.tables(path)
    caps = [i for i, x in enumerate(lines, 1) if x.startswith("**Таблица ")]
    for t in tabs:
        prev = [c for c in caps if c < t["line"]]
        nxt = [c for c in caps if c > t["line"]]
        t["cap"] = lines[prev[-1] - 1] if prev else ""
        end = nxt[0] if nxt else len(lines) + 1
        t["concl"] = [(i, lines[i - 1]) for i in range(t["line"], end) if lines[i - 1].startswith("Вывод:")]
    return tabs, caps


def forma(path, letter):
    tabs, caps = blocks(path)
    if len(caps) != len(tabs):
        bad.append(f"{path}: подписей {len(caps)}, таблиц {len(tabs)}")
    for k, t in enumerate(tabs, 1):
        if not t["cap"].startswith(f"**Таблица П.{letter}.{k}. "):
            bad.append(f"{path}:{t['line']}: подпись не «Таблица П.{letter}.{k}»: {t['cap'][:40]}")
        if len(t["concl"]) != 1:
            bad.append(f"{path}:{t['line']}: строк «Вывод:» {len(t['concl'])}, нужна одна")
        for _, c in t["concl"]:
            body = c[len("Вывод:"):].strip()
            if not body.endswith(".") or re.search(r"[.!?] +[А-ЯA-Z]", body[:-1]):
                bad.append(f"{path}:{t['line']}: вывод не одна фраза: {body[:60]}")
        if t["width"] > 60:
            bad.append(f"{path}:{t['line']}: таблица шире 60 знаков ({t['width']})")
    return tabs


# ---------- приложение (а) ----------
PA = f"{PR}/P_a_okna.md"
ta = forma(PA, "а")
assert len(ta) == 9, len(ta)
val = {1: lambda w, h: (M.loc[(w, h, "A"), "m17"], M.loc[(w, h, "A"), "otkl_ot_bazy_pct"]), 2: lambda w, h: (M.loc[(w, h, "B"), "m17"], M.loc[(w, h, "B"), "otkl_ot_bazy_pct"]),
       3: lambda w, h: (T.loc[(w, h), "m17_test2019"], T.loc[(w, h), "otkl_ot_bazy_pct"]), 4: lambda w, h: (M.loc[(w, h, "2026"), "m17"], M.loc[(w, h, "2026"), "otkl_ot_bazy_pct"])}
NM = {"O2.W12": "1 год", "O2.W18": "1,5 года", "O2.W24": "2 года", "O2.W36": "3 года", "O2.W48": "4 года", "O2.W62": "62 мес.", "O2.RAS": "расшир."}
for k in (1, 2, 3, 4):
    t = ta[k - 1]
    for line, r in t["rows"]:
        for h, cell in zip(H3, r[1:4]):
            a, b = val[k](S.LAB[r[0]], h)
            chk(PA, line, cell, f"{f(a, 4)} {pz0(b, 1)}", f"П.а.{k} {r[0]} h{h}")
    best = ", ".join(f"h{h} — {NM[min(IDS, key=lambda w: val[k](w, h)[0])]}" for h in H3)
    worse = sum(val[k](w, h)[0] > val[k]("O2.W62", h)[0] for w in IDS[:3] for h in H3)
    c = t["concl"][0]
    chk(PA, c[0], f"наименьший QLIKE у окна ({best}); короткие окна (1; 1,5; 2 года) хуже базовой в {worse} из 9 пар окно × горизонт." in c[1], True, f"вывод П.а.{k}: «{best}; хуже в {worse} из 9»")
    if k == 4:
        nd = " / ".join(str(int(M.loc[("O2.W62", h, "2026"), "n_dat"])) for h in H3)
        chk(PA, c[0], f"({nd} дат)" in c[1], True, f"вывод П.а.4: число дат {nd}")
for k, (var, per) in zip((5, 6, 7, 8), (("карточка", "A"), ("проект", "A"), ("карточка", "B"), ("проект", "B"))):
    t = ta[k - 1]
    chk(PA, t["line"], (f"«{var}»" in t["cap"], ("03.02.2026" in t["cap"]) == (per == "B")), (True, True), f"подпись П.а.{k}: вариант и период")
    cnt = {"хуже": 0, "лучше": 0, "нет": 0}
    for line, r in t["rows"]:
        w = S.LAB[r[0]]
        for h, cell in zip(H3, r[1:4]):
            if w == "O2.W62":
                chk(PA, line, cell, "—", f"П.а.{k} базовая")
                continue
            x = DM.loc[(w, h, per, var)]
            chk(PA, line, cell, f"{s(x['dm_hln'], 2)} {f(x['p2_holm'], 4)}", f"П.а.{k} {r[0]} h{h}")
            cnt["нет" if not x["p2_holm"] < 0.05 else ("лучше" if x["dm_hln"] > 0 else "хуже")] += 1
    c = t["concl"][0]
    chk(PA, c[0], c[1], f"Вывод: При p Холма ниже 0,05 окно хуже базовой в {cnt['хуже']} из 18 пар окно × горизонт, лучше — в {cnt['лучше']}, различия нет — в {cnt['нет']}.", f"вывод П.а.{k}")
t = ta[8]
diff = []
for line, r in t["rows"]:
    y = 2026 if "26" in r[0] and not r[0].isdigit() else int(r[0])
    for h, cell in zip(H3, r[1:4]):
        g = S.ras[(S.ras["god"] == y) & (S.ras["h"] == h)].iloc[0]
        chk(PA, line, cell, f"{g['n_par_med_okno62']:.0f}/{g['n_par_med_rasshir']:.0f}", f"П.а.9 {y} h{h}")
    eqv = bool(S.ras[S.ras["god"] == y]["ryady_ravny"].all())
    chk(PA, line, r[4], "да" if eqv else "нет", f"П.а.9 равны {y}")
    diff += [] if eqv else [y]
chk(PA, t["concl"][0][0], (diff, "в годы 2021–2026" in t["concl"][0][1], "совпадает в 2017–2020" in t["concl"][0][1]), ([2021, 2022, 2023, 2024, 2025, 2026], True, True), "вывод П.а.9: годы")
n_a = S.n_cells[0]
print(f"P_a_okna.md: таблиц {len(ta)}, сверено ячеек и утверждений {n_a}, расхождений {len(bad)}")

# ---------- раздел 3 отчёта владельцу ----------
PO = f"{S.H}/ITOG2/OTCHET_BLOK11.md"
to = [t for t in S.tables(PO) if t["sec"] == "3"]
assert len(to) == 3, len(to)
for line, r in to[0]["rows"]:
    for h, cell in zip(H3, r[1:4]):
        chk(PO, line, cell, f(M.loc[(S.LAB[r[0]], h, "A"), "m17"], 4), f"отчёт, М17 {r[0]} h{h}")
for line, r in to[1]["rows"]:
    for h, cell in zip(H3, r[1:4]):
        chk(PO, line, cell, s(M.loc[(S.LAB[r[0]], h, "A"), "otkl_ot_bazy_pct"], 1), f"отчёт, к базовой {r[0]} h{h}")


def p3(x):  # формат отчёта: три знака, от 0,1 — два
    return f(x, 2) if round(x, 3) >= 0.1 else f(x, 3)


for line, r in to[2]["rows"]:
    for h, cell in zip(H3, r[1:4]):
        w = S.LAB[r[0]]
        chk(PO, line, cell, f"{p3(DM.loc[(w, h, 'A', 'карточка'), 'p2'])} / {p3(DM.loc[(w, h, 'A', 'проект'), 'p2'])}", f"отчёт, p {r[0]} h{h}")
txt = open(PO, encoding="utf-8").read().split("\n")
hol = [w for w in IDS if w != "O2.W62" and DM.loc[(w, 22, "A", "карточка"), "p2_holm"] < 0.05]
chk(PO, 61, hol, ["O2.W24"], "отчёт, строка 61: по Холму (карточка) на h22 значимо только окно 2 года")
exp63 = "; ".join(f"{n} " + " / ".join(s(T.loc[(w, h), "otkl_ot_bazy_pct"], 1) for h in H3) for n, w in (("1 год", "O2.W12"), ("1,5 года", "O2.W18"), ("2 года", "O2.W24"), ("3 года", "O2.W36")))
chk(PO, 63, exp63 in txt[62], True, f"отчёт, строка 63: «{exp63}»")
exp65 = "; ".join(f"{y} — {S.ras[(S.ras['god'] == y) & (S.ras['h'] == 1)]['n_par_med_okno62'].iloc[0]:.0f} / {S.ras[(S.ras['god'] == y) & (S.ras['h'] == 1)]['n_par_med_rasshir'].iloc[0]:.0f}" for y in range(2021, 2027))
chk(PO, 65, exp65 in txt[64], True, f"отчёт, строка 65: «{exp65}»")
o_ras = sorted(-M.loc[("O2.RAS", h, "A"), "otkl_ot_bazy_pct"] for h in H3)
chk(PO, 67, (5 <= o_ras[0] and o_ras[-1] <= 9, "на 5–9 %" in txt[66]), (True, True), f"отчёт, строка 67: расширяющееся точнее на 5–9 % (по csv {o_ras[0]:.2f}…{o_ras[-1]:.2f})")
sig = {h: (DM.loc[("O2.RAS", h, "A", "карточка"), "p2"] < 0.05, DM.loc[("O2.RAS", h, "A", "проект"), "p2"] < 0.05) for h in H3}
chk(PO, 67, sig, {1: (True, False), 5: (True, False), 22: (False, False)}, "отчёт, строка 67: значимо на h1 и h5 только в варианте карточки")
o34 = [M.loc[(w, 1, "2026"), "otkl_ot_bazy_pct"] for w in ("O2.W48", "O2.W36")]
chk(PO, 69, (f"{o34[0]:.0f}–{o34[1]:.0f}", "на 57–73 %" in txt[68]), ("57–73", True), "отчёт, строка 69: окна 3 и 4 года на h1 выше на 57–73 %")
nd = sorted(int(M.loc[("O2.W62", h, "2026"), "n_dat"]) for h in H3)
chk(PO, 69, (f"({nd[0]}–{nd[-1]} дат)" in txt[68]), True, f"отчёт, строка 69: {nd[0]}–{nd[-1]} дат")
print(f"OTCHET_BLOK11.md, раздел 3: сверено {S.n_cells[0] - n_a}, расхождений всего {len(bad)}")
n_o = S.n_cells[0]

# ---------- приложение (з) ----------
PZ = f"{PR}/P_z_irao.md"
tz = forma(PZ, "з")
assert len(tz) == 4, len(tz)
sp = json.load(open(f"{PR}/SCHET_SPRAVKA.json", encoding="utf-8"))
pary = pd.read_csv(f"{S.H}/DEFEKT/PARY.csv")
for (line, r), h in zip(tz[0]["rows"], H3):
    g = pary[pary["горизонт"] == h]
    chk(PZ, line, r, [f"h{h}", str(len(g)), g["дата_t"].min(), g["дата_t"].max(), str(sp["пары"][str(h)]["v_strokah_ocenki_2017_2025"])], f"П.з.1 h{h}")
    chk(PZ, line, (len(g), set(g["бумага"]), set(g["дефектный_день"])), (sp["пары"][str(h)]["pary_iz_obucheniya"], {"IRAO"}, {"2015-01-20"}), f"П.з.1 h{h}: PARY.csv и json")
sk = pd.read_csv(f"{S.H}/DEFEKT/SKAN_17.csv")
d = sk[sk["раздел"] == "д"] if (sk["раздел"] == "д").any() else sk[sk["раздел"] != "а"]
print("SKAN_17.csv: разделы", sk["раздел"].value_counts().to_dict(), "; выводы раздела сверх правила:", d["вывод"].str.split(" ").str[0].value_counts().to_dict())
exp_scan = {"по правилу (цена изменилась > 5 раз)": int((sk["раздел"] == "а").sum()), "сверх правила: рыночное движение": int((d["вывод"] == "рыночное движение").sum()),
            "сверх правила: неясно": int((d["вывод"] == "неясно").sum()), "сверх правила: дефект": int(d["вывод"].str.startswith("дефект").sum()) - int((sk["раздел"] == "а").sum())}
for line, r in tz[1]["rows"]:
    chk(PZ, line, r[1], str(exp_scan.get(r[0], "нет такой строки")), f"П.з.2 {r[0]}")
NAMES = [("h1 full", "full", "1"), ("h5 full", "full", "5"), ("h22 full", "full", "22"), ("h1 т2019", "t2019", "1"), ("h5 т2019", "t2019", "5"), ("h22 т2019", "t2019", "22")]
GOAL = {"full": L.FULL_GOAL, "t2019": L.TEST_GOAL}
w, wo = sp["с_исключением"], sp["без_исключения"]
chg, dv = {}, {"w": [], "wo": []}
for (line, r), (n, k, h) in zip(tz[2]["rows"], NAMES):
    chg[n] = (wo[k][h] / w[k][h] - 1) * 100
    chk(PZ, line, r, [n, f(w[k][h], 6), f(wo[k][h], 6), pz0(chg[n], 1)], f"П.з.3 {n}")
for (line, r), (n, k, h) in zip(tz[3]["rows"], NAMES):
    g = GOAL[k][int(h)]
    a, b = L.pct(w[k][h], g), L.pct(wo[k][h], g)
    dv["w"].append(abs(a)), dv["wo"].append(abs(b))
    chk(PZ, line, r, [n, f(g, 3), pz0(a, 2), pz0(b, 2)], f"П.з.4 {n}")
rows4 = dict((r[0], r) for _, r in tz[3]["rows"])
chk(PZ, tz[3]["line"], rows4["D, %"][2:], [f(max(dv["w"]), 3), f(max(dv["wo"]), 3)], "П.з.4 D")
chk(PZ, tz[3]["line"], rows4["планка"][2:], ["1" if max(dv["w"]) <= 1.5 else "?", "нет" if max(dv["wo"]) > 3 else "?"], "П.з.4 планка (с исключением ≤ 1,5 %; без — вне всех планок)")
lo, hi = min(chg, key=chg.get), max(chg, key=chg.get)
c = tz[2]["concl"][0]
exp_c = f"Вывод: Без исключения шесть чисел выше: от {pz0(chg[lo], 1)} % ({lo}) до {pz0(chg[hi], 1)} % ({hi})."
chk(PZ, c[0], c[1], exp_c, f"вывод П.з.3 (наименьшее изменение по числам без округления: {lo} {chg[lo]:+.4f} %; h5 full {chg['h5 full']:+.4f} %)")
# дефектный день по исходной панели
panel = L.read_panel()
g = panel["IRAO"]
i = int(np.flatnonzero(g["date"].to_numpy() == np.datetime64("2015-01-20"))[0])
c0, c1, rv = float(g["close"].iloc[i - 1]), float(g["close"].iloc[i]), float(g["rv"].iloc[i])
gap = int((g["date"].iloc[i] - g["date"].iloc[i - 1]).days)
fact = f"цена {c0:.4f} → {c1:.4f} (×{c1 / c0:.2f}), разрыв {gap} дн., RV дня {rv:.4f} (ln отношения)² = {np.log(c1 / c0) ** 2:.4f}"
txt = open(PZ, encoding="utf-8").read()
chk(PZ, 11, fact in txt, True, f"строка о консолидации по панели: «{fact}»; предыдущая строка панели {g['date'].iloc[i - 1].date()}")
print(f"P_z_irao.md: сверено {S.n_cells[0] - n_o}, расхождений всего {len(bad)}")

# ---------- приложение (ж): форма ----------
tzh = forma(f"{PR}/P_zh_otbor.md", "ж")
print(f"P_zh_otbor.md: таблиц {len(tzh)}; форма (подпись, одна фраза вывода, ширина ≤ 60) проверена; числа — otbor.py")
print(f"всего сверено ячеек и утверждений {S.n_cells[0]}")
S.finish("G2 (приложение а, отчёт) / G8 / G12 (счётная часть) OK")
