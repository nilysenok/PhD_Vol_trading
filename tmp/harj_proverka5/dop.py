"""П5, к G12 (оценка по существу): из csv пакета, без нового счёта — по годам и по бумагам: где окно 1 год и расширяющееся лучше или хуже окна 62 месяца;
какая доля преимущества расширяющегося окна приходится на 2022 год; где в текстах сказано, что расширяющееся окно лучше базовой.
Запуск из корня копии: python3 tmp/harj_proverka5/dop.py"""
import re

import pandas as pd

D2 = "docs/plany/harj/OKNO2"
g = pd.read_csv(f"{D2}/OKNO2_GODA.csv", comment="#")
t = pd.read_csv(f"{D2}/OKNO2_TIKERY.csv", comment="#")
m = pd.read_csv(f"{D2}/OKNO2_M17.csv", comment="#").set_index(["okno", "h", "period"])
YA = list(range(2017, 2026))
for w, name in (("O2.W12", "окно 1 год"), ("O2.RAS", "расширяющееся")):
    print(f"\n{name} против 62 мес.:")
    for h in (1, 5, 22):
        a = g[(g["okno"] == w) & (g["h"] == h)].set_index("god")["m17_goda"]
        b = g[(g["okno"] == "O2.W62") & (g["h"] == h)].set_index("god")["m17_goda"]
        better = [y for y in YA if a[y] < b[y] - 1e-12]
        worse = [y for y in YA if a[y] > b[y] + 1e-12]
        d = (a - b).loc[YA]
        ta = t[(t["okno"] == w) & (t["h"] == h)].set_index("ticker")["qlike_A"]
        tb = t[(t["okno"] == "O2.W62") & (t["h"] == h)].set_index("ticker")["qlike_A"]
        g9, g8 = 100 * (a.loc[YA].mean() / b.loc[YA].mean() - 1), 100 * (a.loc[[y for y in YA if y != 2022]].mean() / b.loc[[y for y in YA if y != 2022]].mean() - 1)
        print(f"  h{h}: лет лучше {len(better)} {better}, хуже {len(worse)} {worse}, равны {9 - len(better) - len(worse)}; бумаг лучше {int((ta < tb).sum())} из 17")
        print(f"       доля 2022 года в сумме годовых разностей: {100 * d[2022] / d.sum():.0f} %; среднее девяти годовых к базовой {g9:+.2f} %, восьми без 2022 (арифметика по таблице годов) {g8:+.2f} %; М17 к базовой {m.loc[(w, h, 'A'), 'otkl_ot_bazy_pct']:+.2f} %")
print("\nгде в текстах сказано про расширяющееся окно (строки со словом «расшир»):")
for p in (f"{D2}/OKNO2.md", "docs/plany/harj/PRILOZHENIE/P_a_okna.md", "docs/plany/harj/ITOG2/OTCHET_BLOK11.md", "docs/plany/harj/ITOG2/ITOG.md", "docs/plany/harj/ITOG2/ZAPISKA_CHATAM.md", "docs/plany/harj/GLAVA3/GLAVA3.md"):
    try:
        lines = open(p, encoding="utf-8").read().split("\n")
    except FileNotFoundError:
        print(f"  {p}: файла нет")
        continue
    hits = [(i, x) for i, x in enumerate(lines, 1) if re.search("расшир", x, re.I) and not x.startswith("|")]
    print(f"  {p}: строк вне таблиц {len(hits)}")
    for i, x in hits[:12]:
        k = x.lower().find("расшир")
        print(f"     {i}: …{x[max(0, k - 110):k + 150]}…")
