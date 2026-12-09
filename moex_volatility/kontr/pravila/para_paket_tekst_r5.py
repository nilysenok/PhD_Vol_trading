"""K67: раздел 5 текста пакета пары — сделки из `PARA_<s1>_<s2>_sdelki_podrobno.csv` (без `do_perioda = 1`): число, причины выхода, пересечение S1 и S2."""
import pandas as pd

from .para_paket_tekst_obshee import blok, shapka

PERIODY = (("razrabotka", "разраб.", "разработка 27.03.2015–30.12.2021"), ("osnovnoj", "осн.", "2022–03.02.2026"), ("2022_2025", "22-25", "2022–2025"))
STORONY = {"dlinnaya": "длинная", "korotkaya": "короткая"}
KONEC_2025 = "2025-12-31"


def sdelki(K, P):
    """Сделки пары без `do_perioda = 1` с признаками: член без суффикса стратегии (`BF02:S1` → `BF02`)."""
    t = K.csv(P.f("sdelki_podrobno"))
    t = t[t["do_perioda"] != 1].copy()
    t["chlen_baza"] = t["chlen"].str.split(":").str[0]
    return t


def srez_sdelok(t, srez):
    """Сделки среза: разработка и основной — как в файле; 2022–2025 — основной по дате входа не позже 31.12.2025."""
    if srez == "2022_2025":
        return t[(t["period"] == "osnovnoj") & (t["data_vhoda"] <= KONEC_2025)]
    return t[t["period"] == srez]


def spisok_klyuchej(x):
    """Ключи сделок (член, бумага, дата входа, сторона) — по одному на сделку."""
    return list(zip(x["chlen_baza"], x["bumaga"], x["data_vhoda"], x["storona"]))


def peresechenie(x1, x2):
    """(сделок S2 всего, из них есть у S1, нет у S1, сделок S1 всего, из них нет у S2). Сделка — по ключу (член, бумага, дата входа, сторона)."""
    k1, k2 = spisok_klyuchej(x1), spisok_klyuchej(x2)
    s1, s2 = set(k1), set(k2)
    n2_est = sum(1 for k in k2 if k in s1)
    n1_net = sum(1 for k in k1 if k not in s2)
    return len(k2), n2_est, len(k2) - n2_est, len(k1), n1_net


def razdel5(K, P):
    t = sdelki(K, P)
    isto = f"`{P.f('sdelki_podrobno')}.csv` (без `do_perioda = 1`: таких строк {int((K.csv(P.f('sdelki_podrobno'))['do_perioda'] == 1).sum())})"
    md = ["## 5. Сделки", "", shapka("разработка / осн. / 22-25", isto), "",
          "Сделка — строка файла: вход члена по бумаге в день. «22-25» — сделки основного периода с датой входа не позже 31.12.2025 (в файле такого среза нет, взят по дате).", ""]
    return md + _chislo(t) + _prichiny(t) + _peresechenie(t) + _posledn(t)


def _chislo(t):
    kombo = sorted(set(zip(t["strategiya"], t["chlen_baza"], t["storona"])))
    st = [f"{'стратегия член сторона':<26}" + "".join(f"{z:>11}" for _, z, _ in PERIODY)]
    for s, c, d in kombo:
        n = [len(x[(x["strategiya"] == s) & (x["chlen_baza"] == c) & (x["storona"] == d)]) for x in (srez_sdelok(t, p) for p, _, _ in PERIODY)]
        st.append(f"{s + ' ' + c + ' ' + STORONY[d]:<26}" + "".join(f"{v:>11}" for v in n))
    for s in ("S1", "S2"):
        st.append(f"{s + ' всего':<26}" + "".join(f"{len(srez_sdelok(t, p)[lambda x: x['strategiya'] == s]):>11}" for p, _, _ in PERIODY))
    return ["Число сделок по стратегии, члену и стороне:", ""] + blok(st) + [""]


def _prichiny(t):
    prich = sorted(set(t["prichina_vyhoda"]))
    st = [f"{'стратегия причина':<26}" + "".join(f"{z:>11}" for _, z, _ in PERIODY)]
    for s in ("S1", "S2"):
        for p in prich:
            n = [len(x[(x["strategiya"] == s) & (x["prichina_vyhoda"] == p)]) for x in (srez_sdelok(t, q) for q, _, _ in PERIODY)]
            st.append(f"{s + ' ' + p:<26}" + "".join(f"{v:>11}" for v in n))
    return ["Причины выхода (названия — как в столбце `prichina_vyhoda` файла):", ""] + blok(st) + [""]


def _peresechenie(t):
    md = ["Пересечение S1 и S2: сделка S2 «есть у S1», если у S1 найдётся сделка с тем же членом (BF02 или AY06 без суффикса стратегии), той же бумагой, датой входа и стороной.", ""]
    for p, z, nazv in PERIODY:
        x = srez_sdelok(t, p)
        x1, x2 = x[x["strategiya"] == "S1"], x[x["strategiya"] == "S2"]
        st = [f"{z:<9}{'S2 всего':>10}{'есть у S1':>10}{'нет у S1':>10}{'S1 всего':>10}{'нет у S2':>10}"]
        for nm, c in (("BF02", "BF02"), ("AY06", "AY06"), ("всего", None)):
            a, b = (x1, x2) if c is None else (x1[x1["chlen_baza"] == c], x2[x2["chlen_baza"] == c])
            st.append(f"{nm:<9}" + "".join(f"{v:>10}" for v in peresechenie(a, b)))
        md += [f"Период {nazv}:"] + blok(st) + [""]
    return md


def _posledn(t):
    md = []
    for s in ("S1", "S2"):
        x = t[(t["strategiya"] == s) & (t["chlen_baza"] == "AY06")]
        md.append(f"- Последняя сделка дневного члена AY06, {s}: вход {x['data_vhoda'].max()}, выход {x['data_vyhoda'].max()}." if len(x) else f"- У дневного члена AY06, {s}, сделок нет.")
    return md + [""]
