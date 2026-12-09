"""K67: разделы 3–4 текста пакета пары — устойчивость (без бумаги, бутстрап, сдвиги) и по годам. Только готовые csv."""
from .otchet_tablica import chislo as ch
from .para_paket_tekst_obshee import blok, pct, shapka, strochka

SREZY2 = (("osnovnoj", "осн.", "2022–03.02.2026"), ("2022_2025", "22-25", "2022–2025"))
EPS = 1e-9


def _po_srezu(df, srez):
    return df[df["srez"] == srez]


def razdel3(K, P):
    return ["## 3. Устойчивость", ""] + _bez_bumagi(K, P) + _butstrap(K, P) + _sdvigi(K, P)


def _bez_bumagi(K, P):
    bb, st = K.csv(P.f("paket_bez_bumagi")), K.csv(P.f("paket_stroki"))
    base = strochka(st, "osnovnaya", "osnovnoj")
    md = ["### 3а. Без каждой бумаги", "",
          shapka("2022–03.02.2026", f"`{P.f('paket_bez_bumagi')}.csv`") + " Из портфеля убрана одна бумага из 17, остальные 16 торгуются как раньше; пара и параметры не меняются.", ""]
    t = [f"{'без бумаги':<11}{'S1 Шарп':>7}{'Дох,%':>6}{'Прос,%':>7}{'S2 Шарп':>8}{'Дох,%':>6}{'Прос,%':>7}{'мера,%':>7}"]
    t.append(f"{'(все 17)':<11}" + _stroka_bb(base))
    x = _po_srezu(bb, "osnovnoj")
    for r in x.itertuples():
        t.append(f"{r.imya[4:]:<11}" + _stroka_bb(r._asdict()))
    md += blok(t) + [""]
    md += _tablica_2225(bb) + _itog_bb(bb)
    return md


def _stroka_bb(r):
    g = r.__getitem__
    return (ch(g("S1_sharpe_izbytochnyj"), 2, 7) + ch(g("S1_dohodnost_pct"), 2, 6) + ch(g("S1_prosadka_pct"), 2, 7) + ch(g("S2_sharpe_izbytochnyj"), 2, 8)
            + ch(g("S2_dohodnost_pct"), 2, 6) + ch(g("S2_prosadka_pct"), 2, 7) + ch(g("mera"), 1, 7))


def _tablica_2225(bb):
    x = _po_srezu(bb, "2022_2025")
    t = [f"{'без бумаги':<12}{'S1 Шарп':>9}{'S2 Шарп':>9}{'мера,%':>9}"]
    t += [f"{r.imya[4:]:<12}{ch(r.S1_sharpe_izbytochnyj, 2, 9)}{ch(r.S2_sharpe_izbytochnyj, 2, 9)}{ch(r.mera, 1, 9)}" for r in x.itertuples()]
    return [shapka("2022–2025", "тот же файл"), ""] + blok(t) + [""]


def _itog_bb(bb):
    md = []
    for srez, _, nazv in SREZY2:
        x = _po_srezu(bb, srez)
        nol = int((x["mera"] <= EPS).sum())
        chast = []
        for s in ("S1", "S2"):
            lo, hi = x.loc[x[f"{s}_sharpe_izbytochnyj"].idxmin()], x.loc[x[f"{s}_sharpe_izbytochnyj"].idxmax()]
            chast.append(f"{s}: наименьший {lo[f'{s}_sharpe_izbytochnyj']:.2f} (без {lo['imya'][4:]}), наибольший {hi[f'{s}_sharpe_izbytochnyj']:.2f} (без {hi['imya'][4:]})")
        md.append(f"- {nazv}: мера 0 в {nol} из {len(x)} строк; " + "; ".join(chast) + ".")
    return md + [""]


def _butstrap(K, P):
    b = K.csv(P.f("paket_butstrap"))
    md = ["### 3б. Бутстрап", ""]
    for srez, korotko, nazv in SREZY2:
        x = strochka_b(b, srez)
        t = [f"{korotko:<10}{'Шарп':>7}{'SE':>7}{'2,5%':>7}{'97,5%':>7}{'>0':>8}{'≥цели':>8}"]
        for s in ("S1", "S2"):
            t.append(f"{s:<10}" + "".join(ch(x[f"{s}_{c}"], 2, 7) for c in ("sharpe", "se", "p2_5", "p97_5")) + pct(x[f"{s}_dolya_gt0"], 1, 8) + pct(x[f"{s}_dolya_ne_nizhe_celi"], 1, 8))
        t.append(f"{'оба':<10}{'':>28}" + pct(x["oba_dolya_gt0"], 1, 8) + pct(x["oba_dolya_ne_nizhe_celi"], 1, 8))
        md += [shapka(nazv, f"`{P.f('paket_butstrap')}.csv`") + f" Блочный бутстрап дневного ряда пары: {int(x['povtorov'])} повторов, блок {int(x['blok'])}, зерно {int(x['zerno'])}, {int(x['dnej'])} дней; "
               "«>0» — доля повторов с Шарпом выше нуля, «≥цели» — доля повторов с Шарпом не ниже цели (2,00 / 1,98); «оба» — обе стратегии сразу.", ""] + blok(t) + [""]
    return md


def strochka_b(b, srez):
    x = b[b["srez"] == srez]
    if len(x) != 1:
        raise ValueError(f"бутстрап: для среза {srez} найдено строк {len(x)}, нужна одна")
    return x.iloc[0]


def _sdvigi(K, P):
    sd, st = K.csv(P.f("paket_sdvig")), K.csv(P.f("paket_stroki"))
    imena = list(dict.fromkeys(sd["imya"]))
    t = [f"{'сдвиг':<15}{'осн.S1':>7}{'осн.S2':>7}{'мера':>7}{'22-25 S1':>9}{'S2':>6}{'мера':>7}"]
    for i in imena:
        o, p = strochka(sd, i, "osnovnoj"), strochka(sd, i, "2022_2025")
        t.append(f"{i:<15}" + "".join(ch(o[c], 2, w) for c, w in (("S1_sharpe_izbytochnyj", 7), ("S2_sharpe_izbytochnyj", 7), ("mera", 7)))
                 + "".join(ch(p[c], 2, w) for c, w in (("S1_sharpe_izbytochnyj", 9), ("S2_sharpe_izbytochnyj", 6), ("mera", 7))))
    nol = [int((_po_srezu(sd, z)["mera"] <= EPS).sum()) for z, _, _ in SREZY2]
    return ["### 3в. Сдвиги параметров", "", shapka("2022–03.02.2026 и 2022–2025", f"`{P.f('paket_sdvig')}.csv`") + f" Сдвигов: {len(imena)}; Шарп и мера — по строкам файла; мера в процентах.", ""] + blok(t) + [
        "", f"Мера 0 (все цели выполнены): на 2022–03.02.2026 в {nol[0]} из {len(imena)} сдвигов, на 2022–2025 в {nol[1]} из {len(imena)}; в основной строке — {ch(strochka(st, 'osnovnaya', 'osnovnoj')['mera'], 1, 1).strip()} и "
        f"{ch(strochka(st, 'osnovnaya', '2022_2025')['mera'], 1, 1).strip()}.", ""]


def razdel4(K, P):
    """Шарп, доходность и просадка по годам 2022–2025 и отрезку января–03.02.2026 (не для выбора); столбцы доходности — за отрезок и в годовом выражении."""
    g = K.csv(P.f("paket_gody"))
    md = ["## 4. По годам", "",
          shapka("2022, 2023, 2024, 2025 и «2026*» = 01.01.2026–03.02.2026", f"`{P.f('paket_gody')}.csv`") + " Шарп — избыточный годовой.", ""]
    for s, vid in (("S1", P.s1), ("S2", P.s2)):
        t = [f"{s + ' ' + vid:<9}{'Шарп':>7}{'Дох/год,%':>11}{'Дох/отр,%':>11}{'Прос,%':>8}{'Дней':>6}"]
        for r in g.to_dict("records"):
            nm = "2026*" if r["period"] == "2026_01_02" else str(r["period"])
            t.append(f"{nm:<9}{ch(r[f'{s}_sharpe_izbytochnyj'], 2, 7)}{ch(r[f'{s}_dohodnost_pct'], 2, 11)}{ch(r[f'{s}_dohodnost_otrezok_pct'], 2, 11)}"
                     f"{ch(r[f'{s}_prosadka_pct'], 2, 8)}{int(r[f'{s}_dnej']):>6}")
        md += blok(t) + [""]
    return md + _poyasnenie_god(g)


def _poyasnenie_god(g):
    r = g[g["period"] == "2026_01_02"].iloc[0]
    k = float(r["S1_dohodnost_pct"]) / float(r["S1_dohodnost_otrezok_pct"])
    sovpalo = abs(k - 365.25 / 34) < 1e-3 * k
    return ["`*` **«янв.–03.02.2026 (не для выбора)»** — 01.01.2026–03.02.2026, 27 торговых дней; по этому отрезку ничего не выбирается и меры у него нет.", "",
            "«Дох/год» — столбец `dohodnost_pct`: доходность в годовом выражении; «Дох/отр» — столбец `dohodnost_otrezok_pct`: накопленная за дни отрезка. "
            "У полных лет они равны. У отрезка 2026 годовая больше в " + f"{k:.2f} раза" + (" — это 365,25 / 34 календарных дня (01.01–03.02.2026)." if sovpalo else "; правило приведения в файле не названо, здесь не пересчитывалось.")
            + " Шарп и просадка — по дням отрезка, поэтому у 27 дней они шумные; в выводы не входят.", ""]
