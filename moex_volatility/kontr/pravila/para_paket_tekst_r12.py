"""K67: разделы 1–2 текста пакета пары — «цель / факт / статус» основной пары и 17 строк рядом (stroki, kapital, zaem). Только готовые csv."""
import numpy as np

from .mera import CELI, KLYUCHI_MERY
from .otchet_tablica import chislo as ch
from .para_paket_tekst_obshee import (NAZV, SREZY, blok, nevypolnennye, pct, shapka, status, strochka, sverit_s_csv, vypolneno)

ZNAKOV = {"sharpe_izbytochnyj": 2, "dohodnost_pct": 2, "prosadka_pct": 2, "pribylnyh_pct": 1}
KOROTKO = {"sharpe_izbytochnyj": "Шарп", "dohodnost_pct": "доходность", "prosadka_pct": "просадка", "pribylnyh_pct": "прибыльных дней"}
IMENA_CELEJ = {f"{s}_{k}": f"{s} {KOROTKO[k]}" for s in ("S1", "S2") for k in KLYUCHI_MERY}
SRAVNIT_A = [f"{s}_{k}" for s in ("S1", "S2") for k in KLYUCHI_MERY] + ["mera", "planka"]


def _nazv_celej(s):
    return ", ".join(IMENA_CELEJ[x] for x in sorted(s)) or "нет"


def razdel1(K, P):
    """Две таблицы (S1, S2): четыре показателя, цель, три среза, статус на основном; мера и планка; невыполненное по срезам."""
    st = K.csv(P.f("paket_stroki"))
    r = {srez: strochka(st, "osnovnaya", srez) for srez, _ in SREZY}
    for x in r.values():
        sverit_s_csv(x)
    md = ["## 1. Цель / факт / статус основной пары", "",
          shapka("разработка 27.03.2015–30.12.2021 / осн. 2022–03.02.2026 / 22-25 = 2022–2025", f"`{P.f('paket_stroki')}.csv` (строка `osnovnaya`), цели — `mera.CELI`"), ""]
    for s, vid in (("S1", P.s1), ("S2", P.s2)):
        t = [f"{s + ' ' + vid:<19}{'цель':>7}{'разраб.':>8}{'осн.':>8}{'22-25':>8}{'статус':>7}"]
        for k in KLYUCHI_MERY:
            ok = "вып." if vypolneno(s, k, r["osnovnoj"][f"{s}_{k}"]) else "нет"
            t.append(f"{NAZV[k]:<19}{ch(CELI[s][k], ZNAKOV[k], 7)}" + "".join(ch(r[z][f"{s}_{k}"], ZNAKOV[k], 8) for z, _ in SREZY) + f"{ok:>7}")
        md += blok(t) + [""]
    md += blok([f"{'выборка':<20}{'разраб.':>8}{'осн.':>8}{'22-25':>8}", f"{'мера, %':<20}" + "".join(ch(r[z]["mera"], 1, 8) for z, _ in SREZY),
                f"{'планка':<20}" + "".join(str(int(r[z]["planka"])).rjust(8) for z, _ in SREZY)]) + [""]
    md += ["Статус — «вып.», если факт на 2022–03.02.2026 не хуже цели (просадка — не больше цели по модулю); мера и планка — по трём срезам в таблице выше. Не выполнено по срезам:", ""]
    md += [f"- {nazv}: {_nazv_celej(nevypolnennye(r[z]))}." for z, nazv in (("razrabotka", "разработка"), ("osnovnoj", "2022–03.02.2026"), ("2022_2025", "2022–2025"))]
    return md + [""]


def spisok_strok(K, P):
    """[(имя, таблица, фильтр)] — 5 строк `stroki` (кроме основной), 6 `kapital`, 6 `zaem` в счёте (б); (имя, DataFrame, доп. условия)."""
    st, kap, za = K.csv(P.f("paket_stroki")), K.csv(P.f("paket_kapital")), K.csv(P.f("paket_zaem"))
    imena = [i for i in dict.fromkeys(st["imya"]) if i != "osnovnaya"]
    out = [(i, st, {}) for i in imena] + [(i, kap, {}) for i in dict.fromkeys(kap["imya"])]
    out += [(i, za, {"schet": "b"}) for i in dict.fromkeys(za["imya"]) if i != "zaem_porog"]
    return out


def _tablica_strategii(s, vid, osn, stroki, srez):
    t = [f"{s + ' ' + vid:<15}{'Шарп':>7}{'Дох,%':>7}{'Прос,%':>7}{'Приб,%':>7}{'мера,%':>7}{'статус':>7}"]
    for imya, x in [("osnovnaya", osn)] + stroki:
        t.append(f"{imya:<15}" + "".join(ch(x[f"{s}_{k}"], ZNAKOV[k], 7) for k in KLYUCHI_MERY) + f"{ch(x['mera'], 1, 7)}{status(s, x):>7}")
    return t


def _stroki_sreza(K, P, srez):
    st = K.csv(P.f("paket_stroki"))
    out = [(i, strochka(t, i, srez, **kw)) for i, t, kw in spisok_strok(K, P)]
    for _, x in out:
        sverit_s_csv(x)
    return strochka(st, "osnovnaya", srez), out


def razdel2(K, P):
    """17 строк рядом с основной: S1 и S2 на основном и на 2022–2025, короткая таблица разработки, капитал и заём."""
    md = ["## 2. Строки рядом с основной", "",
          "Пять строк `stroki`, шесть `kapital`, шесть `zaem` (счёт (б): не меньше одной ночи на сделку), всего 17; первой — основная для сравнения. Мера и планка — пары; "
          "статус — «вып.», если у этой стратегии выполнены все четыре цели на срезе; построчные цели — `ne_vypolneny` в csv. "
          "Строка `bez_dividendov` — определение без дивидендов, остальные строки — с дивидендами.", ""]
    for srez, nazv in (("osnovnoj", "2022–03.02.2026"), ("2022_2025", "2022–2025")):
        osn, rows = _stroki_sreza(K, P, srez)
        for s, vid in (("S1", P.s1), ("S2", P.s2)):
            md += [shapka(nazv, f"`{P.f('paket_stroki')}.csv`, `{P.f('paket_kapital')}.csv`, `{P.f('paket_zaem')}.csv`"), ""]
            md += blok(_tablica_strategii(s, vid, osn, rows, srez)) + [""]
    md += _razrabotka(K, P) + _a_ravno_osnovnoj(K, P) + _kapital(K, P) + _zaem(K, P)
    return md


def _razrabotka(K, P):
    osn, rows = _stroki_sreza(K, P, "razrabotka")
    t = [f"{'разраб.':<15}{'ШарпS1':>7}{'ШарпS2':>7}{'ДохS1':>7}{'ДохS2':>7}{'мера,%':>7}{'планка':>7}"]
    for imya, x in [("osnovnaya", osn)] + rows:
        t.append(f"{imya:<15}" + "".join(ch(x[c], 2, 7) for c in ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "S1_dohodnost_pct", "S2_dohodnost_pct"))
                 + f"{ch(x['mera'], 1, 7)}{int(x['planka']):>7}")
    return ["Разработка 27.03.2015–30.12.2021 — короткая таблица (Шарп и доходность обеих стратегий, мера и планка пары):", "",
            shapka("разработка 27.03.2015–30.12.2021", f"`{P.f('paket_stroki')}.csv`, `{P.f('paket_kapital')}.csv`, `{P.f('paket_zaem')}.csv`"), ""] + blok(t) + [""]


def _a_ravno_osnovnoj(K, P):
    za, st = K.csv(P.f("paket_zaem")), K.csv(P.f("paket_stroki"))
    a = za[za["schet"] == "a"]
    ravno = all(np.allclose([float(r[c]) for c in SRAVNIT_A], [float(strochka(st, "osnovnaya", r["srez"])[c]) for c in SRAVNIT_A]) for _, r in a.iterrows())
    if ravno:
        return [f"Счёт (а) заёма (плата не меньше нуля ночей) равен основной строке на всех срезах и уровнях: {len(a)} строк, показатели, мера и планка совпали (короткие сделки внутридневные, ночей нет).", ""]
    return [f"Счёт (а) заёма отличается от основной строки (строк {len(a)}): см. `{P.f('paket_zaem')}.csv`, столбец `schet`.", ""]


def _kapital(K, P):
    kap = K.csv(P.f("paket_kapital"))
    md = ["**Капитал: неполное исполнение.** Доля сделок, у которых коэффициент исполнения f < 1, и средний f — по строкам `kapital`; сделок всего — по стратегии, "
          "по членам BF02 и AY06 — в csv.", ""]
    for srez, nazv in (("osnovnoj", "2022–03.02.2026"), ("2022_2025", "2022–2025")):
        t = [f"{nazv:<15}{'S1 сд.':>7}{'f<1,%':>7}{'f ср.':>7}{'S2 сд.':>7}{'f<1,%':>7}{'f ср.':>7}"]
        for imya in dict.fromkeys(kap["imya"]):
            x = strochka(kap, imya, srez)
            t.append(f"{imya:<15}" + "".join(f"{int(x[f'n_sdelok_{s}']):>7}{pct(x[f'dolya_f_menshe_1_{s}'], 1, 7)}{ch(x[f'sredn_f_{s}'], 2, 7)}" for s in ("S1", "S2")))
        md += [shapka(nazv, f"`{P.f('paket_kapital')}.csv`") + " «f<1» — доля сделок, %.", ""] + blok(t) + [""]
    return md


def _zaem(K, P):
    za = K.csv(P.f("paket_zaem"))
    b = za[za["schet"] == "b"]
    b = b[b["imya"] != "zaem_porog"]
    ne_zavisit = all(b.groupby("srez")[c].nunique().max() == 1 for c in ("korotkih_S1", "vklad_korotkih_pct_S1", "r_nulya_pct_S1", "korotkih_S2", "r_nulya_pct_S2"))
    md = ["**Заём: короткие сделки.** Плата — % годовых от объёма короткой позиции за ночи удержания (счёт (б): не меньше одной ночи); вклад коротких — в годовую доходность стороны "
          "до платы, %; уровень обнуления — плата, при которой вклад равен нулю, % годовых. " + ("От уровня платы эти числа не зависят (проверено по строкам)." if ne_zavisit else "Числа зависят от уровня — см. csv."), ""]
    t = [f"{'срез / стратегия':<20}{'коротких':>10}{'с ночами':>10}{'вклад,%':>9}{'обнул.,%':>10}"]
    for srez, nazv in SREZY:
        x = b[b["srez"] == srez].iloc[0]
        for s in ("S1", "S2"):
            t.append(f"{nazv + ' ' + s:<20}{int(x[f'korotkih_{s}']):>10}{int(x[f'korotkih_s_nochami_{s}']):>10}{ch(x[f'vklad_korotkih_pct_{s}'], 2, 9)}{ch(x[f'r_nulya_pct_{s}'], 0, 10)}")
    md += [shapka("разработка / осн. / 22-25", f"`{P.f('paket_zaem')}.csv`"), ""] + blok(t) + [""]
    for srez, nazv in SREZY:
        x = strochka(za, "zaem_porog", srez, schet="b")
        cel = str(x["porog_cel"])
        tx = "до 200 % годовых выполнявшиеся цели остаются выполненными" if cel == "net_do_200" else f"с {float(x['porog_r_pct']):.1f} % годовых перестаёт выполняться (выполнявшаяся при нулевой плате): " + _nazv_celej(set(cel.split(";")))
        md.append(f"- Уровень платы, с которого не выполняется цель, {nazv}: {tx}.")
    return md + [""]
