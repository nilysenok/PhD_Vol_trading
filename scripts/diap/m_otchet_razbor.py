"""M5: раздел 2 («Разбор провала», пять подпунктов), раздел 6 («Границы рядом») и раздел 10 («Число попыток и поправка»).
Каждый вывод — сравнение чисел из таблиц, посчитанное кодом."""
import math
import statistics
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from l9_format import komissiya  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

EULER = 0.5772156649015329
DNEJ_V_GODU = 252


def _net(ctx, imya):
    return f"Таблицы `tables/{imya}` нет: {ESHCHE}."


def _stroka_et(ctx, prefiks, s):
    rows = ctx.csv("m_etalony.csv") or []
    return next((r for r in rows if r["stroka"].startswith(prefiks) and r["strategiya"] == s), None)


def _mera_iz_pokazatelej(ctx, s, pk):
    cel = C.celi(ctx)
    return max(C.otklonenie(C.D(pk[p]), cel[(s, p)]) for p in C.POKAZ)


def p1_okno(ctx):
    t = ["### 2.1. Окно и критерий исходного кода", ""]
    r0 = {s: _stroka_et(ctx, "V0", s) for s in C.STRATEGII}
    r1 = {s: _stroka_et(ctx, "V1", s) for s in C.STRATEGII}
    if not all(r0.values()) or not all(r1.values()):
        return t + [_net(ctx, "m_etalony.csv"), ""]
    t.append(f"Исходный код выбирает параметры года Y по окну, которое заканчивается 1 января Y+1, то есть включает сам год Y "
             f"(`M1_OTCHET.md`, раздел 1). Критерий выбора — Шарп чистой доходности при комиссии отбора {komissiya('COMM_ISHODNAYA')} % "
             "за сторону. Ниже — те же правила и одна и та же ключевая ставка, различается только окно.")
    t.append("")
    st = []
    for s in C.STRATEGII:
        st.append([s, "окно включает год (как в диссертации)", F.fmt(r0[s]["sharpe_ew"], 3), F.pct(r0[s]["mera"])])
        st.append([s, "окно строго до года (честный сейчас)", F.fmt(r1[s]["sharpe_ew"], 3), F.pct(r1[s]["mera"])])
    t += F.tablica(["стратегия", "окно отбора", "Шарп", "мера"], st)
    znak = all(C.D(r0[s]["sharpe_ew"]) > 0 >= C.D(r1[s]["sharpe_ew"]) for s in C.STRATEGII)
    t.append("**Вывод:** " + ("с окном, включающим год, Шарп обеих стратегий выше нуля, с окном строго до года — не выше нуля: цель "
                              "достигается только знанием года, который оценивается." if znak else
                              "знак Шарпа при смене окна не меняется одинаково у обеих стратегий (см. таблицу)."))
    return t + [""]


def p2_nizhnyaya(ctx):
    t = ["### 2.2. Нижняя граница: среднее по всей сетке", ""]
    rows = ctx.csv("m_nizhnyaya_granica.csv")
    if rows is None:
        return t + [_net(ctx, "m_nizhnyaya_granica.csv"), ""]
    st, minus = [], []
    for s in C.STRATEGII:
        sh = next(r for r in rows if r["strategiya"] == s and r["pokazatel"] == "sharpe_ew")
        dh = next(r for r in rows if r["strategiya"] == s and r["pokazatel"] == "dohodnost_pct")
        st.append([s, F.fmt(sh["konfiguracij"], 0), F.fmt(sh["srednee"], 3), F.fmt(dh["srednee"], 2),
                   F.pct(sh["dolya_polozh"]), F.pct(dh["dolya_polozh"])])
        minus.append(C.D(sh["srednee"]) < 0 and C.D(dh["srednee"]) < 0)
    t += F.tablica(["стратегия", "конфигураций в сетке на бумагу", "средний Шарп", "средняя доходность, % годовых",
                    "доля конфигураций с Шарпом выше нуля", "доля с доходностью выше нуля"], st)
    t += ["**Вывод:** " + ("среднее по сетке убыточно у обеих стратегий: случайный выбор конфигурации даёт отрицательный Шарп и "
                           "отрицательную доходность." if all(minus) else "среднее по сетке убыточно не у обеих стратегий (см. таблицу).")]
    return t + [""]


def p3_potolki(ctx):
    t = ["### 2.3. Верхняя граница: потолки задним числом (в результат не идёт)", ""]
    rows = ctx.csv("m_potolki.csv")
    if rows is None:
        return t + [_net(ctx, "m_potolki.csv"), ""]
    cel = C.celi(ctx)
    imena = list(dict.fromkeys(r["stroka"] for r in rows))
    st, nizhe = [], []
    for im in imena:
        r = {s: next(x for x in rows if x["stroka"] == im and x["strategiya"] == s) for s in C.STRATEGII}
        st.append([im] + [F.fmt(r[s]["sharpe_ew"], 3) for s in C.STRATEGII] + [F.pct(r["S5"]["mera"])])
        nizhe.append(all(C.D(r[s]["sharpe_ew"]) < cel[(s, "sharpe_ew")] for s in C.STRATEGII))
    st.append(["цель"] + [F.fmt(cel[(s, "sharpe_ew")], 2) for s in C.STRATEGII] + ["—"])
    t += F.tablica(["потолок (выбор задним числом по 2022–2025)", "Шарп S5", "Шарп S6", "мера пары"], st)
    t += ["Потолок — лучшие параметры, выбранные по самим годам 2022–2025; это граница возможного, в результат он не идёт.",
          f"**Вывод:** ниже цели по Шарпу у обеих стратегий одновременно {sum(nizhe)} из {len(nizhe)} потолков"
          + (f" ({'; '.join(i for i, n in zip(imena, nizhe) if n)}): даже при знании будущего такой выбор не достигает цели." if any(nizhe)
             else ": каждый потолок достигает цели по Шарпу.")]
    return t + [""]


def _po_bumagam(ctx):
    rows = ctx.csv("m_ustojchivost_po_bumagam.csv")
    if not rows:
        return None
    kom = max(C.D(r["komissiya"]) for r in rows)
    res = []
    for s in C.STRATEGII:
        for tk in sorted({r["ticker"] for r in rows if r["strategiya"] == s}):
            z = [r for r in rows if r["strategiya"] == s and r["ticker"] == tk and C.D(r["komissiya"]) == kom]
            sr = lambda k: statistics.fmean(float(r[k]) for r in z)  # noqa: E731
            res.append([s, tk, F.fmt(sr("spirmen"), 2), F.fmt(sr("mesto_luchshej_goda_v_proshlom"), 2),
                        F.fmt(sr("sovpadenie_desyatok"), 1), str(len(z))])
    return kom, res


def p4_ustojchivost(ctx):
    t = ["### 2.4. Лучшие параметры года и лучшие на прошлых годах", ""]
    sv = ctx.csv("m_ustojchivost_svodka.csv")
    pb = _po_bumagam(ctx)
    if sv is None or pb is None:
        return t + [_net(ctx, "m_ustojchivost_svodka.csv и m_ustojchivost_po_bumagam.csv"), ""]
    t.append("Для каждой бумаги и каждого года 2022–2025 все конфигурации ранжированы по Шарпу на окне до года и по Шарпу на самом "
             "году. Спирмен — корреляция двух рангов (1 — те же места, 0 — связи нет). «Место лучшей года в прошлом ранжировании» — "
             "доля сетки: 0 — первое место, 0,5 — середина. «Совпадение десяток» — сколько номеров из 10 лучших по прошлому "
             "оказались среди 10 лучших года.")
    t.append("")
    st = [[r["strategiya"], F.fmt(r["komissiya"], 4), F.fmt(r["spirmen"], 3), F.fmt(r["mesto_luchshej_goda_v_proshlom"], 3),
           F.fmt(r["sovpadenie_desyatok"], 1), F.fmt(r["sharp_vybrannoj_v_proshlom"], 2), F.fmt(r["sharp_vybrannoj_v_godu"], 2)]
          for r in sv]
    t += F.tablica(["стратегия", "комиссия отбора (доля)", "Спирмен", "место лучшей года в прошлом ранжировании",
                    "совпадение десяток", "Шарп выбранной в прошлом", "её Шарп в году"], st)
    nol = {s: sum(1 for r in ctx.csv("m_ustojchivost_po_bumagam.csv") if r["strategiya"] == s and C.D(r["sovpadenie_desyatok"]) == 0)
           for s in C.STRATEGII}
    vse = {s: sum(1 for r in ctx.csv("m_ustojchivost_po_bumagam.csv") if r["strategiya"] == s) for s in C.STRATEGII}
    t.append("**Вывод:** при исходной комиссии отбора (" + F.fmt(pb[0], 4) + ") Спирмен "
             + ", ".join(f"{r['strategiya']} {F.fmt(r['spirmen'], 3)}" for r in sv if C.D(r["komissiya"]) == pb[0])
             + "; десятки не совпали ни разу в "
             + ", ".join(f"{s}: {nol[s]} из {vse[s]}" for s in C.STRATEGII) + " ячеек (бумага × год × комиссия).")
    t += ["", f"По бумагам (исходная комиссия отбора {F.fmt(pb[0], 4)}; среднее по годам 2022–2025):", ""]
    t += F.tablica(["стратегия", "бумага", "Спирмен", "место лучшей года в прошлом ранжировании", "совпадение десяток",
                    "лет в среднем"], pb[1])
    return t


def _mediana_po_godam(ctx, s, pole):
    rows = ctx.csv("m_sdelki_konfiguracij.csv") or []
    res = {}
    for g in sorted({r["god"] for r in rows if r["strategiya"] == s}):
        res[g] = statistics.median(float(r[pole]) for r in rows if r["strategiya"] == s and r["god"] == g)
    return res


def p5_sdelki(ctx):
    t = ["### 2.5. Число сделок и хватает ли их для отбора", ""]
    vyv, kon, gran = ctx.csv("m_sdelki_vyvod.csv"), ctx.csv("m_sdelki_konfiguracij.csv"), ctx.csv("m_nizhnyaya_granica.csv")
    if not (vyv and kon and gran):
        return t + [_net(ctx, "m_sdelki_vyvod.csv, m_sdelki_konfiguracij.csv и m_nizhnyaya_granica.csv"), ""]
    t.append("Вход — открытие позиции из нуля; числа — медианы по 17 бумагам; окно отбора — все данные до 1 января года.")
    t.append("")
    for s in C.STRATEGII:
        dn, ok, gd, ds = (_mediana_po_godam(ctx, s, p) for p in
                          ("dnej_okna", "okno_mediana", "god_mediana", "desyatka_proshlogo_vhodov_mediana"))
        t += F.tablica([f"{s}: год", "дней окна", "входов на окне, медиана по конфигурациям", "входов в самом году, медиана",
                        "входов на окне у выбранной десятки, медиана"],
                       [[g, F.fmt(dn[g], 0), F.fmt(ok[g], 1), F.fmt(gd[g], 1), F.fmt(ds[g], 1)] for g in dn])
    st, vyvody = [], []
    for s in C.STRATEGII:
        v = next(r for r in vyv if r["strategiya"] == s)
        q = next(r for r in gran if r["strategiya"] == s and r["pokazatel"] == "sharpe_ew")
        iqr = C.D(q["q75"]) - C.D(q["q25"])
        se = C.D(v["se_sharpe_goda_iid"])
        st.append([s, F.pct(v["dolya_konf_menshe_5"]), F.pct(v["dolya_konf_menshe_20"]),
                   F.fmt(v["vhodov_desyatki_proshlogo_mediana"], 1), F.fmt(v["se_sharpe_na_sdelku"], 2), F.fmt(se, 3),
                   F.fmt(iqr, 3), F.fmt(se / iqr, 2)])
        sd = C.D(v["se_sharpe_na_sdelku"])
        vyvody.append(f"{s}: ошибка оценки Шарпа на окне {F.fmt(se, 3)} {'меньше' if se < iqr else 'не меньше'} разброса Шарпа "
                      f"между конфигурациями (межквартильный размах {F.fmt(iqr, 3)}), ошибка по числу входов выбранной десятки "
                      f"{F.fmt(sd, 2)} {'меньше' if sd < iqr else 'не меньше'} того же разброса")
    t += F.tablica(["стратегия", "доля конфигураций с менее чем 5 входами на окне", "…с менее чем 20", "входов у десятки, медиана",
                    "ошибка Шарпа на сделку", "ошибка оценки Шарпа на окне (независимые дни)",
                    "разброс Шарпа между конфигурациями (q75 − q25)", "ошибка / разброс"], st)
    return t + ["**Вывод (сравнение посчитано по таблицам):** " + "; ".join(vyvody) + "."] + [""]


def razdel2(ctx):
    t = ["## 2. Разбор провала честного варианта", ""]
    for f in (p1_okno, p2_nizhnyaya, p3_potolki, p4_ustojchivost, p5_sdelki):
        t += f(ctx)
    return t


def _stroka_granicy(r):
    return [r["stroka"]] + [F.pok(p, r[p]) for p in C.POKAZ] + [F.pct(r["mera_strategii"])]


def razdel6(ctx):
    t = ["## 6. Границы рядом", ""]
    rows = ctx.csv("m_granicy_ryadom.csv")
    if rows is None:
        t.append(_net(ctx, "m_granicy_ryadom.csv"))
    vs = C.varianty(ctx)
    cel = C.celi(ctx)
    p = P.para(vs)
    vyb = P.vybor_po_validacii(ctx)
    for s in C.STRATEGII:
        st = []
        if rows:
            r = {x["stroka"]: x for x in rows if x["strategiya"] == s}
            nizh = [x for k, x in r.items() if k.startswith("нижняя")]
            st += [_stroka_granicy(x) for x in nizh]
        v = p[s] if p else None
        if v:
            st.append([f"лучший честный по мере ({F.metka(v)})"] + F.stroki_pokazatelej(v) + [F.pct(v["mera"])])
        if vyb and vyb[s]:
            st.append([f"выбран по 2018–2021 ({F.metka(vyb[s])})"] + F.stroki_pokazatelej(vyb[s]) + [F.pct(vyb[s]["mera"])])
        st.append(["цель"] + [F.pok(q, cel[(s, q)]) for q in C.POKAZ] + [F.pct(0)])
        if rows:
            st += [_stroka_granicy(x) for k, x in r.items() if k.startswith("как в диссертации")]
            st += [[x["stroka"] + " (в результат не идёт)"] + _stroka_granicy(x)[1:] for k, x in r.items() if k.startswith("потолок")]
        t += [f"**{s}**", ""] + F.tablica(["строка"] + F.zagolovok_pokazatelej() + ["мера"], st)
    return t


def _beta_max(n, t_let):
    """Ожидаемый максимум n независимых оценок годового Шарпа при истинном нуле и сигма = 1/√T лет."""
    nd = statistics.NormalDist()
    sig = math.sqrt(1.0 / t_let)
    return sig, sig * ((1 - EULER) * nd.inv_cdf(1 - 1 / n) + EULER * nd.inv_cdf(1 - 1 / (n * math.e)))


def _verojatnost(nabl, sig, n):
    return 1 - statistics.NormalDist().cdf(nabl / sig) ** n


def _t_let(ctx):
    rows = ctx.csv("l6_po_godam.csv")
    if not rows:
        return None
    dn = sum(int(r["dnej"]) for r in rows if r["strategiya"] == "S5" and r["god"] <= "2025")
    return dn / DNEJ_V_GODU if dn else None


def razdel10(ctx):
    t = ["## 10. Число попыток и поправка на множественность", ""]
    pop = C.popytki(ctx)
    if pop is None:
        return t + [f"Реестра `reestr_popytok.csv` нет: {ESHCHE}.", ""]
    t.append(f"Попыток по стратегиям: S5 — {pop['S5']}, S6 — {pop['S6']} (строка круга 0 содержит обе стратегии и считается "
             f"попыткой каждой; пары отдельными попытками не считаются, Д-010 п. 3). Строк в реестре всего: {pop['strok']}, "
             f"из них «нечестных» (окно с годом, потолки): {pop['nechestnyh']}.")
    t.append("")
    for k, n in sorted(pop["po_krugam"].items()):
        v = sum(1 for x in C.varianty(ctx) if x["krug"] == k)
        if v != n:
            t += [f"Расхождение: в реестре у круга {k} строк {n}, в таблице вариантов {v}.", ""]
    T = _t_let(ctx)
    if not T:
        return t + [f"Таблицы `l6_po_godam.csv` нет, длина периода оценки неизвестна: поправка — {ESHCHE}.", ""]
    t += ["Лучший по Шарпу вариант из всех попыток выглядит хорошо отчасти случайно. Оценка: если истинный Шарп равен нулю, "
          f"годовой Шарп, оценённый по периоду в {F.fmt(T, 2)} года (число дат периода оценки / {DNEJ_V_GODU}), имеет разброс "
          "σ = √((1 + SR²/2) / T), при SR = 0 это 1/√T. Ожидаемый максимум из N независимых оценок "
          "E[max] ≈ σ·((1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))), γ = 0,5772 (постоянная Эйлера); вероятность получить Шарп не "
          "ниже наблюдаемого хотя бы у одной из N попыток — 1 − Φ(наблюдаемый / σ)^N. **Варианты зависимы (общая сетка, общие "
          "бумаги), поэтому это оценка сверху по числу попыток, а не точная вероятность.**", ""]
    st = []
    for s in C.STRATEGII:
        godnye = P.godnye(C.varianty(ctx), s)
        if not godnye:
            st.append([s, str(pop[s]), "нет честных непустых вариантов", "—", "—", "—", "—"])
            continue
        luch = max(godnye, key=lambda v: (v["pokaz"]["sharpe_ew"], -v["krug"], -v["nomer"]))
        sig, em = _beta_max(pop[s], T)
        nabl = float(luch["pokaz"]["sharpe_ew"])
        pr = _verojatnost(nabl, sig, pop[s])
        st.append([s, str(pop[s]), f"{F.fmt(nabl, 3)} ({F.metka(luch)})", F.fmt(sig, 3), F.fmt(em, 3),
                   "выше ожидания при нуле" if nabl > em else "не выше ожидания при нуле",
                   "больше 99,9 %" if pr > 0.999 else F.pct(pr)])
    t += F.tablica(["стратегия", "попыток N", "лучший Шарп среди честных непустых вариантов", "σ при SR = 0", "E[max] при SR = 0",
                    "сравнение", "вероятность такого максимума при нулевом SR"], st)
    return t
