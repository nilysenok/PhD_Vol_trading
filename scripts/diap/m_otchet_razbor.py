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
import m_otchet_glavnoe as G  # noqa: E402
import m_otchet_luchshie as L  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from l9_format import chisl, komissiya  # noqa: E402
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


def _sverka_2_1(ctx, r0, r1):
    """Мера стратегии в 2.1 равна мере в таблице 1 («честный сейчас», `m_pustye_yachejki.csv`) и в разделе 6 («как в диссертации»,
    `m_granicy_ryadom.csv`); расхождение — строка «РАСХОЖДЕНИЕ» (сборщик вернёт код 1)."""
    dop = Decimal("0.000001")
    pust = {x["strategiya"]: x for x in ctx.csv("m_pustye_yachejki.csv") or []}
    gran = {x["strategiya"]: x for x in ctx.csv("m_granicy_ryadom.csv") or [] if x["stroka"].startswith("как в диссертации")}
    plohie, proverki = [], 0
    for s in C.STRATEGII:
        m1, m0 = _mera_iz_pokazatelej(ctx, s, r1[s]), _mera_iz_pokazatelej(ctx, s, r0[s])
        if s in pust:
            proverki += 1
            if abs(m1 - _mera_iz_pokazatelej(ctx, s, pust[s])) > dop:
                plohie.append(f"{s}: мера «честного сейчас» в 2.1 {F.pct(m1)}, в таблице 1 {F.pct(_mera_iz_pokazatelej(ctx, s, pust[s]))}")
        if s in gran:
            proverki += 1
            if abs(m0 - C.D(gran[s]["mera_strategii"])) > dop:
                plohie.append(f"{s}: мера «как в диссертации» в 2.1 {F.pct(m0)}, в разделе 6 {F.pct(gran[s]['mera_strategii'])}")
    if plohie:
        return ["РАСХОЖДЕНИЕ меры стратегии между 2.1, таблицей 1 и разделом 6: " + "; ".join(plohie) + ".", ""]
    return [f"Сверка: мера каждой стратегии в этой таблице, в таблице 1 и в разделе 6 равна (проверок: {proverki})."] + [""]


def _chestnyj_sejchas_i_baza(ctx, r1):
    """Почему «честный сейчас» (ступенчатый отбор исходного кода) и база кругов (полная сетка движка) — разные числа."""
    e1 = {s: _stroka_et(ctx, "E1", s) for s in C.STRATEGII}
    if not all(e1.values()):
        return []
    chasti = [f"{s}: Шарп {F.fmt(e1[s]['sharpe_ew'], 3)} против {F.fmt(r1[s]['sharpe_ew'], 3)}, экспозиция "
              f"{F.fmt(e1[s]['ekspoziciya_pct'], 2)} % против {F.fmt(r1[s]['ekspoziciya_pct'], 2)} %, сделок в год "
              f"{F.fmt(e1[s]['sdelok_vhodov_v_god'], 2)} против {F.fmt(r1[s]['sdelok_vhodov_v_god'], 2)}" for s in C.STRATEGII]
    return ["База кругов (полная сетка, движок) и «честный сейчас» (ступенчатый отбор исходного кода) — два способа счёта "
            "одного правила «окно строго до года»: числа разные, знак Шарпа один (нет выше нуля). Слева — база, справа — «честный "
            "сейчас»: " + "; ".join(chasti) + ".", ""]


def _vyvod_2_1(ctx, r0, r1):
    """Вывод 2.1 строится на числах: окно включает год → Шарп; окно до года → Шарп (и на полной сетке); первая планка в довод не идёт."""
    znak = all(C.D(r0[s]["sharpe_ew"]) > 0 >= C.D(r1[s]["sharpe_ew"]) for s in C.STRATEGII)
    e1 = {s: _stroka_et(ctx, "E1", s) for s in C.STRATEGII}
    po = lambda r, s: F.fmt(r[s]["sharpe_ew"], 3)  # noqa: E731
    chisla = (f"окно включает год → Шарп {po(r0, 'S5')} и {po(r0, 'S6')}; окно до года → {po(r1, 'S5')} и {po(r1, 'S6')}"
              + (f" (и {po(e1, 'S5')} / {po(e1, 'S6')} на полной сетке)" if all(e1.values()) else ""))
    p = P.para(C.varianty(ctx))
    pl = P.planka_dostignutaya(C.varianty(ctx))
    t = "**Вывод:** " + (f"довод строится на числах: {chisla}. " if znak else
                         f"знак Шарпа при смене окна не меняется одинаково у обеих стратегий ({chisla}). ")
    if p and pl != "нет":
        t += (f"Первая планка у лучшей пары (S5 — {p['S5']['vhodov']} входов, S6 — {p['S6']['vhodov']} входов) в довод не идёт: "
              "она взята при отборе по самим годам 2022–2025.")
    else:
        t += "Планка П0 ни одной парой честных вариантов не взята."
    return t


def p1_okno(ctx):
    t = ["### 2.1. Окно и критерий исходного кода", ""]
    r0 = {s: _stroka_et(ctx, "V0", s) for s in C.STRATEGII}
    r1 = {s: _stroka_et(ctx, "V1", s) for s in C.STRATEGII}
    if not all(r0.values()) or not all(r1.values()):
        return t + [_net(ctx, "m_etalony.csv"), ""]
    t.append("Данные цен начинаются 09.06.2014; первые 200 баров — прогрев индикаторов (толкование Д-008): параметры каждой бумаги "
             "выбираются по расширяющемуся окну с начала данных. Исходный код выбирает параметры года Y по окну, которое "
             "заканчивается 1 января Y+1, то есть включает сам год Y (`M1_OTCHET.md`, раздел 1). Критерий выбора — Шарп чистой "
             f"доходности при комиссии отбора {komissiya('COMM_ISHODNAYA')} % за сторону. Ниже — те же правила и одна и та же "
             "ключевая ставка, различается только окно. Мера — мера стратегии (наибольшее из шести отклонений этой стратегии), "
             "а не мера пары.")
    t.append("")
    st = []
    for s in C.STRATEGII:
        st.append([s, "окно включает год (как в диссертации)", F.fmt(r0[s]["sharpe_ew"], 3), F.pct(_mera_iz_pokazatelej(ctx, s, r0[s]))])
        st.append([s, "окно строго до года (честный сейчас)", F.fmt(r1[s]["sharpe_ew"], 3), F.pct(_mera_iz_pokazatelej(ctx, s, r1[s]))])
    t += F.tablica(["стратегия", "окно отбора", "Шарп", "мера стратегии"], st)
    t.append(_vyvod_2_1(ctx, r0, r1))
    problemy = [x for x in _sverka_2_1(ctx, r0, r1) if "РАСХОЖДЕНИЕ" in x]  # «всё сошлось» — в приложении
    return t + [""] + problemy


def sverka_2_1(ctx):
    """Приложение: сверка меры стратегии в 2.1 с таблицей 1 и разделом 6; сравнение базы кругов и «честного сейчас» (дано в примечании к
    таблице 1 в основном отчёте, здесь — по показателям); нет таблиц этапа — явная строка."""
    r0 = {s: _stroka_et(ctx, "V0", s) for s in C.STRATEGII}
    r1 = {s: _stroka_et(ctx, "V1", s) for s in C.STRATEGII}
    if not (all(r0.values()) and all(r1.values())):
        return [f"Сверка меры в 2.1: {ESHCHE} (нет `tables/m_etalony.csv`).", ""]
    return _sverka_2_1(ctx, r0, r1) + _chestnyj_sejchas_i_baza(ctx, r1)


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
           F.fmt(r["mesto_vybrannoj_po_proshlomu_v_godu"], 3), F.fmt(r["sovpadenie_desyatok"], 1),
           F.fmt(r["sharp_vybrannoj_v_proshlom"], 2), F.fmt(r["sharp_vybrannoj_v_godu"], 2), F.fmt(r["sharp_luchshej_goda"], 2)]
          for r in sv]
    t += F.tablica(["стратегия", "комиссия отбора (доля)", "Спирмен", "место лучшей года в прошлом ранжировании",
                    "место выбранной по прошлому в ранжировании года", "совпадение десяток", "Шарп выбранной в прошлом",
                    "её Шарп в году", "Шарп лучшей конфигурации года (задним числом)"], st)
    nol = {s: sum(1 for r in ctx.csv("m_ustojchivost_po_bumagam.csv") if r["strategiya"] == s and C.D(r["sovpadenie_desyatok"]) == 0)
           for s in C.STRATEGII}
    vse = {s: sum(1 for r in ctx.csv("m_ustojchivost_po_bumagam.csv") if r["strategiya"] == s) for s in C.STRATEGII}
    ish = [r for r in sv if C.D(r["komissiya"]) == pb[0]]
    t.append("**Вывод:** при исходной комиссии отбора (" + F.fmt(pb[0], 4) + ") Спирмен "
             + ", ".join(f"{r['strategiya']} {F.fmt(r['spirmen'], 3)}" for r in ish)
             + "; десятки не совпали ни разу в "
             + ", ".join(f"{s}: {nol[s]} из {vse[s]}" for s in C.STRATEGII) + " ячеек (бумага × год × комиссия).")
    t += ["", f"**Прямой ответ на пункт 1.4 блока** (насколько параметры, лучшие в году Y, отличаются от лучших до Y, по каждой бумаге): "
          "по рангам — " + "; ".join(
              f"{r['strategiya']}: связь рангов (Спирмен) {F.fmt(r['spirmen'], 3)}, лучшая конфигурация года стояла по прошлому окну на "
              f"{F.fmt(C.D(r['mesto_luchshej_goda_v_proshlom']) * 100, 0)} % сетки (0 % — первое место, 50 % — середина), конфигурация, "
              f"выбранная по прошлому, — на {F.fmt(C.D(r['mesto_vybrannoj_po_proshlomu_v_godu']) * 100, 0)} % сетки года"
              for r in ish) + "; по значениям параметров — "
          + ("см. таблицу ниже." if ctx.csv("m_sovpadenie_parametrov.csv") is not None else
             "не посчитано (таблицы `tables/m_sovpadenie_parametrov.csv` нет: сколько параметров лучшей конфигурации года совпало "
             "с лучшей конфигурацией прошлого окна, не сводилось)."), ""]
    if ctx.csv("m_sovpadenie_parametrov.csv") is not None:
        t += L._tablica_fajla(ctx, "m_sovpadenie_parametrov.csv")
    return t + [f"Таблица по бумагам ({chisl(len(pb[1]), 'строка', 'строки', 'строк')}) — в приложении, раздел П2.", ""]


def p4_po_bumagam(ctx):
    """Приложение: Спирмен, место лучшей года и совпадение десяток по каждой бумаге (исходная комиссия отбора)."""
    pb = _po_bumagam(ctx)
    if pb is None:
        return [_net(ctx, "m_ustojchivost_po_bumagam.csv"), ""]
    razl = len({x[-1] for x in pb[1]}) > 1
    t = [f"По бумагам (исходная комиссия отбора {F.fmt(pb[0], 4)}; среднее по годам 2022–2025"
         + ("" if razl else f", по {pb[1][0][-1]} годам у каждой бумаги") + "):", ""]
    return t + F.tablica(["стратегия", "бумага", "Спирмен", "место лучшей года в прошлом ранжировании", "совпадение десяток"]
                         + (["лет в среднем"] if razl else []), pb[1] if razl else [x[:-1] for x in pb[1]])


def _mediana_po_godam(ctx, s, pole):
    rows = ctx.csv("m_sdelki_konfiguracij.csv") or []
    res = {}
    for g in sorted({r["god"] for r in rows if r["strategiya"] == s}):
        res[g] = statistics.median(float(r[pole]) for r in rows if r["strategiya"] == s and r["god"] == g)
    return res


def p5_po_godam(ctx):
    """Приложение: по годам — дней окна, входов на окне и в самом году (медианы по 17 бумагам) для каждой стратегии."""
    if not ctx.csv("m_sdelki_konfiguracij.csv"):
        return [_net(ctx, "m_sdelki_konfiguracij.csv"), ""]
    t = []
    for s in C.STRATEGII:
        dn, ok, gd, ds = (_mediana_po_godam(ctx, s, p) for p in
                          ("dnej_okna", "okno_mediana", "god_mediana", "desyatka_proshlogo_vhodov_mediana"))
        t += F.tablica([f"{s}: год", "дней окна", "входов на окне, медиана по конфигурациям", "входов в самом году, медиана",
                        "входов на окне у выбранной десятки, медиана"],
                       [[g, F.fmt(dn[g], 0), F.fmt(ok[g], 1), F.fmt(gd[g], 1), F.fmt(ds[g], 1)] for g in dn])
    return t


def p5_sdelki(ctx):
    t = ["### 2.5. Число сделок и хватает ли их для отбора", ""]
    vyv, kon, gran = ctx.csv("m_sdelki_vyvod.csv"), ctx.csv("m_sdelki_konfiguracij.csv"), ctx.csv("m_nizhnyaya_granica.csv")
    if not (vyv and kon and gran):
        return t + [_net(ctx, "m_sdelki_vyvod.csv, m_sdelki_konfiguracij.csv и m_nizhnyaya_granica.csv"), ""]
    t.append("Вход — открытие позиции из нуля; числа — медианы по 17 бумагам; окно отбора — все данные до 1 января года. "
             "Таблицы по годам — в приложении, раздел П2.")
    t.append("")
    st, vyvody = [], []
    for s in C.STRATEGII:
        v = next(r for r in vyv if r["strategiya"] == s)
        q = next(r for r in gran if r["strategiya"] == s and r["pokazatel"] == "sharpe_ew")
        iqr = C.D(q["q75"]) - C.D(q["q25"])
        se = C.D(v["se_sharpe_goda_iid"])
        st.append([s, F.pct(v["dolya_konf_menshe_5"]), F.pct(v["dolya_konf_menshe_20"]),
                   F.fmt(v["vhodov_desyatki_proshlogo_mediana"], 1), F.fmt(v["se_sharpe_na_sdelku"], 2), F.fmt(se, 3),
                   F.fmt(iqr, 3), F.fmt(se / iqr, 2)])
        vyvody.append(f"{s}: **{hvataet(se, iqr)}** — ошибка оценки Шарпа на окне {F.fmt(se, 3)} "
                      f"{'меньше' if se < iqr else 'не меньше'} межквартильного разброса Шарпа между конфигурациями {F.fmt(iqr, 3)}")
    t += F.tablica(["стратегия", "доля конфигураций с менее чем 5 входами на окне", "…с менее чем 20", "входов у десятки, медиана",
                    "ошибка Шарпа на сделку", "ошибка оценки Шарпа на окне (независимые дни)",
                    "разброс Шарпа между конфигурациями (q75 − q25)", "ошибка / разброс"], st)
    t += ["**Правило вывода (записано здесь, слово выводит код):** сделок на окне «не хватает», если ошибка оценки Шарпа "
          "конфигурации на окне не меньше межквартильного разброса Шарпа между конфигурациями (q75 − q25); иначе — «хватает».", ""]
    return t + [_vsego_sdelok_s5(ctx), "", "**Вывод (сравнение посчитано по таблицам):** " + "; ".join(vyvody) + ".", "", _svyaz_s_2_4(ctx), ""]


def hvataet(oshibka, razbros):
    """«не хватает», если ошибка оценки не меньше межквартильного разброса; иначе «хватает»."""
    return "не хватает" if oshibka >= razbros else "хватает"


def _vsego_sdelok_s5(ctx):
    """Пункт 1.5 блока: общее число сделок (входов из нуля) S5 за 2022–2025 — напечатанный вариант, «честный сейчас», база кругов."""
    svod = {r["variant"]: r for r in ctx.csv("l7_svod.csv") or [] if r["strategiya"] == "S5" and r["period"] == "P1"}
    baza = next((v for v in C.varianty(ctx) if v["krug"] == 1 and v["nomer"] == 1 and v["strategiya"] == "S5"), None)
    chasti = []
    if "V0" in svod:
        chasti.append(f"напечатанный вариант (окно включает год) — {F.fmt(svod['V0']['sdelok_vhodov'], 0)}")
    if "V1" in svod:
        chasti.append(f"«честный сейчас» (ступенчатый отбор исходного кода) — {F.fmt(svod['V1']['sdelok_vhodov'], 0)}")
    if baza:
        chasti.append(f"база кругов (круг 1, № 01, движок) — {baza['vhodov']}")
    return ("**Всего входов S5 за 2022–2025 (17 бумаг вместе):** " + "; ".join(chasti) + "." if chasti
            else f"Общее число сделок S5 за период: {ESHCHE}.")


def _svyaz_s_2_4(ctx):
    """Связь вывода «хватает» с 2.4: хватает ли сделок, чтобы различать конфигурации, и предсказывает ли отбор год — разное."""
    sv = [r for r in ctx.csv("m_ustojchivost_svodka.csv") or []]
    if not sv:
        return ""
    kom = max(C.D(r["komissiya"]) for r in sv)
    ish = [r for r in sv if C.D(r["komissiya"]) == kom]
    return ("«Хватает» по этому правилу значит лишь, что различия между конфигурациями на окне крупнее шума их оценки. Предсказывает "
            "ли отбор по окну сам год, показывает 2.4: при комиссии отбора " + F.fmt(kom, 4) + " Спирмен "
            + ", ".join(f"{r['strategiya']} {F.fmt(r['spirmen'], 3)}" for r in ish) + ", совпадение десяток лучших по прошлому и по "
            "году " + ", ".join(f"{r['strategiya']} {F.fmt(r['sovpadenie_desyatok'], 1)} из 10" for r in ish) + ".")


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
    t.append("Попытки по стратегиям (пары отдельными попытками не считаются, Д-010 п. 3): " + G.stroka_popytok(pop) + ". Строка "
             f"круга 0 содержит обе стратегии и считается попыткой каждой, поэтому сумма по стратегиям "
             f"({pop['vsego']['S5']} + {pop['vsego']['S6']} = {pop['vsego']['S5'] + pop['vsego']['S6']}) больше числа строк реестра "
             f"({pop['strok']}). В поправку идёт число честных попыток; нечестные строки круга 0 в неё не входят.")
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
        n, n_raz = pop["chestnyh"][s], pop["razlichnyh"][s]
        if not godnye:
            st.append([s, str(n), "нет честных непустых вариантов", "—", "—", "—", "—", "—"])
            continue
        luch = max(godnye, key=lambda v: (v["pokaz"]["sharpe_ew"], -v["krug"], -v["nomer"]))
        sig, em = _beta_max(n, T)
        nabl = float(luch["pokaz"]["sharpe_ew"])
        pr, pr_raz = _verojatnost(nabl, sig, n), _verojatnost(nabl, sig, n_raz)
        st.append([s, f"{n} (различных {n_raz})", f"{F.fmt(nabl, 3)} ({F.metka(luch)})", F.fmt(sig, 3), F.fmt(em, 3),
                   "выше ожидания при нуле" if nabl > em else "не выше ожидания при нуле",
                   "больше 99,9 %" if pr > 0.999 else F.pct(pr), "больше 99,9 %" if pr_raz > 0.999 else F.pct(pr_raz)])
    t += F.tablica(["стратегия", "честных попыток N", "лучший Шарп среди честных непустых вариантов", "σ при SR = 0", "E[max] при SR = 0",
                    "сравнение", "вероятность такого максимума при нулевом SR (N честных попыток)",
                    "то же при N различных по результату"], st)
    return t
