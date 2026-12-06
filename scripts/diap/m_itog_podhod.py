"""M10b: «Что следует для подхода A» — факты из таблиц (без решений за владельца, в текст диссертации ничего не вносится): пять пунктов
(а)–(д); устойчивость лучшей по мере пары рядом с её Шагом на годах подбора; строка «Сколько сделано»; объяснение слов «мера»,
«формально», «по существу». Каждое число — из таблиц тем же кодом, что и основной отчёт."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog_fakty as K  # noqa: E402
import m_itog_ustojch as U  # noqa: E402
import m_itog_znachit as Z  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_popravka as PK  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from l9_format import chisl  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

DVA_SMYSLA = ("«Верхняя граница задним числом» — лучшие параметры, выбранные по самим годам 2022–2025: граница возможного, в результат не "
              "идёт. «Получено подбором на тех же годах» — число, выбранное по близости к цели на 2022–2025: не оценка вне выборки.")
SLOVA = ["**Мера** — наибольшее отклонение от цели среди шести показателей стратегии; меньше — лучше.",
         "**Формально** — планка взята, но у варианта одна сделка дала больше половины дохода, или меньше 17 входов, или экспозиция меньше "
         "десятой части цели.",
         "**По существу** — среди вариантов с экспозицией не меньше половины цели: так отказ от торговли не читается как приближение к цели."]


def _a_vosproizvedenie(ctx):
    """(а): напечатанные показатели — только при окне отбора, включающем оцениваемый год."""
    v = Z.vosproizvedenie(ctx)
    return v[0].upper() + v[1:] + "; при окне строго до года («честный сейчас»): " + Z.chestnyj_sejchas(ctx)


def _b_tolko_proshloe(ctx):
    """(б): при отборе только по прошлому — сколько вариантов с экспозицией не меньше половины цели дали Шарп выше нуля; выбранный по 2018–2021."""
    ps, vyb, itog, pop = K.po_sushchestvu(ctx), P.vybor_po_validacii(ctx), P.itog_krugov(ctx), C.popytki(ctx)
    chisla = "; ".join(f"{s} — {ps[s]['vyshe']} из {ps[s]['vsego']}" for s in C.STRATEGII)
    nol = all(ps[s]["vyshe"] == 0 for s in C.STRATEGII)
    popyt = (f"{chisl(len(itog), 'круг', 'круга', 'кругов')} и честных попыток S5 — {pop['chestnyh']['S5']}, S6 — {pop['chestnyh']['S6']}"
             if pop else chisl(len(itog), "круг", "круга", "кругов"))
    t = (f"При отборе только по прошлому за {popyt} " + ("ни один вариант с экспозицией не меньше половины цели не дал Шарп выше нуля"
                                                    if nol else "вариантов с экспозицией не меньше половины цели и Шарпом выше нуля")
         + f" ({chisla})")
    if vyb and all(vyb[s] for s in C.STRATEGII):
        t += ("; лучший на годах до теста — " + "; ".join(
            f"{s} {F.metka(vyb[s])} (Шарп 2018–2021 {F.fmt(vyb[s]['val_sharpe'], 3)}) — на тесте Шарп {F.fmt(vyb[s]['pokaz']['sharpe_ew'], 3)}"
            for s in C.STRATEGII))
    else:
        t += f"; лучший на годах до теста: {ESHCHE}"
    return t


def _v_popravka(ctx):
    """(в): лучшие честные Шарпы против ожидаемого максимума при нулевом истинном Шарпе."""
    rows = PK.stroki(ctx)
    if not rows or any(r["luch"] is None for r in rows):
        return f"Поправка на число попыток: {ESHCHE} (нет реестра, `l6_po_godam.csv` или честных непустых вариантов)"
    chasti = [f"{r['s']} — {F.fmt(r['nabl'], 3)} ({F.metka(r['luch'])}) против {F.fmt(r['em'], 3)} при {r['n']} честных попытках "
              f"({'выше' if r['vyshe'] else 'не выше'} ожидания)" for r in rows]
    return ("Поправка на число попыток: лучшие честные Шарпы против ожидаемого максимума при нулевом истинном Шарпе: " + "; ".join(chasti)
            + " (раздел 10; оценка сверху: варианты зависимы)")


def _g_svyaz_i_granicy(ctx):
    """(г): связь прошлого с годом (Спирмен при двух комиссиях отбора) и верхние границы задним числом."""
    sv = ctx.csv("m_ustojchivost_svodka.csv") or []
    pot = ctx.csv("m_potolki.csv") or []
    if not sv:
        return f"Связь прошлого с годом: {ESHCHE} (нет `m_ustojchivost_svodka.csv`)"
    kom = sorted({C.D(r["komissiya"]) for r in sv}, reverse=True)
    sp = "; ".join(f"при комиссии отбора {F.fmt(k * 100, 2)} % " + " и ".join(
        f"{r['strategiya']} {F.fmt(r['spirmen'], 2)}" for r in sv if C.D(r["komissiya"]) == k) for k in kom)
    t = f"Связь прошлого с годом (Спирмен «прошлое — год»): {sp}; десятки лучших по прошлому и по году совпали в среднем {F.fmt(max(C.D(r['sovpadenie_desyatok']) for r in sv), 1)} из 10"

    def gran(prefiks):
        r = {x["strategiya"]: x for x in pot if x["stroka"].startswith(prefiks)}
        return " / ".join(F.fmt(r[s]["sharpe_ew"], 2) for s in C.STRATEGII) if len(r) == 2 else ESHCHE
    return (t + f". Верхние границы задним числом (Шарп S5 / S6): своя конфигурация у каждой бумаги {gran('потолок (а)')}; одна общая "
            f"{gran('потолок (в)')}")


def _d_vtoroj_period(ctx):
    """(д): второй период 2022 — 03.02.2026 у лучшей по мере пары."""
    rows = [r for r in ctx.csv("m_period2.csv") or [] if r["rol"] == "luchshij_po_mere"]
    chasti = []
    for s in C.STRATEGII:
        a = next((r for r in rows if r["strategiya"] == s and r["period"].startswith("печать")), None)
        b = next((r for r in rows if r["strategiya"] == s and r["period"].startswith("период 2")), None)
        if a and b:
            chasti.append(f"{s}, круг {a['krug']}, № {C.nomer_str(a['nomer'])}: Шарп {F.fmt(a['sharpe_ew'], 3)} → {F.fmt(b['sharpe_ew'], 3)}, "
                          f"мера {F.pct(a['mera_strategii'])} → {F.pct(b['mera_strategii'])}")
    if len(chasti) < 2:
        return f"Второй период 2022 — 03.02.2026 у лучшей пары: {ESHCHE} (нет `m_period2.csv`)"
    return "Второй период 2022 — 03.02.2026 у лучшей по мере пары (печать → период 2): " + "; ".join(chasti)


def vyvod_a(ctx):
    """Пять пунктов (а)–(д) «Что следует для подхода A»; список строк без маркера."""
    return [f"(а) {_a_vosproizvedenie(ctx)}", f"(б) {_b_tolko_proshloe(ctx)}", f"(в) {_v_popravka(ctx)}", f"(г) {_g_svyaz_i_granicy(ctx)}",
            f"(д) {_d_vtoroj_period(ctx)}"]


def _imya_min(bb):
    return f", минимум — без {bb['min_bumaga']}" if bb.get("min_bumaga") else ""


def ustojchivost_s_godami_podbora(ctx):
    """Строка итога: «без одной бумаги» с диапазоном и минимумом; рядом — Шарп лучшей по мере пары на 2018–2021 и выбирали бы её по этим годам."""
    vyb = P.vybor_po_validacii(ctx)
    chasti = []
    for rol, nazv, s, v in U.varianty_ustojchivosti(ctx):
        if rol != "luchshij_po_mere":
            continue
        bb = U.bez_bumagi(ctx, rol, v)
        a = (f"без одной торговавшей бумаги выше нуля у {bb['vyshe']} из {bb['torgovavshih']} (Шарп от {F.fmt(bb['min'], 3)} до "
             f"{F.fmt(bb['max'], 3)}{_imya_min(bb)})" if bb and bb["torgovavshih"] else f"без бумаги — {ESHCHE}")
        if v["val_sharpe"] is None:
            b = f"Шарп на 2018–2021 — {ESHCHE}"
        else:
            sel = vyb[s] if vyb else None
            tot = sel is not None and (sel["krug"], sel["nomer"]) == (v["krug"], v["nomer"])
            b = (f"Шарп на 2018–2021 {F.fmt(v['val_sharpe'], 3)}; по годам до теста " + ("этот вариант выбран" if tot else
                 "этот вариант не был бы выбран" + (f" (выбран {F.metka(sel)}: {F.fmt(sel['val_sharpe'], 3)})" if sel else "")))
        chasti.append(f"{s} {F.metka(v)}: {a}; {b}")
    return "- Лучшая по мере пара на годах подбора: " + "; ".join(chasti) + "." if chasti else ""


def skolko_sdelano(ctx):
    """Одна строка: круги, честные попытки, различные по результату, повторы, пустые; мера пары по кругам; счёт до остановки."""
    itog, vs, pop = P.itog_krugov(ctx), C.varianty(ctx), C.popytki(ctx)
    k, sost, zam = P.schet(ctx, itog)
    chest = [v for v in vs if v["chestnyj"]]
    chasti = [f"Кругов: {len(itog)}"]
    if pop:
        chasti.append(f"честных попыток S5 — {pop['chestnyh']['S5']}, S6 — {pop['chestnyh']['S6']} (различных по результату "
                      f"{pop['razlichnyh']['S5']} и {pop['razlichnyh']['S6']})")
    chasti.append("повторов результата: " + ", ".join(f"{s} — {sum(1 for v in chest if v['strategiya'] == s and v['povtor'])}" for s in C.STRATEGII))
    chasti.append("пустых (без единого входа): " + ", ".join(f"{s} — {sum(1 for v in chest if v['strategiya'] == s and v['pustoj'])}"
                                                         for s in C.STRATEGII))
    mery = ", ".join(f"{r['krug']} — {F.pct(r['mera'])}" if r["mera"] is not None else f"{r['krug']} — нет пары" for r in itog)
    chasti.append(f"мера пары по кругам (лучшая в круге): {mery}")
    chasti.append(f"кругов подряд без улучшения — {k} из {P.KRUGOV_BEZ_UL} ({sost})")
    return "; ".join(chasti) + "." + (f" {zam}." if zam else "")
