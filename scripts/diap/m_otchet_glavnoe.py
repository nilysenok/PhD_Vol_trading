"""M5/M6b/M8b: разделы 0 («Главное»), 1 («Таблица владельца»), 3 («Правило меры и планки» — кратко; цитаты журнала — в приложении) и
11 («Что не сделано; как пересобрать») отчёта по честному варианту. Первая строка «Главного» — прямой ответ (из таблиц, `m_itog_fakty`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog_fakty as K  # noqa: E402
import m_itog_podhod as PH  # noqa: E402
import m_itog_vesa as VS  # noqa: E402
import m_itog_znachit as Z  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_sdelki as SD  # noqa: E402
import m_otchet_vyvody as V  # noqa: E402
from l9_format import chisl  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

_USTOJCH = ["m_ustojch_gody.csv", "m_ustojch_bez_bumagi.csv", "m_ustojch_sdvig.csv", "m_ustojch_butstrap.csv", "m_ustojch_ispolnenie.csv"]
_NEOBYAZ = [("m_validaciya.csv", "проверка вариантов на 2018–2021"), ("m_vybor_po_validacii.csv", "файл выбора по проверке"),
            ("m_luchshij_parametry.csv", "полный состав ансамблей"), ("m_period2.csv", "второй период 2022 — 03.02.2026"),
            ("m_hvost.csv", "хвост 05.01–03.02.2026"), ("m_pustye_yachejki.csv", "ячейки «честный сейчас»"),
            ("m_sovpadenie_parametrov.csv", "совпадение значений параметров лучшей конфигурации года с лучшей прошлого окна (п. 1.4)"),
            ("m_ustojch_sdelki.csv", "доля дохода от одной крупнейшей сделки (признак «формально»)")]


def _za_schet(vs, v):
    """Показатель с наибольшим снижением отклонения против базы (круг 1, № 01) той же стратегии."""
    baza = next((b for b in vs if b["krug"] == 1 and b["nomer"] == 1 and b["strategiya"] == v["strategiya"]), None)
    if not baza or baza is v:
        imya, o = P.naibolshee_otklonenie(v)
        return f"это сама база: отклонение {F.pct(o)}"
    p = max(C.POKAZ, key=lambda q: baza["otkl"][q] - v["otkl"][q])
    return (f"против базы мера {F.pct(baza['mera'])} → {F.pct(v['mera'])}; сильнее всего снизилось отклонение по показателю "
            f"«{C.NAZV[p]}»: {F.pct(baza['otkl'][p])} → {F.pct(v['otkl'][p])}")


def _stroka_pary(p, vs):
    if not p:
        return "нет: у одной из стратегий нет честного непустого варианта"
    chasti = []
    for s in C.STRATEGII:
        v = p[s]
        imya, o = P.naibolshee_otklonenie(v)
        chasti.append(f"{s} — {F.metka(v)} ({F.opisanie_slovami(v)}; мера {F.pct(v['mera'])} задана показателем "
                      f"«{C.NAZV[imya]}»; {_za_schet(vs, v)})")
    return f"мера пары {F.pct(p['mera'])}: " + "; ".join(chasti)


def stroka_popytok(pop):
    """Пункт «Число попыток» (честные на тестовом периоде; различные по результату; всего; что вошло и что нет) — по реестру."""
    if not pop:
        return f"реестра нет — {F.ESHCHE}."
    ch, rz, vs_ = pop["chestnyh"], pop["razlichnyh"], pop["vsego"]
    return (f"честных попыток на тестовом периоде 2022–2025: S5 — {ch['S5']}, S6 — {ch['S6']}; из них различных по результату "
            f"(показатели, совпавшие до 6 знаков, считаются одной): S5 — {rz['S5']}, S6 — {rz['S6']}. Всего строк реестра "
            f"{pop['strok']}; по стратегиям с нечестными строками круга 0: S5 — {vs_['S5']}, S6 — {vs_['S6']}. Вошли: строка круга 0 "
            f"с честным окном ({pop['krug0_chestnyh']}) и все варианты кругов 1 и далее; не вошли: "
            f"{chisl(pop['nechestnyh'], 'нечестная строка', 'нечестные строки', 'нечестных строк')} круга 0 (потолки задним числом и "
            "окно, включающее год: выбраны по самому тесту, в результат не идут)")


def _stroka_shapra(vs, pop):
    """Знаменатели «Шарп выше нуля»: честные непустые варианты; откуда они взяты (согласовано с числом честных попыток)."""
    chasti = []
    for s in C.STRATEGII:
        vse = [v for v in vs if v["strategiya"] == s and v["chestnyj"]]
        g = P.godnye(vs, s)
        x = f"{s} — {sum(1 for v in g if v['sharpe_vyshe'])} из {len(g)}"
        if pop:
            x += (f" (из {pop['chestnyh'][s]} честных попыток не вошли: строка круга 0 с честным окном — {pop['krug0_chestnyh']}, "
                  f"пустых вариантов — {len(vse) - len(g)})")
        chasti.append(x)
    return "; ".join(chasti)


def _punkt_vybora(ctx, vyb):
    if not (vyb and vyb["mera"] is not None):
        return f"5. **Выбран по годам 2018–2021:** {ESHCHE}."
    sv = "; ".join(f"{s} — {F.metka(vyb[s])} ({F.opisanie_slovami(vyb[s])}; Шарп 2018–2021 {F.fmt(vyb[s]['val_sharpe'], 3)}; на "
                   f"2022–2025 Шарп {F.fmt(vyb[s]['pokaz']['sharpe_ew'], 3)}, мера {F.pct(vyb[s]['mera'])})" for s in C.STRATEGII)
    return (f"5. **Выбран по годам 2018–2021:** {sv}; пара — мера {F.pct(vyb['mera'])}, "
            f"{P.tekst_planki(vyb['planka'], vyb['S5'], vyb['S6'])}. " + V.fraza_vybora(ctx) + " (раздел 8).")


def glavnoe(ctx):
    vs = C.varianty(ctx)
    itog = P.itog_krugov(ctx)
    p = P.para(vs)
    vyb = P.vybor_po_validacii(ctx)
    k, sost, zam = P.schet(ctx, itog)
    pop = C.popytki(ctx)
    cel = C.celi(ctx)
    t = ["## 0. Главное", "", "1. " + K.zagolovok_otveta(ctx), "   - " + K.pryamoj_otvet(ctx),
         f"   - Правило признака «формально». {K.PRAVILO_FORMALNO}",
         f"   - Лучшая по мере пара: {P.tekst_planki(p['planka'], p['S5'], p['S6']) if p else 'не определена'}; всего посчитано "
         f"{chisl(len(itog), 'круг', 'круга', 'кругов')}.",
         "2. **По существу** (только варианты с экспозицией не меньше половины цели: отказ от торговли не читается как приближение к "
         "цели): " + K.stroka_po_sushchestvu(ctx),
         "3. **Что следует для подхода A (факты из таблиц; решений за владельца нет):**", "   - " + PH.DVA_SMYSLA]
    t += ["   - " + x for x in PH.vyvod_a(ctx)] + ["   - " + y for y in Z.chto_znachit(ctx)[-1:]]
    t += [f"4. **Лучшая мера пары:** {_stroka_pary(p, vs)}.", _punkt_vybora(ctx, vyb), "6. **Число попыток:** " + stroka_popytok(pop) + ".",
          "7. **Мера ниже 100 % и Шарп выше нуля — один факт:** " + K.odin_fakt_mera_i_sharpe(ctx) + " Знаменатели — честные непустые варианты: "
          + _stroka_shapra(vs, pop) + ".",
          "   - Масштаб: у варианта без единой сделки мера ровно 100 %; обратное неверно: ровно 100 % может дать и торгующий вариант."]
    t += ["   - " + x for x in V.masshtab(vs, cel)]
    t += ["8. **Веса:** " + K.stroka_vesa(ctx, p["S5"] if p else None), "   - " + VS.ogovorka(ctx)]
    t.append("9. **Сколько сделано:** " + PH.skolko_sdelano(ctx) + " Улучшение — снижение лучшей меры пары не меньше чем на 1 п.п. "
             "(счёт — по `tables/m_pary.csv`, правило Д-010).")
    t.append("10. Числа этого отчёта получены подбором на тех же годах 2022–2025, по которым выбирался лучший вариант (не вне выборки); "
             "честная половина — раздел 8.")
    return t + [""]


def _kolonka_chestnyj_sejchas(ctx, s):
    rows = ctx.csv("m_pustye_yachejki.csv")
    r = next((x for x in rows or [] if x["strategiya"] == s), None)
    if not r:
        return None
    return {p: C.D(r[p]) for p in C.POKAZ}


def _kolonka(pk, cel, s, val=None):
    """Ячейки колонки: шесть показателей, мера, «Шарп выше нуля», Шарп 2018–2021; pk — словарь показателей или None."""
    if pk is None:
        return [F.ESHCHE] * (len(C.POKAZ) + 3)
    mera = max(C.otklonenie(pk[q], cel[(s, q)]) for q in C.POKAZ)
    return [F.pok(q, pk[q]) for q in C.POKAZ] + [F.pct(mera), F.da(pk["sharpe_ew"] > 0), F.fmt(val, 3) if val is not None else "—"]


def _chisla_vladelca(ctx):
    """Числа владельца из блока: «честный сейчас» Шарп при ряде ставки диссертации (`l7_svod.csv`, V1, период печати) — рядом с таблицей."""
    svod = {r["strategiya"]: r for r in ctx.csv("l7_svod.csv") or [] if r["variant"] == "V1" and r["period"] == "P1"}
    if not all(s in svod for s in C.STRATEGII):
        return f"Числа владельца для «честного сейчас» при ряде ставки диссертации: {ESHCHE} (нет строк V1 в `tables/l7_svod.csv`)."
    a = {s: F.fmt(svod[s]["sharpe_ew_ryad_dissertacii"], 3) for s in C.STRATEGII}
    b = {s: F.fmt(svod[s]["sharpe_ew"], 3) for s in C.STRATEGII}
    return (f"Числа владельца из блока («честный сейчас»: Шарп S5 {a['S5']} и S6 {a['S6']}) — при ряде ставки диссертации; в таблице — "
            f"при ключевой ставке по датам вступления в силу: {b['S5']} и {b['S6']} (`tables/l7_svod.csv`, вариант «окно строго до года», "
            "период печати; остальные пять показателей от ставки не зависят).")


def _primechanie_k_tablice(ctx, vs):
    """Пояснение к таблице 1: что такое «честный сейчас», чем оно отличается от базы кругов (числами из таблиц), числа владельца."""
    baza = {s: next((v for v in vs if v["krug"] == 1 and v["nomer"] == 1 and v["strategiya"] == s), None) for s in C.STRATEGII}
    ch = {s: _kolonka_chestnyj_sejchas(ctx, s) for s in C.STRATEGII}
    cel = C.celi(ctx)
    t = ["«Честный сейчас» — вариант «параметры года только по данным до года» (ступенчатый отбор исходного кода, ключевая ставка); "
         "заполнен по `tables/m_pustye_yachejki.csv`. " + _chisla_vladelca(ctx) + " Лучший по мере выбран по 2022–2025 — это подгонка; "
         "выбранный по 2018–2021 — оценка ближе к честной, но не чистая (раздел 8); его Шарп на годах подбора показан в нижней строке."]
    if all(baza.values()) and all(ch.values()):
        chasti = []
        for s in C.STRATEGII:
            m = max(C.otklonenie(ch[s][q], cel[(s, q)]) for q in C.POKAZ)
            chasti.append(f"{s}: мера «честного сейчас» {F.pct(m)}, мера базы {F.pct(baza[s]['mera'])}")
        t.append("База кругов (круг 1, № 01) считается по полной сетке движка, «честный сейчас» — ступенчатым отбором исходного "
                 f"кода; это два способа счёта одного правила, поэтому числа разные ({'; '.join(chasti)}). Они различаются по "
                 "составу сделок, не по знаку Шарпа (`M1_OTCHET.md`, раздел 4).")
    return t + [""]


def _stroka_vesov(ctx, p, vyb):
    """Строка таблицы 1: Шарп S5 при весах, обратных волатильности (схема печати); у S6 веса равные и в печати."""
    w = K.vesa(ctx, None)
    ch = F.fmt(w["chestnyj"][0], 3) if w["chestnyj"] else ESHCHE
    ov = lambda v: (F.fmt(v["sharpe_ov"], 3) if v and v["sharpe_ov"] is not None else ESHCHE)  # noqa: E731
    return ["Шарп S5 при весах, обратных волатильности (схема печати; у S6 веса равные)", "—", ch, ov(p["S5"] if p else None),
            ov(vyb["S5"] if vyb else None), "—", "—", "—", "—"]


def razdel1(ctx):
    t = ["## 1. Таблица владельца: шесть показателей по S5 и S6", ""]
    vs = C.varianty(ctx)
    cel = C.celi(ctx)
    p = P.para(vs)
    vyb = P.vybor_po_validacii(ctx)
    zag, kol = ["показатель"], []
    for s in C.STRATEGII:
        luch = p[s] if p else None
        vy = vyb[s] if vyb else None
        zag += [f"{s}: цель", f"{s}: честный сейчас (отбор исходного кода, окно до года)",
                f"{s}: лучший по мере" + (f" ({F.metka(luch)})" if luch else ""),
                f"{s}: выбран по 2018–2021" + (f" ({F.metka(vy)})" if vy else "")]
        kol += [[F.pok(q, cel[(s, q)]) for q in C.POKAZ] + [F.pct(0), "—", "—"],
                _kolonka(_kolonka_chestnyj_sejchas(ctx, s), cel, s),
                _kolonka(luch["pokaz"], cel, s, luch["val_sharpe"]) if luch else ["нет непустых"] * 9,
                _kolonka(vy["pokaz"], cel, s, vy["val_sharpe"]) if vy else _kolonka(None, cel, s)]
    st = [[C.NAZV[q]] + [k[i] for k in kol] for i, q in enumerate(C.POKAZ)]
    st += [["мера стратегии (наибольшее отклонение)"] + [k[6] for k in kol], ["Шарп выше нуля"] + [k[7] for k in kol],
           ["Шарп 2018–2021 (годы подбора)"] + [k[8] for k in kol], _stroka_vesov(ctx, p, vyb),
           VS.stroka_tablicy(ctx, p, vyb) + ["—"] * 4]
    t += F.tablica(zag, st)
    return t + _primechanie_k_tablice(ctx, vs)


def razdel3(ctx):
    """Правило меры и планок кратко: пороги и остановка берутся из констант сборщика; дословные цитаты журнала — в приложении."""
    por = ", ".join(f"{n} — не больше {int(t * 100)} %" for t, n in reversed(P.PORIGI))
    return ["## 3. Правило меры и планки", "",
            "Правило записано до счёта (Д-008, 04.12.2026), уточнено до кругов 2 и 3 (Д-010, Д-011) и дополнено Д-012…Д-015; дословные "
            "цитаты журнала — в приложении (раздел П1). Коротко: мера варианта — наибольшее из двенадцати отклонений |значение − цель| / "
            f"|цель| по шести показателям S5 и S6; планки по порядку: П0 — Шарп обеих стратегий выше нуля; {por}. Остановка: П5 либо "
            f"{chisl(P.KRUGOV_BEZ_UL, 'круг', 'круга', 'кругов')} подряд без улучшения лучшей меры пары (улучшение — снижение не меньше "
            f"{int(P.SHAG_UL * 100)} п.п.). Вариант без единого входа лучшим не считается.", ""]


def ne_sdelano(ctx):
    """Что не посчитано (необязательные таблицы и таблицы устойчивости, которых нет)."""
    net = [f"{o} (`tables/{f}`)" for f, o in _NEOBYAZ if ctx.csv(f) is None]
    net += [f"устойчивость лучшего варианта (`tables/{f}`)" for f in _USTOJCH if ctx.csv(f) is None]
    net += SD.ne_poschitano(ctx)
    if ctx.csv("m_sovpadenie_parametrov.csv") is not None and ctx.csv("m_sovpadenie_parametrov_svodka.csv") is None:
        net.append("сводка совпадения значений параметров (`tables/m_sovpadenie_parametrov_svodka.csv`)")
    rows, vyb = ctx.csv("m_luchshij_po_tikeram.csv"), P.vybor_po_validacii(ctx)
    if rows is not None and vyb:
        bez = [F.metka(vyb[s]) + f", {s}" for s in C.STRATEGII if vyb[s] and not any(
            r["strategiya"] == s and int(r["krug"]) == vyb[s]["krug"] and int(r["nomer"]) == vyb[s]["nomer"] for r in rows)]
        if bez:
            net.append("таблица «по 17 тикерам» для выбранных по 2018–2021 (" + "; ".join(bez) + ": нет строк в `tables/m_luchshij_po_tikeram.csv`)")
    return net


def razdel11(ctx):
    t = ["## 11. Что не сделано; как пересобрать", ""]
    itog = P.itog_krugov(ctx)
    k, sost, _ = P.schet(ctx, itog)
    net = ne_sdelano(ctx)
    t.append("Ещё не посчитано: " + ("; ".join(net) if net else "всё перечисленное в задании посчитано") + ".")
    t.append(f"Круги: {sost}; кругов подряд без улучшения — {k} из {P.KRUGOV_BEZ_UL}. "
             "Веса: оговорка к схеме весов, обратных волатильности, — раздел 0, п. 8. Других схем весов не вводилось (толкование 4, Д-011): "
             "пять показателей из шести — средние по 17 бумагам и от весов не зависят. "
             "Подходы B, C, D не запускались (блок владельца Д-008).")
    t += ["", "Как пересобрать:", "",
          "- `python3 scripts/diap/m_otchet.py` — собрать три файла (итог, основной отчёт, приложение) из таблиц; движок отбора не "
          "запускается; если таблицы расходятся между собой — строка в stderr и код 1;",
          "- `python3 scripts/diap/m_otchet.py --check` — сверить все три файла с пересборкой (расхождение — код 1);",
          "- `python3 -m pytest tests/diap -q -k \"test_m_otchet or test_m_itog\"` — тесты сборщика.", "",
          "Входные файлы с хэшами — в приложении (раздел П6)."]
    return t + [""]
