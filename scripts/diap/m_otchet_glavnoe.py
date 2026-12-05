"""M5: разделы 0 («Главное»), 1 («Таблица владельца»), 3 («Правило меры и планки» — цитата из журнала) и 11 («Что не сделано;
как пересобрать») отчёта по честному варианту."""
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from l9_format import chisl, sha256  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402


def _bez_pustyh(vs):
    return [v for v in vs if v["chestnyj"] and not v["pustoj"]]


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
        chasti.append(f"{s} — {F.metka(v)} ({F.opisanie(v)}; мера {F.pct(v['mera'])} задана показателем «{C.NAZV[imya]}»; "
                      f"{_za_schet(vs, v)})")
    return f"мера пары {F.pct(p['mera'])}: " + "; ".join(chasti)


def glavnoe(ctx):
    vs = C.varianty(ctx)
    itog = P.itog_krugov(ctx)
    p = P.para(vs)
    vyb = P.vybor_po_validacii(ctx)
    k, sost = P.schet_do_ostanovki(itog)
    pop = C.popytki(ctx)
    cel = C.celi(ctx)
    t = ["## 0. Главное", ""]
    t.append(f"1. **Достигнутая планка: {P.PODPIS[P.planka_dostignutaya(vs)]}** (лучшая среди всех пар «вариант S5 × вариант S6» "
             f"за {chisl(len(itog), 'круг', 'круга', 'кругов')}). Планка пары с наименьшей мерой — "
             f"{P.PODPIS[p['planka']] if p else 'не определена'}.")
    t.append(f"2. **Лучшая мера пары:** {_stroka_pary(p, vs)}.")
    if vyb and vyb["mera"] is not None:
        sv = "; ".join(f"{s} — {F.metka(vyb[s])} (Шарп 2018–2021 {F.fmt(vyb[s]['val_sharpe'], 3)}; на 2022–2025 Шарп "
                       f"{F.fmt(vyb[s]['pokaz']['sharpe_ew'], 3)}, мера {F.pct(vyb[s]['mera'])})" for s in C.STRATEGII)
        t.append(f"3. **Выбран по 2018–2021 (без взгляда на тест):** {sv}; пара — мера {F.pct(vyb['mera'])}, {P.PODPIS[vyb['planka']]}.")
    else:
        t.append(f"3. **Выбран по 2018–2021 (без взгляда на тест):** {ESHCHE}.")
    t.append("4. **Число попыток:** " + (f"S5 — {pop['S5']}, S6 — {pop['S6']}; строк реестра {pop['strok']}." if pop
                                       else f"реестра нет — {ESHCHE}."))
    pusto = F.pct(C.otklonenie(Decimal(0), cel[("S5", "sharpe_ew")]), 0)
    t.append(f"5. **Мера {pusto} означает, что стратегия не торгует:** все шесть показателей равны нулю, отклонение каждого от цели — "
             f"{pusto}. Такие («пустые») варианты показаны, но лучшими не считаются.")
    t.append(f"6. **Счёт кругов до остановки:** кругов подряд без улучшения — {k} из {P.KRUGOV_BEZ_UL}; {sost}. "
             "Улучшение — снижение лучшей меры пары не меньше чем на 1 п.п.")
    chasti = []
    for s in C.STRATEGII:
        g = _bez_pustyh([v for v in vs if v["strategiya"] == s])
        chasti.append(f"{s} — {sum(1 for v in g if v['sharpe_vyshe'])} из {len(g)}")
    t.append("7. **Варианты с Шарпом выше нуля** (честные непустые): " + "; ".join(chasti) + ".")
    t.append("8. Числа этого отчёта — на тех же годах 2022–2025, по которым выбирался лучший вариант: подбор и счёт на одних данных, "
             "потолок, а не оценка вне выборки; честная половина — раздел 8.")
    return t + [""]


def _kolonka_chestnyj_sejchas(ctx, s):
    rows = ctx.csv("m_pustye_yachejki.csv")
    r = next((x for x in rows or [] if x["strategiya"] == s), None)
    if not r:
        return None
    return {p: C.D(r[p]) for p in C.POKAZ}


def _kolonka(pk, cel, s):
    """Ячейки колонки: шесть показателей, мера, «Шарп выше нуля»; pk — словарь показателей или None."""
    if pk is None:
        return [F.ESHCHE] * (len(C.POKAZ) + 2)
    mera = max(C.otklonenie(pk[q], cel[(s, q)]) for q in C.POKAZ)
    return [F.pok(q, pk[q]) for q in C.POKAZ] + [F.pct(mera), F.da(pk["sharpe_ew"] > 0)]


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
        kol += [[F.pok(q, cel[(s, q)]) for q in C.POKAZ] + [F.pct(0), "—"],
                _kolonka(_kolonka_chestnyj_sejchas(ctx, s), cel, s),
                _kolonka(luch["pokaz"] if luch else None, cel, s) if luch else ["нет непустых"] * 8,
                _kolonka(vy["pokaz"] if vy else None, cel, s)]
    st = [[C.NAZV[q]] + [k[i] for k in kol] for i, q in enumerate(C.POKAZ)]
    st += [["мера стратегии (наибольшее отклонение)"] + [k[6] for k in kol], ["Шарп выше нуля"] + [k[7] for k in kol]]
    t += F.tablica(zag, st)
    t += ["«Честный сейчас» — вариант «параметры года только по данным до года» (ступенчатый отбор исходного кода, ключевая ставка); "
          "заполнен по `tables/m_pustye_yachejki.csv`. Лучший по мере выбран по 2022–2025 — это подгонка; выбранный по 2018–2021 — "
          "честная оценка (раздел 8). Отклонения вариантов по каждому показателю — в таблицах раздела 4.", ""]
    return t


def _blok(tekst):
    return [("> " + x) if x.strip() else ">" for x in tekst] + [""]


def _tsitata_pravila(lines):
    i = next((j for j, x in enumerate(lines) if x.startswith("### Правило меры")), None)
    if i is None:
        return None
    res = []
    for x in lines[i + 1:]:
        if x.startswith("Толкования") or x.startswith("## "):
            break
        res.append(x)
    return [lines[i].lstrip("# ")] + [x for x in res if x.strip()]


def _tsitata_utochnenij(lines):
    i = next((j for j, x in enumerate(lines) if x.startswith("- Уточнения правила меры")), None)
    if i is None:
        return None
    res = [lines[i][2:]]
    for x in lines[i + 1:]:
        if not x.startswith("  "):
            break
        res.append(x.strip())
    return res


def razdel3(ctx):
    t = ["## 3. Правило меры и планки (дословно из журнала, `docs/plany/diap/ZHURNAL.md`)", ""]
    lines = ctx.zhurnal()
    if lines is None:
        return t + [f"Журнала `docs/plany/diap/ZHURNAL.md` нет: {ESHCHE}.", ""]
    a, b = _tsitata_pravila(lines), _tsitata_utochnenij(lines)
    t += ["**Д-008. Правило меры — записано до счёта:**", ""] + (_blok(a) if a else ["Раздел «Правило меры» в журнале не найден.", ""])
    t += ["**Д-010. Уточнения правила (до счёта круга 2):**", ""] + (_blok(b) if b else ["Раздел «Уточнения правила меры» в журнале не найден.", ""])
    return t


_VHODY = ["celi_chestnyj.csv", "reestr_popytok.csv", "rychagi_vladelca.csv", "ZHURNAL.md"]
_NEOBYAZ = [("m_validaciya.csv", "проверка вариантов на 2018–2021"), ("m_vybor_po_validacii.csv", "файл выбора по проверке"),
            ("m_luchshij_parametry.csv", "полный состав ансамблей"), ("m_period2.csv", "второй период"),
            ("m_hvost.csv", "хвост 2026"), ("m_pustye_yachejki.csv", "ячейки «честный сейчас»")]


def razdel11(ctx):
    t = ["## 11. Что не сделано; как пересобрать", ""]
    net = [f"{o} (`tables/{f}`)" for f, o in _NEOBYAZ if ctx.csv(f) is None]
    if not ctx.spisok_tablic("m_ustojch_*.csv"):
        net.append("устойчивость лучшего варианта (`tables/m_ustojch_*.csv`)")
    itog = P.itog_krugov(ctx)
    k, sost = P.schet_do_ostanovki(itog)
    t.append("Ещё не посчитано: " + ("; ".join(net) if net else "всё перечисленное в задании посчитано") + ".")
    t.append(f"Круги: {sost}; кругов подряд без улучшения — {k} из {P.KRUGOV_BEZ_UL}." + (
        " Устойчивость, второй период и хвост считаются после остановки кругов." if "остановка" not in sost else ""))
    t += ["Подходы B, C, D не запускались (блок владельца Д-008).", "", "Как пересобрать:", "",
          "- `python3 scripts/diap/m_otchet.py` — собрать отчёт из таблиц (движок отбора не запускается);",
          "- `python3 scripts/diap/m_otchet.py --check` — сверить записанный отчёт с пересборкой (расхождение — код 1);",
          "- `python3 -m pytest tests/diap -q -k test_m_otchet` — тесты сборщика.", "",
          "Входные файлы (SHA-256, первые 12 знаков):", ""]
    fajly = [ctx.diap / x for x in _VHODY] + sorted(ctx.tabl.glob("*.csv"))
    t += [f"- `{f.relative_to(ctx.diap)}` — {sha256(f)[:12]}" for f in fajly if f.is_file()]
    return t + [""]
