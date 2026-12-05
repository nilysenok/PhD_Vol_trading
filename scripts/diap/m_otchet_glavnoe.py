"""M5/M6b: разделы 0 («Главное»), 1 («Таблица владельца»), 3 («Правило меры и планки» — цитаты из журнала) и 11 («Что не
сделано; как пересобрать») отчёта по честному варианту."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_vyvody as V  # noqa: E402
from l9_format import chisl, sha256  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402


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
        return f"реестра нет — {ESHCHE}."
    ch, rz, vs_ = pop["chestnyh"], pop["razlichnyh"], pop["vsego"]
    return (f"честных попыток на тестовом периоде 2022–2025: S5 — {ch['S5']}, S6 — {ch['S6']}; из них различных по результату "
            f"(показатели, совпавшие до 6 знаков, считаются одной): S5 — {rz['S5']}, S6 — {rz['S6']}. Всего строк реестра "
            f"{pop['strok']}; по стратегиям с нечестными строками круга 0: S5 — {vs_['S5']}, S6 — {vs_['S6']}. Вошли: строка круга 0 "
            f"с честным окном (E1: {pop['krug0_chestnyh']}) и все варианты кругов 1 и далее; не вошли: "
            f"{chisl(pop['nechestnyh'], 'нечестная строка', 'нечестные строки', 'нечестных строк')} круга 0 (потолки задним числом и "
            "окно, включающее год: выбраны по самому тесту, в результат не идут)")


def _stroka_shapra(vs, pop):
    """Пункт «Варианты с Шарпом выше нуля» и откуда взят знаменатель (согласован с числом честных попыток)."""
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


def glavnoe(ctx):
    vs = C.varianty(ctx)
    itog = P.itog_krugov(ctx)
    p = P.para(vs)
    vyb = P.vybor_po_validacii(ctx)
    k, sost = P.schet_do_ostanovki(itog)
    pop = C.popytki(ctx)
    cel = C.celi(ctx)
    lsh = P.luchshie_po_sharpu(vs)
    t = ["## 0. Главное", ""]
    t.append(f"1. **Достигнутая планка** (лучшая среди всех пар «вариант S5 × вариант S6» за "
             f"{chisl(len(itog), 'круг', 'круга', 'кругов')}): {P.tekst_planki(P.planka_dostignutaya(vs), lsh['S5'], lsh['S6'], vsego=True)}. "
             f"Пара с наименьшей мерой: {P.tekst_planki(p['planka'], p['S5'], p['S6']) if p else 'не определена'}.")
    t.append(f"2. **Лучшая мера пары:** {_stroka_pary(p, vs)}.")
    if vyb and vyb["mera"] is not None:
        sv = "; ".join(f"{s} — {F.metka(vyb[s])} ({F.opisanie_slovami(vyb[s])}; Шарп 2018–2021 {F.fmt(vyb[s]['val_sharpe'], 3)}; на "
                       f"2022–2025 Шарп {F.fmt(vyb[s]['pokaz']['sharpe_ew'], 3)}, мера {F.pct(vyb[s]['mera'])})" for s in C.STRATEGII)
        t.append(f"3. **Выбран по 2018–2021 (годы подбора; тест не смотрели):** {sv}; пара — мера {F.pct(vyb['mera'])}, "
                 f"{P.tekst_planki(vyb['planka'], vyb['S5'], vyb['S6'])}. Оценка ближе к честной, но не чистая: набор кандидатов "
                 "составлен по результатам теста, а Шарп выбранного — наибольший из просмотренных на тех же годах (раздел 8).")
    else:
        t.append(f"3. **Выбран по 2018–2021 (годы подбора; тест не смотрели):** {ESHCHE}.")
    t.append("4. **Число попыток:** " + stroka_popytok(pop) + ".")
    t.append("5. **Масштаб (честные торгующие варианты и вариант без сделок).** У варианта без единой сделки мера ровно 100 %; "
             "обратное неверно: ровно 100 % может дать и торгующий вариант.")
    t += ["   - " + x for x in V.masshtab(vs, cel)]
    t.append(f"6. **Счёт кругов до остановки:** кругов подряд без улучшения — {k} из {P.KRUGOV_BEZ_UL}; {sost}. "
             "Улучшение — снижение лучшей меры пары не меньше чем на 1 п.п.")
    t.append("7. **Варианты с Шарпом выше нуля** (честные непустые): " + _stroka_shapra(vs, pop) + ".")
    t.append("8. Числа этого отчёта — на тех же годах 2022–2025, по которым выбирался лучший вариант: подбор и счёт на одних данных, "
             "потолок, а не оценка вне выборки; честная половина — раздел 8.")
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


def _primechanie_k_tablice(ctx, vs):
    """Пояснение к таблице 1: что такое «честный сейчас», чем оно отличается от базы кругов (числами из таблиц)."""
    baza = {s: next((v for v in vs if v["krug"] == 1 and v["nomer"] == 1 and v["strategiya"] == s), None) for s in C.STRATEGII}
    ch = {s: _kolonka_chestnyj_sejchas(ctx, s) for s in C.STRATEGII}
    cel = C.celi(ctx)
    t = ["«Честный сейчас» — вариант «параметры года только по данным до года» (ступенчатый отбор исходного кода, ключевая ставка); "
         "заполнен по `tables/m_pustye_yachejki.csv`. Лучший по мере выбран по 2022–2025 — это подгонка; выбранный по 2018–2021 — "
         "оценка ближе к честной, но не чистая (раздел 8); его Шарп на годах подбора показан в нижней строке. Отклонения вариантов "
         "по каждому показателю — в таблицах раздела 4."]
    if all(baza.values()) and all(ch.values()):
        chasti = []
        for s in C.STRATEGII:
            m = max(C.otklonenie(ch[s][q], cel[(s, q)]) for q in C.POKAZ)
            chasti.append(f"{s}: мера «честного сейчас» {F.pct(m)}, мера базы {F.pct(baza[s]['mera'])}")
        t.append("База кругов (круг 1, № 01) считается по полной сетке движка, «честный сейчас» — ступенчатым отбором исходного "
                 f"кода; это два способа счёта одного правила, поэтому числа разные ({'; '.join(chasti)}). Они различаются по "
                 "составу сделок, не по знаку Шарпа (`M1_OTCHET.md`, раздел 4).")
    return t + [""]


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
           ["Шарп 2018–2021 (годы подбора)"] + [k[8] for k in kol]]
    t += F.tablica(zag, st)
    return t + _primechanie_k_tablice(ctx, vs)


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


def _tsitata_punkta(lines, zapis, nachalo):
    """Пункт списка записи журнала `zapis` («Д-010») — строка, начинающаяся с `nachalo`, и её вложенные (с отступом) строки."""
    z = next((j for j, x in enumerate(lines) if x.startswith(f"## {zapis} ")), None)
    if z is None:
        return None
    i = next((j for j in range(z + 1, len(lines)) if lines[j].startswith(nachalo) or lines[j].startswith("## ")), None)
    if i is None or lines[i].startswith("## "):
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
    a = _tsitata_pravila(lines)
    b = _tsitata_punkta(lines, "Д-010", "- Уточнения правила меры")
    c = _tsitata_punkta(lines, "Д-011", "- Толкования")
    t += ["**Д-008. Правило меры — записано до счёта:**", ""] + (_blok(a) if a else ["Раздел «Правило меры» в журнале не найден.", ""])
    t += ["**Д-010. Уточнения правила (до счёта круга 2):**", ""] + (_blok(b) if b else ["Раздел «Уточнения правила меры» в журнале не найден.", ""])
    t += ["**Д-011. Толкования (до счёта круга 3): последний бар периода, порог голосования ансамбля, веса, второй период и хвост:**", ""]
    return t + (_blok(c) if c else ["Раздел «Толкования» записи Д-011 в журнале не найден.", ""])


_VHODY = ["celi_chestnyj.csv", "reestr_popytok.csv", "rychagi_vladelca.csv", "razvedka_do_testa.csv", "ZHURNAL.md"]
_NEOBYAZ = [("m_validaciya.csv", "проверка вариантов на 2018–2021"), ("m_vybor_po_validacii.csv", "файл выбора по проверке"),
            ("m_luchshij_parametry.csv", "полный состав ансамблей"), ("m_period2.csv", "второй период 2022 — 03.02.2026"),
            ("m_hvost.csv", "хвост 05.01–03.02.2026"), ("m_pustye_yachejki.csv", "ячейки «честный сейчас»"),
            ("m_sovpadenie_parametrov.csv", "совпадение значений параметров лучшей конфигурации года с лучшей прошлого окна (п. 1.4)")]
_USTOJCH = ["m_ustojch_gody.csv", "m_ustojch_bez_bumagi.csv", "m_ustojch_sdvig.csv", "m_ustojch_butstrap.csv", "m_ustojch_ispolnenie.csv"]


def razdel11(ctx):
    t = ["## 11. Что не сделано; как пересобрать", ""]
    net = [f"{o} (`tables/{f}`)" for f, o in _NEOBYAZ if ctx.csv(f) is None]
    net += [f"устойчивость лучшего варианта (`tables/{f}`)" for f in _USTOJCH if ctx.csv(f) is None]
    itog = P.itog_krugov(ctx)
    k, sost = P.schet_do_ostanovki(itog)
    t.append("Ещё не посчитано: " + ("; ".join(net) if net else "всё перечисленное в задании посчитано") + ".")
    t.append(f"Круги: {sost}; кругов подряд без улучшения — {k} из {P.KRUGOV_BEZ_UL}.")
    t.append("Другие схемы весов не пробовались (толкование 4, Д-011): владелец назвал один вес — равные веса по 17 бумагам у S5 "
             "вместо весов, обратных волатильности, и он входит в меру всех вариантов; пять показателей из шести — средние по 17 "
             "бумагам и от весов не зависят, от весов зависит только Шарп портфеля. Сравнения с весами, обратными волатильности, "
             "в кругах нет (все варианты считаются при равных весах).")
    t += ["Подходы B, C, D не запускались (блок владельца Д-008).", "", "Как пересобрать:", "",
          "- `python3 scripts/diap/m_otchet.py` — собрать отчёт из таблиц (движок отбора не запускается); если таблицы "
          "расходятся между собой — строка в stderr и код 1;",
          "- `python3 scripts/diap/m_otchet.py --check` — сверить записанный отчёт с пересборкой (расхождение — код 1);",
          "- `python3 -m pytest tests/diap -q -k test_m_otchet` — тесты сборщика.", "",
          "Входные файлы (SHA-256, первые 12 знаков):", ""]
    fajly = [ctx.diap / x for x in _VHODY] + sorted(ctx.tabl.glob("*.csv"))
    t += [f"- `{f.relative_to(ctx.diap)}` — {sha256(f)[:12]}" for f in fajly if f.is_file()]
    return t + [""]
