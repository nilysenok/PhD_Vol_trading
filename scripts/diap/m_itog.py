"""M8b: итог на одну страницу (`ITOG_CHESTNYJ.md`, до 60 строк): прямой ответ; таблица владельца; почему (три строки фактов); что с
устойчивостью (три строки); число кругов, попыток, счёт до остановки; что не сделано; где смотреть и как проверить. Каждое число — из
таблиц тем же кодом, что и основной отчёт (`m_itog_fakty`, `m_itog_ustojch`, `m_itog_znachit`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog_fakty as K  # noqa: E402
import m_itog_ustojch as U  # noqa: E402
import m_itog_vesa as VS  # noqa: E402
import m_itog_znachit as Z  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_glavnoe as G  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402


def _tablica(ctx, vs, p, vyb):
    """Таблица владельца: цель / честный сейчас / лучший по мере / выбран по 2018–2021 / «по существу» — по каждой стратегии."""
    cel, ps = C.celi(ctx), K.po_sushchestvu(ctx)
    zag, kol = ["показатель"], []
    for s in C.STRATEGII:
        luch, vy, ex = (p[s] if p else None), (vyb[s] if vyb else None), ps[s]["luchshij"]
        zag += [f"{s}: цель", f"{s}: честный сейчас", f"{s}: лучший по мере" + (f" ({F.metka(luch)})" if luch else ""),
                f"{s}: выбран по 2018–2021" + (f" ({F.metka(vy)})" if vy else ""),
                f"{s}: по существу" + (f" ({F.metka(ex)})" if ex else "")]
        kol += [[F.pok(q, cel[(s, q)]) for q in C.POKAZ] + [F.pct(0), "—"], G._kolonka(G._kolonka_chestnyj_sejchas(ctx, s), cel, s)[:8],
                G._kolonka(luch["pokaz"], cel, s)[:8] if luch else ["нет"] * 8, G._kolonka(vy["pokaz"], cel, s)[:8] if vy else G._kolonka(None, cel, s)[:8],
                G._kolonka(ex["pokaz"], cel, s)[:8] if ex else ["нет"] * 8]
    st = [[C.NAZV[q]] + [k[i] for k in kol] for i, q in enumerate(C.POKAZ)]
    st += [["мера стратегии"] + [k[6] for k in kol], ["Шарп выше нуля"] + [k[7] for k in kol], _vesa_stroka(ctx, p, vyb, ps)]
    st.append(VS.stroka_tablicy(ctx, p, vyb) + [VS.dolya_vesa(ps["S5"]["luchshij"])] + ["—"] * 5)
    return F.tablica(zag, st)


def _vesa_stroka(ctx, p, vyb, ps):
    """Строка: Шарп S5 при весах, обратных волатильности (схема печати); у S6 веса равные."""
    w = K.vesa(ctx, None)
    ov = lambda v: (F.fmt(v["sharpe_ov"], 3) if v and v["sharpe_ov"] is not None else ESHCHE)  # noqa: E731
    return ["Шарп S5 при весах, обратных волатильности", "—", F.fmt(w["chestnyj"][0], 3) if w["chestnyj"] else ESHCHE, ov(p["S5"] if p else None),
            ov(vyb["S5"] if vyb else None), ov(ps["S5"]["luchshij"])] + ["—"] * 5


def _luchshaya_para(ctx):
    return [x for x in U.varianty_ustojchivosti(ctx) if x[0] == "luchshij_po_mere"]


def _ustojchivost(ctx):
    """Три строки: исполнение на день позже и годы; без бумаги и сдвиг параметров; бутстрап и одна сделка."""
    a, b, c, d = [], [], [], []
    for rol, nazv, s, v in _luchshaya_para(ctx):
        i, bb, sd, bs, g = (U.ispolnenie(ctx, rol, v), U.bez_bumagi(ctx, rol, v), U.sdvig(ctx, rol, v), U.butstrap(ctx, rol, v), U.gody(ctx, rol, v))
        a.append(f"{s} {F.metka(v)}: " + (f"{F.fmt(i[0], 3)} → {F.fmt(i[1], 3)} ({'знак сохранился' if U.znak_sohranilsya(*i) else 'знак изменился'})" if i else ESHCHE)
                 + (f"; лет с Шарпом выше нуля {g[0]} из {g[1]}" if g else ""))
        b.append(f"{s}: " + (f"без одной торговавшей бумаги выше нуля у {bb['vyshe']} из {bb['torgovavshih']}" if bb and bb["torgovavshih"] else f"без бумаги — {ESHCHE}")
                 + (f", сдвиг параметров — {sd['vyshe']} из {sd['izmenili']} изменивших" if sd else f", сдвиг — {ESHCHE}"))
        z = K.sdelki(ctx)
        r = (z or {}).get((s, v["krug"], v["nomer"]))
        c.append(f"{s}: бутстрап — {U.tekst_butstrapa(bs)}"
                 + ("; " + (f"одна сделка дала {F.pct(r['dolya_dohoda_krupnejshej_sdelki'])} дохода, Шарп без неё {F.fmt(r['sharpe_bez_krupnejshej_sdelki'], 3)}"
                            if r and r["dolya_dohoda_krupnejshej_sdelki"] else f"доля крупнейшей сделки — {ESHCHE}")))
    return [f"- Исполнение на день позже (Шарп до → после): " + "; ".join(a) + ".",
            "- Без бумаги и сдвиг параметров на шаг (только торговавшие бумаги и изменившие результат сдвиги): " + "; ".join(b) + ".",
            "- Бутстрап по дням и вклад одной сделки: " + "; ".join(c) + "."]


def _pochemu(ctx):
    """Три строки фактов: «по существу»; окно отбора и среднее по сетке; разведка на годах до теста."""
    ps = K.po_sushchestvu(ctx)
    return ["- При экспозиции не меньше половины цели вариантов с Шарпом выше нуля: " + "; ".join(
                f"{s} — {ps[s]['vyshe']} из {ps[s]['vsego']}" for s in C.STRATEGII) + ". Мера ниже 100 % и Шарп выше нуля — одни и те же варианты: "
            + K.odin_fakt_mera_i_sharpe(ctx).split("проверено кодом): ")[-1] + K.sdvig_granicy(ctx),
            "- " + Z.vosproizvedenie(ctx)[0].upper() + Z.vosproizvedenie(ctx)[1:] + "; " + Z.srednee_po_setke(ctx),
            "- " + Z.razvedka_tekst(ctx)[0].upper() + Z.razvedka_tekst(ctx)[1:] + ".", "- " + VS.ogovorka(ctx)]


def _schet(ctx):
    itog = P.itog_krugov(ctx)
    k, sost, zam = P.schet(ctx, itog)
    pop = C.popytki(ctx)
    pp = (f"честных попыток S5 — {pop['chestnyh']['S5']}, S6 — {pop['chestnyh']['S6']} (различных по результату "
          f"{pop['razlichnyh']['S5']} и {pop['razlichnyh']['S6']})") if pop else f"попытки — {ESHCHE}"
    return f"Кругов: {len(itog)}; {pp}; кругов подряд без улучшения — {k} из {P.KRUGOV_BEZ_UL} ({sost})." + (f" {zam}." if zam else "")


def itog(ctx):
    """Текст итога на страницу."""
    vs = C.varianty(ctx)
    p, vyb = P.para(vs), P.vybor_po_validacii(ctx)
    t = ["# Итог: честный отбор параметров S5 и S6", "", K.pryamoj_otvet(ctx), "",
         "Период оценки 2022–2025; подбор варианта по близости к цели на этих же годах — подгонка, числа — потолок, а не оценка вне выборки.",
         "", "## Таблица владельца", ""]
    t += _tablica(ctx, vs, p, vyb)
    t += ["## Почему (факты)", ""] + _pochemu(ctx) + ["", "## Что с устойчивостью лучшей пары", ""] + _ustojchivost(ctx)
    t += ["", "## Сколько сделано", "", _schet(ctx), "", "## Что не сделано", ""]
    net = G.ne_sdelano(ctx)
    t += ["- " + ("; ".join(net) if net else "всё перечисленное в задании посчитано") + ".",
          "- Что идёт в текст диссертации, отчёт не решает: " + (Z.tsitata_resheniya(ctx) and f"решение владельца «{Z.tsitata_resheniya(ctx)}»" or ESHCHE) + ".",
          "", "## Где смотреть и как проверить", "",
          "- Основной отчёт — `docs/plany/diap/OTCHET_CHESTNYJ.md`; большие таблицы — `OTCHET_CHESTNYJ_prilozhenie.md`.",
          "- Пересобрать: `python3 scripts/diap/m_otchet.py`; сверить три файла с таблицами: `python3 scripts/diap/m_otchet.py --check` (ответ `OK`)."]
    return t + [""]
