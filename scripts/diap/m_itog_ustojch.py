"""M8b: выводы по устойчивости (таблицы листов M7/M8c) — для четырёх вариантов: лучший по мере и выбранный по 2018–2021, S5 и S6.
Каждый вывод — число из таблиц; нет таблицы или строки варианта — «ещё не посчитано». Бумага без единого входа в счёт «без бумаги»
не идёт: её удаление меняет только делитель. Сдвиг параметров считается только по изменившим хотя бы один показатель."""
import statistics
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

ROLI = (("luchshij_po_mere", "лучший по мере"), ("vybran_po_2018_2021", "выбран по 2018–2021"))
POKAZ_SDVIGA = C.POKAZ + ["vhodov_vsego"]
DOP = Decimal("0.0000005")


def varianty_ustojchivosti(ctx):
    """[(rol, подпись роли, стратегия, вариант)] — четыре варианта, для которых нужны таблицы устойчивости."""
    vs = C.varianty(ctx)
    kak = {"luchshij_po_mere": P.para(vs), "vybran_po_2018_2021": P.vybor_po_validacii(ctx)}
    return [(rol, nazv, s, kak[rol][s]) for rol, nazv in ROLI for s in C.STRATEGII if kak[rol] and kak[rol][s]]


def _svoi(ctx, imya, rol, v):
    """Строки таблицы `imya` этого варианта (роль, стратегия, круг, номер); None — таблицы нет; [] — строк варианта нет."""
    rows = ctx.csv(imya)
    if rows is None:
        return None
    return [r for r in rows if r["rol"] == rol and r["strategiya"] == v["strategiya"] and int(r["krug"]) == v["krug"]
            and int(r["nomer"]) == v["nomer"]]


def _da(x):
    return str(x).strip() in ("да", "1", "True", "true")


def ispolnenie(ctx, rol, v):
    """(Шарп исходный, Шарп на день позже) или None."""
    z = _svoi(ctx, "m_ustojch_ispolnenie.csv", rol, v)
    if not z:
        return None
    a = next((C.D(r["sharpe_ew"]) for r in z if r["ispolnenie"].startswith("исходное")), None)
    b = next((C.D(r["sharpe_ew"]) for r in z if "d+1" in r["ispolnenie"]), None)
    return (a, b) if a is not None and b is not None else None


def znak_sohranilsya(a, b):
    """Знак сохранился: оба выше нуля или оба не выше нуля."""
    return (a > 0) == (b > 0)


def _torgovavshie(ctx, rol, v, rows):
    """Бумаги варианта с хотя бы одним входом: столбец `torgovala` (лист M8c), иначе — число входов бумаги в
    `m_luchshij_po_tikeram.csv`; ни того ни другого — None."""
    if rows and "torgovala" in rows[0]:
        return {r["bez_bumagi"] for r in rows if _da(r["torgovala"])}
    po = ctx.csv("m_luchshij_po_tikeram.csv")
    if po is None:
        return None
    z = {r["ticker"]: r for r in po if r["strategiya"] == v["strategiya"] and int(r["krug"]) == v["krug"] and int(r["nomer"]) == v["nomer"]}
    return {t for t, r in z.items() if C.D(r["vhodov_za_period"]) > 0} if z else None


def bez_bumagi(ctx, rol, v):
    """{торговавших, vyshe, min, max, bez_vhodov} — только по торговавшим бумагам; None — нет таблицы, строк или признака торговли."""
    z = _svoi(ctx, "m_ustojch_bez_bumagi.csv", rol, v)
    z = [r for r in z or [] if r["tip"] == "bumaga"]
    if not z:
        return None
    torg = _torgovavshie(ctx, rol, v, z)
    if torg is None:
        return None
    zt = [r for r in z if r["bez_bumagi"] in torg]
    sh = [C.D(r["sharpe_ew"]) for r in zt]
    if not sh:
        return {"torgovavshih": 0, "vyshe": 0, "min": None, "max": None, "bez_vhodov": len(z), "min_bumaga": None}
    nizhnyaya = min(zt, key=lambda r: (C.D(r["sharpe_ew"]), r["bez_bumagi"]))["bez_bumagi"]  # бумага, без которой Шарп наименьший
    return {"torgovavshih": len(sh), "vyshe": sum(1 for x in sh if x > 0), "min": min(sh), "max": max(sh), "bez_vhodov": len(z) - len(sh),
            "min_bumaga": nizhnyaya}


def _izmenil(r, baza):
    if "izmenil" in r and r["izmenil"] != "":
        return _da(r["izmenil"])
    return any(abs(C.D(r[p]) - C.D(baza[p])) > DOP for p in POKAZ_SDVIGA)


def sdvig(ctx, rol, v):
    """{vsego, izmenili, vyshe, mediana} — по сдвигам, изменившим хотя бы один показатель; None — нет таблицы или строк."""
    z = _svoi(ctx, "m_ustojch_sdvig.csv", rol, v)
    baza = next((r for r in z or [] if r["tip"] == "baza"), None)
    sd = [r for r in z or [] if r["tip"] == "sdvig"]
    if not baza or not sd:
        return None
    iz = [C.D(r["sharpe_ew"]) for r in sd if _izmenil(r, baza)]
    return {"vsego": len(sd), "izmenili": len(iz), "vyshe": sum(1 for x in iz if x > 0),
            "mediana": Decimal(str(statistics.median(iz))) if iz else None}


def butstrap(ctx, rol, v):
    """{метод: (доля повторов с Шарпом выше нуля, 5-й перцентиль)} или None."""
    z = _svoi(ctx, "m_ustojch_butstrap.csv", rol, v)
    return {r["metod"]: (C.D(r["dolya_vyshe_nulya"]), C.D(r["sharpe_p05"])) for r in z} if z else None


def gody(ctx, rol, v):
    """(лет с Шарпом выше нуля, всего лет) или None."""
    z = _svoi(ctx, "m_ustojch_gody.csv", rol, v)
    return (sum(1 for r in z if C.D(r["sharpe_ew"]) > 0), len(z)) if z else None


def _yach(x, f):
    return f(x) if x is not None else ESHCHE


def _chislo_znak(a, b):
    return f"{F.fmt(a, 3)} → {F.fmt(b, 3)} ({'знак сохранился' if znak_sohranilsya(a, b) else 'знак изменился'})"


PODPISI_BUTSTRAPA = (("prostoj", "по дням (простой)"), ("stacionarnyj", "стационарный (блоками)"))


def tekst_butstrapa(bs):
    """Оба вида бутстрапа с верными подписями: сначала «по дням (простой)» (его просил владелец), рядом «стационарный (блоками)»;
    метода нет в таблице — «ещё не посчитано» у этого вида; таблицы нет — ESHCHE."""
    if bs is None:
        return ESHCHE
    return "; ".join(f"{nazv}: " + (f"выше нуля {F.pct(bs[m][0])}, 5-й перцентиль {F.fmt(bs[m][1], 3)}" if m in bs else ESHCHE)
                     for m, nazv in PODPISI_BUTSTRAPA)


def stroki_svodki(ctx):
    """Строки таблицы «сводка по четырём вариантам»: вариант, на день позже, без бумаги, сдвиг параметров, бутстрап, по годам."""
    res = []
    for rol, nazv, s, v in varianty_ustojchivosti(ctx):
        i, b, sd, bs, g = ispolnenie(ctx, rol, v), bez_bumagi(ctx, rol, v), sdvig(ctx, rol, v), butstrap(ctx, rol, v), gody(ctx, rol, v)
        yach_b = ESHCHE if b is None else (
            f"торговало {b['torgovavshih']}, без одной Шарп выше нуля у {b['vyshe']}; от {F.fmt(b['min'], 3)} до {F.fmt(b['max'], 3)}"
            if b["torgovavshih"] else "ни одна бумага не торговала")
        yach_s = ESHCHE if sd is None else (
            f"изменили результат {sd['izmenili']} из {sd['vsego']}; Шарп выше нуля у {sd['vyshe']}; медиана {_yach(sd['mediana'], lambda x: F.fmt(x, 3))}")
        res.append([f"{s}, {nazv} ({F.metka(v)})", ESHCHE if i is None else _chislo_znak(*i), yach_b, yach_s, tekst_butstrapa(bs),
                    ESHCHE if g is None else f"{g[0]} из {g[1]}"])
    return res


ZAG_SVODKI = ["вариант", "исполнение на день позже: Шарп до → после", "без одной бумаги (только торговавшие)",
              "сдвиг параметров на шаг (только изменившие результат)", "бутстрап: по дням (простой) и стационарный (блоками)",
              "лет с Шарпом выше нуля (2022–2025)"]


def vyvody(ctx):
    """По строке «Вывод» на вариант — числа из сводки, без оценок."""
    res = []
    for rol, nazv, s, v in varianty_ustojchivosti(ctx):
        i, b = ispolnenie(ctx, rol, v), bez_bumagi(ctx, rol, v)
        x = f"{s}, {nazv} ({F.metka(v)}): "
        x += ("на день позже Шарп " + _chislo_znak(*i)) if i else f"исполнение на день позже — {ESHCHE}"
        if b is None:
            x += f"; без бумаги — {ESHCHE}"
        elif b["torgovavshih"]:
            x += f"; без одной торговавшей бумаги Шарп выше нуля у {b['vyshe']} из {b['torgovavshih']}"
        else:
            x += "; торговавших бумаг нет"
        res.append(x + ".")
    return res
