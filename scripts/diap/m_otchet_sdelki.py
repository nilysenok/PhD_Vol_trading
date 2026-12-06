"""M10b: подраздел 2.5 «Число сделок и хватает ли их для отбора» (пункт 1.5 блока владельца). Ответ — по числу входов, а не по ошибке
оценки Шарпа, которая у S5 и S6 одинакова (`sqrt(252 / дней окна)`): факты — из `m_sdelki_vyvod.csv`, `m_sdelki_konfiguracij.csv`,
`m_nizhnyaya_granica.csv`, `m_ustojchivost_svodka.csv`, `l7_svod.csv`; слово («мало» / «хватает») выводит код по правилу, записанному
в отчёте. Нет нужного числа в таблицах — «не посчитано»: попадает в «Что не сделано»."""
import statistics
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
from l9_format import chisl  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

MIN_VHODOV_DESYATKI = Decimal("10")  # меньше входов у выбранной десятки на окне — «мало»
SLABAYA_SVYAZ = Decimal("0.5")  # Спирмен «прошлое — год» при исходной комиссии отбора ниже порога — связь слабая
STOLBEC_BEZ_VHODOV = "okno_konf_menshe_1"  # число конфигураций бумаги на окне без единого входа (менее 1 входа); в таблицах пока нет
MALO, SLABO, HVATAET = "мало", "хватает по числу входов, но связь слабая", "хватает"


def slovo(vhodov_desyatki, spirmen):
    """Слово ответа по правилу отчёта: числа входов у выбранной десятки на окне (медиана) и Спирмена «прошлое — год» при исходной
    комиссии отбора. Число входов решает первым: при их нехватке связь рангов слова не меняет."""
    if vhodov_desyatki < MIN_VHODOV_DESYATKI:
        return MALO
    return SLABO if spirmen < SLABAYA_SVYAZ else HVATAET


def _mediana(rows, pole):
    z = [float(r[pole]) for r in rows if r.get(pole, "") != ""]
    return statistics.median(z) if z else None


def fakty(ctx, s):
    """Числа S5/S6 по таблицам: {desyatka, desyatka_po_godam (мин, макс), okno, god, bez_vhodov (доля или None), menshe5, menshe20,
    spirmen {комиссия: значение}, kom_ishodnaya}; нет таблицы — None."""
    vyv = next((r for r in ctx.csv("m_sdelki_vyvod.csv") or [] if r["strategiya"] == s), None)
    kon = [r for r in ctx.csv("m_sdelki_konfiguracij.csv") or [] if r["strategiya"] == s]
    sv = [r for r in ctx.csv("m_ustojchivost_svodka.csv") or [] if r["strategiya"] == s]
    if not (vyv and kon and sv):
        return None
    po_godam = {}
    for r in kon:
        po_godam.setdefault(r["god"], []).append(float(r["desyatka_proshlogo_vhodov_mediana"]))
    med = [statistics.median(v) for v in po_godam.values()]
    sp = {C.D(r["komissiya"]): C.D(r["spirmen"]) for r in sv}
    bez = None
    gran = next((r for r in ctx.csv("m_nizhnyaya_granica.csv") or [] if r["strategiya"] == s and r["pokazatel"] == "sharpe_ew"), None)
    if gran and kon and STOLBEC_BEZ_VHODOV in kon[0] and kon[0][STOLBEC_BEZ_VHODOV] != "":
        bez = Decimal(str(_mediana(kon, STOLBEC_BEZ_VHODOV))) / C.D(gran["konfiguracij"])
    return {"desyatka": C.D(vyv["vhodov_desyatki_proshlogo_mediana"]), "desyatka_po_godam": (min(med), max(med)),
            "okno": _mediana(kon, "okno_mediana"), "god": _mediana(kon, "god_mediana"), "bez_vhodov": bez,
            "menshe5": C.D(vyv["dolya_konf_menshe_5"]), "menshe20": C.D(vyv["dolya_konf_menshe_20"]), "spirmen": sp,
            "kom_ishodnaya": max(sp)}


def _diapazon(a, b):
    return F.fmt(a, 1) if a == b else f"от {F.fmt(a, 1)} до {F.fmt(b, 1)}"


def _strok_tablicy(s, f):
    sp = " / ".join(F.fmt(f["spirmen"][k], 2) for k in sorted(f["spirmen"]))
    return [s, f"{F.fmt(f['desyatka'], 1)} (по годам {_diapazon(*f['desyatka_po_godam'])})", F.fmt(f["okno"], 1), F.fmt(f["god"], 1),
            F.pct(f["menshe5"]), F.pct(f["menshe20"]), F.pct(f["bez_vhodov"]) if f["bez_vhodov"] is not None else "не посчитано", sp,
            slovo(f["desyatka"], f["spirmen"][f["kom_ishodnaya"]])]


def otvet_strokoj(ctx):
    """Прямой ответ на пункт 1.5 одной строкой с числами; нет таблиц — «ещё не посчитано»."""
    chasti = []
    for s in C.STRATEGII:
        f = fakty(ctx, s)
        if f is None:
            return f"сделок для отбора: {ESHCHE} (нет `m_sdelki_vyvod.csv`, `m_sdelki_konfiguracij.csv` или `m_ustojchivost_svodka.csv`)"
        ish = f["spirmen"][f["kom_ishodnaya"]]
        sl = slovo(f["desyatka"], ish)
        sp = ", ".join(f"{F.fmt(f['spirmen'][k], 2)} при комиссии отбора {F.fmt(k * 100, 2)} %" for k in sorted(f["spirmen"]))
        chasti.append(f"{s}: **{sl}** — у выбранной по прошлому десятки медиана входов на окне {F.fmt(f['desyatka'], 1)} "
                      f"(порог {F.fmt(MIN_VHODOV_DESYATKI, 0)}), связь рангов «прошлое — год» (Спирмен) {sp}")
    return "; ".join(chasti)


def pravilo_stroka():
    return ("**Правило вывода (записано здесь, слово выводит код):** «мало» — у выбранных по прошлому конфигураций (десятки) медиана "
            f"входов на окне отбора меньше {F.fmt(MIN_VHODOV_DESYATKI, 0)} (ошибка оценки Шарпа по числу входов 1/√n при этом больше "
            f"{F.fmt(1 / MIN_VHODOV_DESYATKI.sqrt(), 2)}); «{SLABO}» — входов не меньше {F.fmt(MIN_VHODOV_DESYATKI, 0)}, а Спирмен «прошлое — "
            f"год» при исходной (наибольшей) комиссии отбора ниже {F.fmt(SLABAYA_SVYAZ, 1)}; иначе «{HVATAET}». Ошибка оценки Шарпа "
            "√(252 / дней окна) в правило не входит: у S5 и S6 она одна (длина окна одна), от числа сделок не зависит.")


def _vsego_sdelok_s5(ctx):
    """Общее число сделок (входов из нуля) S5 за 2022–2025: напечатанный вариант, «честный сейчас», база кругов."""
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


def ne_poschitano(ctx):
    """Что из пункта 1.5 в таблицах отсутствует (для «Что не сделано»): число конфигураций без единого входа на окне."""
    kon = ctx.csv("m_sdelki_konfiguracij.csv")
    if kon is not None and kon and STOLBEC_BEZ_VHODOV not in kon[0]:
        return ["число конфигураций без единого входа на окне (п. 1.5): в `tables/m_sdelki_konfiguracij.csv` нет столбца с таким "
                "числом (есть доли с менее чем 5, 10 и 20 входами)"]
    return []


def p5_sdelki(ctx):
    t = ["### 2.5. Число сделок и хватает ли их для отбора", ""]
    f = {s: fakty(ctx, s) for s in C.STRATEGII}
    if not all(f.values()):
        return t + [f"Таблиц `tables/m_sdelki_vyvod.csv`, `m_sdelki_konfiguracij.csv` или `m_ustojchivost_svodka.csv` нет: {ESHCHE}.", ""]
    t.append("Вход — открытие позиции из нуля; числа — медианы по бумагам и годам 2022–2025 (17 × 4 строки таблицы); окно отбора — все данные "
             "до 1 января года. «Выбранная десятка» — десять лучших конфигураций бумаги по прошлому окну. Таблицы по годам — в "
             "приложении, раздел П2.")
    t.append("")
    t += F.tablica(["стратегия", "входов на окне у выбранной десятки, медиана", "входов на окне у конфигурации сетки, медиана",
                    "входов в самом году у конфигурации сетки, медиана", "доля конфигураций с менее чем 5 входами на окне",
                    "…с менее чем 20", "…без единого входа", "Спирмен «прошлое — год» (комиссия 0,05 % / 0,40 %)", "ответ"],
                   [_strok_tablicy(s, f[s]) for s in C.STRATEGII])
    t += [pravilo_stroka(), "", _vsego_sdelok_s5(ctx), "", "**Прямой ответ на пункт 1.5 блока** (для S5: сколько всего сделок за период и "
          "хватает ли их для отбора; S6 — для сравнения): " + otvet_strokoj(ctx) + ".", ""]
    if ne_poschitano(ctx):
        t += [f"Не посчитано: {ne_poschitano(ctx)[0]}.", ""]
    return t
