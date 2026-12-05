"""M5: разделы 4 («Круги») и 5 («Рычаги владельца → варианты → результат») отчёта по честному варианту."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog_fakty as K  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_itog_vesa as VS  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_rychagi as R  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402


def popytok_kruga(ctx, krug):
    """(попыток S5, попыток S6, откуда): по реестру; нет реестра — по таблице вариантов."""
    rows = C.reestr(ctx)
    if rows is None:
        vs = C.varianty(ctx)
        return tuple(sum(1 for v in vs if v["krug"] == krug and v["strategiya"] == s) for s in C.STRATEGII) + ("таблица вариантов",)
    return tuple(sum(1 for r in rows if r["krug"] == str(krug) and r["strategiya"] == s) for s in C.STRATEGII) + ("реестр",)


def _mera_i_nomer(v):
    return f"{F.pct(v['mera'])} (№ {F.nomer(v)})" if v else "нет непустых"


_ZAG_KRUGOV = ["круг", "попыток (S5 + S6)", "лучшая мера S5", "лучшая мера S6", "мера лучшей пары", "планка лучшей пары",
               "планка, достигнутая любой парой (накопленно)", "улучшение на 0,01 и больше"]


def tablica_grupp(ctx, krug):
    """Строки сводки круга по группам: параметры у каждой бумаги — свои / одни на 17 бумаг (лучший вариант группы по стратегиям)."""
    vs = [v for v in C.varianty(ctx) if v["krug"] == krug]
    obsh = C.obshchie(ctx, krug)
    st = [_stroka_gruppy(f"{krug}: {nazv}", [v for v in vs if (v["nomer"] in obsh) == est])
          for nazv, est in (("параметры у каждой бумаги — свои", False), ("одни параметры на 17 бумаг", True))]
    return F.tablica(_ZAG_KRUGOV, st)


def luchshie_poslednego(ctx, krug, est_val, skolko=5):
    """Пять лучших по мере (честных непустых) вариантов каждой стратегии круга `krug`: одна таблица, строка — вариант; нет — []."""
    vk = [v for v in C.varianty(ctx) if v["krug"] == krug]
    st = []
    for s in C.STRATEGII:
        for v in sorted(P.godnye(vk, s), key=lambda x: (x["mera"], x["nomer"]))[:skolko]:
            st.append([s, str(krug), F.nomer(v), F.opisanie(v), F.pct(v["mera"]), F.da(v["sharpe_vyshe"])]
                      + ([F.fmt(v["val_sharpe"], 3) if v["val_sharpe"] is not None else ESHCHE] if est_val else []))
    zag = ["стратегия", "круг", "№", "чем отличается", "мера", "Шарп выше нуля"] + (["Шарп 2018–2021"] if est_val else [])
    return F.tablica(zag, st) if st else []


def tablica_krugov(ctx, itog):
    """Сводка по кругам: попыток, лучшая мера каждой стратегии, мера пары, планки, улучшение — одна строка на круг."""
    z = _ZAG_KRUGOV
    st = []
    k0 = C.popytki(ctx)
    m0 = C.mera_kruga0(ctx)
    if k0 and m0 is not None:
        st.append(["0 (исходные расчёты)", f"{k0['krug0']} (в каждой обе стратегии)", "—", "—", F.pct(m0), "нет", "—", "—"])
    for r in itog:
        n5, n6, _ = popytok_kruga(ctx, r["krug"])
        p = r["para"]
        ul = "нет непустой стратегии" if r["mera"] is None else (
            F.da(r["uluchshenie"]) + ("" if r["prezhnyaya"] is None else f" (было {F.pct(r['prezhnyaya'])})"))
        zap = r.get("zapolneno", [])  # стратегия без вариантов в круге: пара берёт лучший прошлых кругов (Д-013)
        st.append([str(r["krug"]), f"{n5 + n6} ({n5} + {n6})", "— (в круге нет вариантов)" if "S5" in zap else _mera_i_nomer(p["S5"] if p else None),
                   "— (в круге нет вариантов)" if "S6" in zap else _mera_i_nomer(p["S6"] if p else None),
                   F.pct(r["mera"]) if p else "—", r["planka"], r["dostignuta"], ul])
    return F.tablica(z, st)


def _stroka_gruppy(nazv, gruppa):
    """Строка сводки: лучший вариант группы (параметры по бумаге или общие) по каждой стратегии и мера их пары."""
    n5, n6 = (sum(1 for v in gruppa if v["strategiya"] == s) for s in C.STRATEGII)
    p = P.para(gruppa)
    b5, b6 = (P.luchshij(P.godnye(gruppa, s)) for s in C.STRATEGII)
    return [nazv, f"{n5 + n6} ({n5} + {n6})", _mera_i_nomer(b5), _mera_i_nomer(b6), F.pct(p["mera"]) if p else "—",
            p["planka"] if p else "—", "—", "—"]


def _podtablica(vs, est_val, nazvanie):
    if not vs:
        return []
    kopiya = [{**v, "otlichie": v["otlichie"] + ("" if v["chestnyj"] else " (нечестный: в результат не идёт)")} for v in vs]
    return [f"**{nazvanie}**", ""] + F.tablica(F.zagolovok_variantov(est_val), [F.stroka_varianta(v, est_val) for v in kopiya])


def tablicy_kruga(ctx, krug, est_val):
    """Таблицы вариантов круга: по каждой стратегии отдельно (параметры у каждой бумаги свои), затем общие параметры."""
    vs = [v for v in C.varianty(ctx) if v["krug"] == krug]
    obsh = C.obshchie(ctx, krug)
    t = []
    for s in C.STRATEGII:
        po_bumage = [v for v in vs if v["strategiya"] == s and v["nomer"] not in obsh]
        t += _podtablica(po_bumage, est_val, f"{s}: свои параметры у каждой бумаги (мера — наибольшее из шести отклонений)")
    for s in C.STRATEGII:
        t += _podtablica([v for v in vs if v["strategiya"] == s and v["nomer"] in obsh], est_val,
                         f"{s}: общие параметры — одни на все 17 бумаг (отдельной строкой)")
    return t


def _fraza_ulucheniya(r):
    if r["mera"] is None:
        return "В круге нет честного непустого варианта хотя бы у одной стратегии: мера пары не определена, улучшения нет."
    if r["prezhnyaya"] is None:
        return "Сравнивать не с чем: улучшение не определено."
    d = r["prezhnyaya"] - r["mera"]
    return (f"Лучшая мера пары круга {F.pct(r['mera'])} против {F.pct(r['prezhnyaya'])} за прошлые круги: "
            f"{'снижение' if d > 0 else 'рост'} на {F.fmt(abs(d) * 100, 1)} п.п.; "
            f"{'улучшение есть (не меньше 1 п.п.)' if r['uluchshenie'] else 'улучшения нет (порог — снижение не меньше 1 п.п.)'}.")


def sverka_m_pary(ctx, itog):
    """Строки `tables/m_pary.csv` по кругам против пересчёта пары по правилу Д-010 (пустой вариант лучшим не считается)."""
    rows = ctx.csv("m_pary.csv")
    if rows is None:
        return [f"Таблицы `tables/m_pary.csv` нет: сверка пар {ESHCHE}.", ""]
    t = []
    pary = [(str(r["krug"]), r["para"]) for r in itog] + [("все", P.para(C.varianty(ctx)))]
    for krug, p in pary:
        z_krug = [x for x in rows if x["krug"] == krug]
        if not any(not x.get("pravilo", "").startswith("до") for x in z_krug):
            t.append(f"- Круг {krug}: в `m_pary.csv` строки по правилу Д-010 нет — сверка {ESHCHE}.")
        for z in z_krug:
            zapis = f"S5 № {C.nomer_str(z['nomer_S5'])} × S6 № {C.nomer_str(z['nomer_S6'])}"
            pravilo = f" (правило «{z['pravilo']}»)" if z.get("pravilo") else ""
            if z.get("pravilo", "").startswith("до"):
                t.append(f"- Круг {krug}, `m_pary.csv`{pravilo}: {zapis} — историческая строка (пустой вариант тогда мог быть "
                         "лучшим); в сверке не участвует.")
            elif p and (int(z["nomer_S5"]), int(z["nomer_S6"])) == (p["S5"]["nomer"], p["S6"]["nomer"]):
                t.append(f"- Круг {krug}, `m_pary.csv`{pravilo}: {zapis} — совпадает с пересчётом.")
            else:
                novaya = f"S5 № {F.nomer(p['S5'])} × S6 № {F.nomer(p['S6'])}" if p else "пары нет"
                t.append(f"- Круг {krug}, `m_pary.csv`{pravilo}: {zapis} — не совпадает с пересчётом по правилу Д-010 ({novaya}).")
    return ["Сверка пар кругов с `tables/m_pary.csv`:", ""] + t + [""] if t else []


def razdel4(ctx):
    """Основной отчёт: сводка по кругам (строка на круг) и пять лучших по мере вариантов каждой стратегии последнего круга;
    полные таблицы всех кругов — в приложении (раздел П3): длина не растёт с числом кругов и вариантов."""
    itog = P.itog_krugov(ctx)
    est_val = any(v["val_sharpe"] is not None for v in C.varianty(ctx))
    t = ["## 4. Круги", "",
         "Круг — набор вариантов отбора параметров, объявленный карточкой до счёта. Вариант считается отдельно для S5 и S6; "
         "лучшая пара — лучший непустой вариант каждой стратегии (мера пары — по лучшим за все круги, уточнение Д-013). «Пустой» "
         "вариант (ни одного входа за 2022–2025) показан, но лучшим и «улучшением» не считается. Мера — наибольшее из шести "
         "отклонений от цели. Сводка — строка на круг; под ней — пять лучших по мере вариантов каждой стратегии последнего круга. "
         "Таблицы всех вариантов всех кругов, в том числе по группам «параметры у каждой бумаги — свои» и «одни параметры на 17 "
         "бумаг» (слова владельца: «общие параметры — отдельной строкой»), — в приложении, раздел П3.", ""]
    t += tablica_krugov(ctx, itog)
    if itog:
        t += luchshie_poslednego(ctx, itog[-1]["krug"], est_val)
    t += [x for x in sverka_m_pary(ctx, itog) if "не совпадает" in x or "ещё не посчитано" in x]  # «совпало» — в приложении
    if not est_val:
        t += [f"Проверка на годах до теста (2018–2021): {ESHCHE}.", ""]
    return t


def razdel4_pril(ctx):
    """Приложение: сверка пар с `m_pary.csv` и таблицы вариантов каждого круга (по стратегиям, затем общие параметры)."""
    itog = P.itog_krugov(ctx)
    est_val = any(v["val_sharpe"] is not None for v in C.varianty(ctx))
    t = sverka_m_pary(ctx, itog)
    for r in itog:
        n5, n6, _ = popytok_kruga(ctx, r["krug"])
        t += [f"### Круг {r['krug']}", "", f"Попыток: {n5 + n6} ({n5} у S5, {n6} у S6). {_fraza_ulucheniya(r)}", ""]
        t += tablica_grupp(ctx, r["krug"])
        t += tablicy_kruga(ctx, r["krug"], est_val)
    return t


def _chast_rychaga(ctx, vs, spisok, obshchie_li):
    """Для одного рычага и одной группы (общие параметры на 17 бумаг — True, свои у каждой бумаги — False):
    (описание вариантов, {стратегия: [варианты]}, не посчитанные номера)."""
    opis, nayd, net = [], {s: [] for s in C.STRATEGII}, []
    for krug, nom in sorted(spisok.items(), key=lambda kv: (str(kv[0]) != "все", str(kv[0]))):
        if nom == "все":
            continue
        obsh = C.obshchie(ctx, krug)
        nom = [n for n in nom if (n in obsh) == obshchie_li]
        if not nom:
            continue
        est = [n for n in nom if any(v["krug"] == krug and v["nomer"] == n for v in vs)]
        if any(n not in est for n in nom):
            net.append(f"круг {krug} — " + " ".join(C.nomer_str(n) for n in nom if n not in est))
        opis.append(f"круг {krug}: " + " ".join(C.nomer_str(n) for n in nom))
        for s in C.STRATEGII:
            nayd[s] += [v for v in vs if v["krug"] == krug and v["nomer"] in est and v["strategiya"] == s]
    return opis, nayd, net


def _itog_rychaga(vs, nayd, s):
    """(лучшая мера и номер, «да (k из n)» / «нет (0 из n)» — по правилу «улучшил базу»)."""
    mv = nayd[s]
    if not mv:
        return "—", "—"
    luch = P.luchshij(P.godnye(mv, s))
    k = sum(1 for v in mv if P.uluchshil_bazu(vs, v))
    yacheyka = f"{F.pct(luch['mera'])} (круг {luch['krug']}, № {F.nomer(luch)})" if luch else "все пустые"
    return yacheyka, f"{F.da(k > 0)} ({k} из {len(mv)})"


def _stroka_luchshego(vs, gruppa, nazv):
    """Первая строка таблицы группы: лучший вариант группы за все круги по каждой стратегии."""
    r5, u5 = _itog_rychaga(vs, {s: [v for v in gruppa if v["strategiya"] == s] for s in C.STRATEGII}, "S5")
    r6, u6 = _itog_rychaga(vs, {s: [v for v in gruppa if v["strategiya"] == s] for s in C.STRATEGII}, "S6")
    kak = "лучший с общими параметрами на 17 бумаг" if "Общие" in nazv else "лучший с параметрами по каждой бумаге"
    return [kak + " (все круги)", f"{len(gruppa)} вариантов", r5, u5, "—", r6, u6, "—"]


def _stroka_rychaga(ctx, vs, op, r, obshchie_li):
    """Строка таблицы для одного рычага и группы: (строка, использованные варианты) или None, если вариантов рычага в группе нет."""
    opis, nayd, net = _chast_rychaga(ctx, vs, r["spisok"], obshchie_li)
    if not opis:
        return None
    naydeno = [v for s in C.STRATEGII for v in nayd[s]]
    isp = {(v["krug"], v["nomer"]) for v in naydeno}
    if naydeno and all(v["krug"] == 1 and v["nomer"] == 1 for v in naydeno):
        return [r["imya"], "; ".join(opis), "это база", "—", "—", "это база", "—", "—"], isp
    yach = []
    for s in C.STRATEGII:  # лучшая мера, «улучшил базу», сравнение с той же сборкой без рычага (описание без поля рычага)
        yach += list(_itog_rychaga(vs, nayd, s)) + [R.tekst_sravneniya(R.sravnenie(r["pravilo"], nayd[s], vs, op))]
    return [r["imya"], "; ".join(opis) + (f" (ещё не посчитано: {'; '.join(net)})" if net else "")] + yach, isp


ZAG_RYCHAGOV = ["рычаг", "варианты", "S5: лучшая мера", "S5: улучшил базу", "S5: против той же сборки без рычага", "S6: лучшая мера",
                "S6: улучшил базу", "S6: против той же сборки без рычага"]


def razdel5(ctx):
    t = ["## 5. Рычаги владельца → варианты → результат", ""]
    ry = R.rychagi(ctx)
    if ry is None:
        return t + [f"Файл `docs/plany/diap/rychagi_vladelca.csv` не найден: {ESHCHE}.", ""]
    vs, op = C.varianty(ctx), R.opisaniya(ctx)
    t += ["Каждая строка — рычаг из блока владельца (последние строки — свои рычаги); номера вариантов выводит код из полей их описаний "
          "(`rychagi_vladelca.csv` — перечень рычагов и правило отнесения). «Улучшил базу» — вариант непустой и его мера меньше меры "
          "базы (круг 1, № 01) той же стратегии; в скобках — сколько вариантов рычага улучшили базу из посчитанных. «Против той же "
          "сборки без рычага» — вариант с рычагом против варианта, чьё описание равно описанию без поля рычага: лучше / так же / хуже "
          "по мере (рычаг, добавленный к кусту, сравнивается с кустом, а не с базой). Параметры у каждой бумаги свои и общие на 17 "
          "бумаг — отдельными таблицами (слова владельца: «общие параметры — отдельной строкой»); в начале каждой — строка «лучший» "
          "по группе за все круги.", ""]
    ispolzovany = set()
    for obshchie_li, nazv in ((False, "Параметры у каждой бумаги — свои"), (True, "Общие параметры — одни на все 17 бумаг")):
        gruppa = [v for v in vs if (v["nomer"] in C.obshchie(ctx, v["krug"])) == obshchie_li]
        st = [_stroka_luchshego(vs, gruppa, nazv)]
        for r in (x for x in ry if "все" not in x["spisok"]):
            z = _stroka_rychaga(ctx, vs, op, r, obshchie_li)
            if z:
                st.append(z[0])
                ispolzovany |= z[1]
        t += [f"**{nazv}**", ""] + F.tablica(ZAG_RYCHAGOV, st)
    for r in (x for x in ry if "все" in x["spisok"]):
        t += [f"Рычаг «{r['imya']}»: " + VS.stroka_rychaga(ctx), ""]
    ne_otneseny = sorted({(v["krug"], v["nomer"]) for v in vs} - ispolzovany)
    if ne_otneseny:
        t += ["Варианты, не отнесённые ни к одному рычагу файла `rychagi_vladelca.csv` (в карточке круга нет описания варианта): "
              + ", ".join(f"круг {k} № {C.nomer_str(n)}" for k, n in ne_otneseny) + ".", ""]
    return t
