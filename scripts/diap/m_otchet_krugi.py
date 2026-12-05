"""M5: разделы 4 («Круги») и 5 («Рычаги владельца → варианты → результат») отчёта по честному варианту."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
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


def tablica_krugov(ctx, itog):
    """Сводка по кругам: попыток, лучшая мера каждой стратегии, мера пары, планки, улучшение."""
    z = ["круг", "попыток (S5 + S6)", "лучшая мера S5", "лучшая мера S6", "мера лучшей пары", "планка лучшей пары",
         "планка, достигнутая любой парой (накопленно)", "улучшение на 0,01 и больше"]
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
        st.append([str(r["krug"]), f"{n5 + n6} ({n5} + {n6})", _mera_i_nomer(p["S5"] if p else None),
                   _mera_i_nomer(p["S6"] if p else None), F.pct(r["mera"]) if p else "—", r["planka"],
                   r["dostignuta"], ul])
    return F.tablica(z, st)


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
    for r in itog:
        p = r["para"]
        for z in (x for x in rows if x["krug"] == str(r["krug"])):
            zapis = f"S5 № {C.nomer_str(z['nomer_S5'])} × S6 № {C.nomer_str(z['nomer_S6'])}"
            pravilo = f" (правило «{z['pravilo']}»)" if z.get("pravilo") else ""
            if p and (int(z["nomer_S5"]), int(z["nomer_S6"])) == (p["S5"]["nomer"], p["S6"]["nomer"]):
                t.append(f"- Круг {r['krug']}, `m_pary.csv`{pravilo}: {zapis} — совпадает с пересчётом.")
            else:
                novaya = f"S5 № {F.nomer(p['S5'])} × S6 № {F.nomer(p['S6'])}" if p else "пары нет"
                t.append(f"- Круг {r['krug']}, `m_pary.csv`{pravilo}: {zapis} — не совпадает с пересчётом по правилу Д-010 ({novaya}).")
    return ["Сверка пар кругов с `tables/m_pary.csv`:", ""] + t + [""] if t else []


def razdel4(ctx):
    itog = P.itog_krugov(ctx)
    est_val = any(v["val_sharpe"] is not None for v in C.varianty(ctx))
    t = ["## 4. Круги", "",
         "Круг — набор вариантов отбора параметров, объявленный карточкой до счёта. Вариант считается отдельно для S5 и S6; "
         "лучшая пара — лучший непустой вариант каждой стратегии. «Пустой» вариант (ни одного входа за 2022–2025) показан, но "
         "лучшим и «улучшением» не считается. Столбцы «откл.» — отклонение показателя от цели в процентах; мера — наибольшее из шести.", ""]
    t += tablica_krugov(ctx, itog) + sverka_m_pary(ctx, itog)
    for r in itog:
        n5, n6, _ = popytok_kruga(ctx, r["krug"])
        t += [f"### Круг {r['krug']}", "", f"Попыток: {n5 + n6} ({n5} у S5, {n6} у S6). {_fraza_ulucheniya(r)}", ""]
        if not est_val:
            t += [f"Проверка на годах до теста (2018–2021): {ESHCHE}.", ""]
        t += tablicy_kruga(ctx, r["krug"], est_val)
    return t


def _chast_rychaga(ctx, vs, spisok):
    """Для одного рычага: (описание вариантов, {стратегия: [варианты]}, не посчитанные номера)."""
    opis, nayd, net = [], {s: [] for s in C.STRATEGII}, []
    for krug, nom in sorted(spisok.items(), key=lambda kv: (str(kv[0]) != "все", str(kv[0]))):
        if nom == "все":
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


def razdel5(ctx):
    t = ["## 5. Рычаги владельца → варианты → результат", ""]
    ry = C.rychagi(ctx)
    if ry is None:
        return t + [f"Файл `docs/plany/diap/rychagi_vladelca.csv` не найден: {ESHCHE}.", ""]
    vs = C.varianty(ctx)
    t += ["Каждая строка — рычаг из блока владельца (последние три строки — свои рычаги). «Улучшил базу» — вариант непустой и его "
          "мера меньше меры базы (круг 1, № 01) той же стратегии; в скобках — сколько вариантов рычага улучшили базу из "
          "посчитанных.", ""]
    st, ispolzovany = [], set()
    for imya, spisok in ry:
        opis, nayd, net = _chast_rychaga(ctx, vs, spisok)
        ispolzovany |= {(v["krug"], v["nomer"]) for s in C.STRATEGII for v in nayd[s]}
        if "все" in spisok:
            st.append([imya, "все варианты", "—", "—", "—", "—"])
            continue
        r5, u5 = _itog_rychaga(vs, nayd, "S5")
        r6, u6 = _itog_rychaga(vs, nayd, "S6")
        st.append([imya, "; ".join(opis) + (f" (ещё не посчитано: {'; '.join(net)})" if net else ""), r5, u5, r6, u6])
    t += F.tablica(["рычаг", "варианты", "S5: лучшая мера", "S5: улучшил базу", "S6: лучшая мера", "S6: улучшил базу"], st)
    ne_otneseny = sorted({(v["krug"], v["nomer"]) for v in vs} - ispolzovany)
    if ne_otneseny:
        t += ["Варианты, не отнесённые ни к одному рычагу файла `rychagi_vladelca.csv`: "
              + ", ".join(f"круг {k} № {C.nomer_str(n)}" for k, n in ne_otneseny) + ".", ""]
    return t
