"""M10b: раздел 5 «Рычаги владельца → варианты → результат». У каждого рычага — три отдельных ответа по каждой стратегии:
(а) в одиночку — лучший непустой вариант круга 1 (там у каждого варианта одно отличие от базы), его мера и Шарп, против базы (круг 1,
№ 01): лучше / так же / хуже; (б) против той же сборки без рычага (описание варианта без поля рычага; `m_otchet_rychagi.py`);
(в) в сочетаниях — лучший вариант кругов 2 и далее с этим рычагом (номер, круг, мера) — без оценки «улучшил»: результат сочетания
рычагу не приписывается. Параметры у каждой бумаги свои и общие на 17 бумаг — отдельными таблицами; общие — ещё и отдельной строкой."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog_vesa as VS  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_rychagi as R  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

ZAG_RYCHAGOV = ["рычаг", "варианты"] + [f"{s}: {x}" for s in C.STRATEGII for x in (
    "в одиночку (круг 1): лучший, мера, Шарп; против базы", "в сочетаниях (круги 2 и далее): лучший № и мера",
    "против той же сборки без рычага")]


def baza(vs, s):
    return next((b for b in vs if b["krug"] == 1 and b["nomer"] == 1 and b["strategiya"] == s), None)


def slovo_protiv_bazy(mera, mera_bazy):
    """«лучше базы» / «так же, как база» / «хуже базы» по мере (меньше — лучше)."""
    return "лучше базы" if mera < mera_bazy else ("так же, как база" if mera == mera_bazy else "хуже базы")


def v_odinochku(vs, varianty, s):
    """Ячейка (а): лучший непустой вариант круга 1 из `varianty` стратегии `s`; против базы. Нет вариантов круга 1 — «не считался»."""
    odin = [v for v in varianty if v["krug"] == 1 and v["strategiya"] == s]
    if not odin:
        return "в одиночку не считался (в круге 1 такого варианта нет)"
    g = P.godnye(odin, s)
    if not g:
        return "пустой (ни одного входа): " + ", ".join("№ " + F.nomer(v) for v in odin)
    b, bz = P.luchshij(g), baza(vs, s)
    sl = f"; {slovo_protiv_bazy(b['mera'], bz['mera'])} ({F.pct(bz['mera'])})" if bz else ""
    return f"№ {F.nomer(b)}: {F.pct(b['mera'])}, Шарп {F.fmt(b['pokaz']['sharpe_ew'], 3)}{sl}"


def v_sochetaniyah(varianty, s):
    """Ячейка (в): лучший непустой вариант кругов 2 и далее (номер, круг, мера) — без слова «улучшил»; нет — «—»."""
    sochet = [v for v in varianty if v["krug"] > 1 and v["strategiya"] == s]
    if not sochet:
        return "—"
    g = P.godnye(sochet, s)
    if not g:
        return "все пустые"
    b = P.luchshij(g)
    return f"лучший № {F.nomer(b)} (круг {b['krug']}): {F.pct(b['mera'])}"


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


def _stroka_luchshego(vs, gruppa, nazv):
    """Первая строка таблицы группы: лучший вариант группы по кругу 1 и по кругам 2 и далее — по каждой стратегии."""
    kak = "лучший с общими параметрами на 17 бумаг" if "Общие" in nazv else "лучший с параметрами по каждой бумаге"
    yach = []
    for s in C.STRATEGII:
        yach += [v_odinochku(vs, gruppa, s), v_sochetaniyah(gruppa, s), "—"]
    return [kak, f"{len(gruppa)} вариантов"] + yach


def _stroka_rychaga(ctx, vs, op, r, obshchie_li):
    """Строка для одного рычага и группы: (строка, использованные варианты) или None, если вариантов рычага в группе нет."""
    opis, nayd, net = _chast_rychaga(ctx, vs, r["spisok"], obshchie_li)
    if not opis:
        return None
    naydeno = [v for s in C.STRATEGII for v in nayd[s]]
    isp = {(v["krug"], v["nomer"]) for v in naydeno}
    if naydeno and all(v["krug"] == 1 and v["nomer"] == 1 for v in naydeno):
        return [r["imya"], "; ".join(opis)] + ["это база", "—", "—"] * len(C.STRATEGII), isp
    yach = []
    for s in C.STRATEGII:
        yach += [v_odinochku(vs, nayd[s], s), v_sochetaniyah(nayd[s], s), R.tekst_sravneniya(R.sravnenie(r["pravilo"], nayd[s], vs, op))]
    return [r["imya"], "; ".join(opis) + (f" (ещё не посчитано: {'; '.join(net)})" if net else "")] + yach, isp


def stroka_obshchih(ctx, vs):
    """«Общие параметры — отдельной строкой» (слова владельца): лучший вариант с одними параметрами на все 17 у каждой стратегии."""
    chasti = []
    for s in C.STRATEGII:
        g = P.godnye([v for v in vs if v["nomer"] in C.obshchie(ctx, v["krug"])], s)
        b = P.luchshij(g)
        chasti.append(f"{s} — {F.metka(b)}, мера {F.pct(b['mera'])}, Шарп {F.fmt(b['pokaz']['sharpe_ew'], 3)}, входов {b['vhodov']}" if b
                      else f"{s} — честных непустых вариантов с общими параметрами нет")
    return ("**Общие параметры — отдельной строкой** (слова владельца): лучший вариант с одними параметрами на все 17 бумаг — "
            + "; ".join(chasti) + ".")


def razdel5(ctx):
    t = ["## 5. Рычаги владельца → варианты → результат", ""]
    ry = R.rychagi(ctx)
    if ry is None:
        return t + [f"Файл `docs/plany/diap/rychagi_vladelca.csv` не найден: {ESHCHE}.", ""]
    vs, op = C.varianty(ctx), R.opisaniya(ctx)
    t += ["Каждая строка — рычаг из блока владельца (последние строки — свои рычаги); номера вариантов выводит код из полей их описаний. "
          "По каждому рычагу три отдельных ответа. (а) **В одиночку:** лучший непустой вариант круга 1 (там у варианта одно отличие от "
          "базы — круг 1, № 01) против базы. (б) **Против той же сборки без рычага:** вариант с рычагом против варианта, чьё описание "
          "равно описанию без поля рычага — лучше / так же / хуже по мере (рычаг, добавленный к кусту, сравнивается с кустом, а не с "
          "базой). (в) **В сочетаниях:** лучший вариант кругов 2 и далее с этим рычагом; результат сочетания рычагу не приписывается. "
          "Критерий базы — Шарп; остальные критерии — отдельными строками. Мера — наибольшее из шести отклонений (меньше — лучше).", "",
          stroka_obshchih(ctx, vs), ""]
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
