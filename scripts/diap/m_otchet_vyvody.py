"""M6b: выводы отчёта числами — оговорки к «выбран по 2018–2021», масштаб («ближе к цели, чем вариант без сделок»). Каждое
число берётся из таблиц и реестра; слова выводит код по правилу, записанному рядом."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402


def dopuscheno_po_proverke(vs, s):
    """Честные варианты стратегии, допущенные к выбору по 2018–2021 (не меньше 17 входов там)."""
    return [v for v in vs if v["strategiya"] == s and v["chestnyj"] and v["val_sharpe"] is not None
            and v["val_vhodov"] is not None and v["val_vhodov"] >= P.MIN_VHODOV_VAL]


def _razvedka_stroka(ctx, rz):
    """Просмотрено способов (и различных по результату) и лучший Шарп 2018–2021: по последней строке стратегии, где он указан."""
    chasti = []
    for s in C.STRATEGII:
        r = rz.get(s)
        if not r:
            continue
        sh = C.razvedka_luchshij_sharp(ctx, s)
        x = (f"{s}: просмотрено {F.fmt(r['sposobov_prosmotreno'], 0)} способов"
             + (f" ({F.fmt(r['razlichnyh'], 0)} различных по результату)" if r.get("razlichnyh") else "")
             + (f", лучший Шарп {F.fmt(sh[0], 3)}" + (f" (круг {sh[1]})" if str(sh[1]) != str(r["krug"]) else "") if sh else ""))
        if r["mediana_maksimuma_pri_nule"] and r["p"]:
            x += (f"; медиана максимума при нулевом истинном Шарпе {F.fmt(r['mediana_maksimuma_pri_nule'], 2)}, "
                  f"p = {F.fmt(r['p'], 2)}")
        chasti.append(x)
    return "; ".join(chasti)


def fraza_vybora(ctx):
    """Одна фраза про «выбран по 2018–2021»: чем оценка отличается от честной; номер последнего круга — из таблиц."""
    n = max(C.krugi(ctx))
    kand = "кандидаты кругов 2–" + str(n) if n > 2 else ("кандидаты круга 2" if n == 2 else "кандидаты")
    return f"Оценка ближе к честной, но не чистая: {kand} составлены по результатам 2022–2025"


def ogovorka_vybora(ctx, vs, vyb):
    """Оговорки к числам «выбран по 2018–2021»: выбор — максимум по просмотренным вариантам на тех же годах; набор кандидатов
    составлен по тесту; убыточен ли выбранный на самих 2018–2021. Строки Markdown."""
    if not vyb:
        return []
    rz = C.razvedka(ctx)
    n = {s: len(dopuscheno_po_proverke(vs, s)) for s in C.STRATEGII}
    razv = _razvedka_stroka(ctx, rz) if rz else ""
    t = ["Оговорки к «выбран по 2018–2021»:", "",
         f"- Шарп 2018–2021 выбранного — наибольший среди просмотренных на тех же годах вариантов кругов (допущено с не менее чем "
         f"{P.MIN_VHODOV_VAL} входами: S5 — {n['S5']}, S6 — {n['S6']}), то есть результат отбора по этим годам, а не независимая "
         f"оценка. Разведка на тех же годах: {razv or ESHCHE + ' (нет `razvedka_do_testa.csv`)'}.",
         "- Набор кандидатов кругов 2 и далее составлен по результатам 2022–2025 (в него вошли рычаги, улучшившие меру на этих годах); "
         "поэтому выбор по 2018–2021 — оценка ближе к честной, но не чистая."]
    for s in C.STRATEGII:
        v = vyb[s]
        if v and v["val_sharpe"] is not None and v["val_sharpe"] <= 0:
            t.append(f"- {s}: выбранный вариант ({F.metka(v)}) убыточен и на 2018–2021: Шарп {F.fmt(v['val_sharpe'], 3)} при "
                     f"{F.fmt(v['val_vhodov'], 0)} входах; на 2022–2025 — {F.fmt(v['pokaz']['sharpe_ew'], 3)}.")
    return t + [""]


def masshtab(vs, cel):
    """По каждой стратегии: сколько честных торгующих вариантов ближе к цели, чем вариант без сделок (мера < 100 %), и лучший из
    них с экспозицией относительно цели. Строки без номера пункта."""
    t = []
    for s in C.STRATEGII:
        g = P.godnye(vs, s)
        blizhe = [v for v in g if v["mera"] < 1]
        luch = P.luchshij(g)
        if luch is None:
            t.append(f"{s}: честных торгующих вариантов нет.")
            continue
        ekspo = (f"экспозиция {F.fmt(luch['pokaz']['ekspoziciya_pct'], 2)} % при цели {F.fmt(cel[(s, 'ekspoziciya_pct')], 2)} %"
                 + (f", бумаг без единого входа — {luch['bez_pozicij']} из 17" if luch["bez_pozicij"] else ""))
        if not blizhe:
            t.append(f"{s}: любой торгующий вариант не ближе к цели, чем вариант без сделок (мера не ниже 100 %; лучший — "
                     f"{F.pct(luch['mera'])}, {F.metka(luch)}; {ekspo}): таких вариантов 0 из {len(g)}.")
        else:
            t.append(f"{s}: ближе к цели, чем вариант без сделок (мера ниже 100 %), {len(blizhe)} из {len(g)} честных торгующих "
                     f"вариантов; лучший — {F.metka(luch)}, мера {F.pct(luch['mera'])}, {ekspo}.")
    return t
