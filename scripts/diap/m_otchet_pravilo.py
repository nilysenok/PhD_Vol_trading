"""M5: правило меры и планок (Д-008, уточнения Д-010) — выводы кругов считает код из таблиц вариантов.

Лучший вариант стратегии — наименьшая мера среди честных непустых (равенство — меньший номер). Мера пары — наибольшая из мер
двух стратегий. «Улучшение» круга — снижение лучшей меры пары не меньше чем на 0,01 против лучшей за прошлые круги
(для круга 1 — против честной строки круга 0 реестра). Остановка: П5 либо три круга подряд без улучшения.
"""
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402

SHAG_UL = Decimal("0.01")
KRUGOV_BEZ_UL = 3
MIN_VHODOV_VAL = 17  # Д-010, уточнение 5
PORIGI = [(Decimal("0.05"), "П5"), (Decimal("0.10"), "П10"), (Decimal("0.20"), "П20"), (Decimal("0.50"), "П50")]
PODPIS = {"нет": "планка не взята", "П0": "планка П0 — Шарп обеих стратегий выше нуля",
          "П50": "планка П50 — мера не больше 50 %", "П20": "планка П20 — мера не больше 20 %",
          "П10": "планка П10 — мера не больше 10 %", "П5": "планка П5 — мера не больше 5 %"}


def planka_para(mera, oba_sharpe_vyshe):
    """Планка пары: порог меры (≤), иначе П0 при Шарпах обеих выше нуля, иначе «нет»."""
    if mera is not None:
        for t, n in PORIGI:
            if mera <= t:
                return n
    return "П0" if oba_sharpe_vyshe else "нет"


def tekst_planki(planka, v5, v6, vsego=False):
    """Подпись планки; для «не взята» — причина числами Шарпа двух вариантов: «планка 0 не взята: Шарп S6 не выше нуля (S5 — 0,171)».
    vsego=True: v5, v6 — варианты с наибольшим Шарпом из всех честных непустых (планка «любой парой»)."""
    if planka != "нет":
        return PODPIS[planka]
    if not (v5 and v6):
        return "не взята"
    sh = {"S5": v5["pokaz"]["sharpe_ew"], "S6": v6["pokaz"]["sharpe_ew"]}
    plohie = [s for s in C.STRATEGII if sh[s] <= 0]
    if not plohie:
        return "не взята (Шарп обеих стратегий выше нуля, но мера больше 50 %)"
    gde = " ни у одного честного непустого варианта" if vsego else ""
    nazv = " и ".join(plohie)
    if len(plohie) == 2:
        return (f"планка 0 не взята: Шарп {nazv} не выше нуля{gde} (наибольший: S5 {F.fmt(sh['S5'], 3)}, S6 {F.fmt(sh['S6'], 3)})")
    drugoj = next(s for s in C.STRATEGII if s not in plohie)
    return f"планка 0 не взята: Шарп {nazv} не выше нуля{gde} ({drugoj} — {F.fmt(sh[drugoj], 3)})"


def luchshie_po_sharpu(vs):
    """По каждой стратегии — честный непустой вариант с наибольшим Шарпом (равенство — меньший круг и номер)."""
    return {s: min(godnye(vs, s), key=lambda v: (-v["pokaz"]["sharpe_ew"], v["krug"], v["nomer"]), default=None)
            for s in C.STRATEGII}


def godnye(vs, strat):
    """Честные непустые варианты стратегии (только они могут быть лучшими и давать «улучшение»)."""
    return [v for v in vs if v["strategiya"] == strat and v["chestnyj"] and not v["pustoj"]]


def luchshij(vs):
    return min(vs, key=lambda v: (v["mera"], v["nomer"])) if vs else None


def para(vs):
    """Лучшая пара по мере из вариантов vs: {'S5': v, 'S6': v, 'mera', 'planka'}; нет непустой стратегии — None."""
    b = {s: luchshij(godnye(vs, s)) for s in C.STRATEGII}
    if not all(b.values()):
        return None
    mera = max(b["S5"]["mera"], b["S6"]["mera"])
    return {**b, "mera": mera, "planka": planka_para(mera, b["S5"]["sharpe_vyshe"] and b["S6"]["sharpe_vyshe"])}


def para_kruga(vs, krug):
    """(пара круга, стратегии, взятые из прошлых кругов). Круг без вариантов одной из стратегий (уточнение Д-013: мера пары — по лучшим
    за все круги) берёт лучший честный непустой вариант этой стратегии из прошлых кругов; круг с вариантами, но без непустых, пары не даёт."""
    vk = [v for v in vs if v["krug"] == krug]
    zap = [s for s in C.STRATEGII if vk and not any(v["strategiya"] == s for v in vk)]
    if not zap:
        return para(vk), []
    dop = [v for v in vs if v["krug"] < krug and v["strategiya"] in zap]
    return para(vk + dop), zap


def planka_dostignutaya(vs):
    """Высшая планка среди всех пар «вариант S5 × вариант S6» (стратегии независимы, толкование 1 карточки K1)."""
    g = {s: godnye(vs, s) for s in C.STRATEGII}
    if not (g["S5"] and g["S6"]):
        return "нет"
    mera = max(min(v["mera"] for v in g["S5"]), min(v["mera"] for v in g["S6"]))
    return planka_para(mera, any(v["sharpe_vyshe"] for v in g["S5"]) and any(v["sharpe_vyshe"] for v in g["S6"]))


def itog_krugov(ctx):
    """Список кругов: {'krug', 'para', 'mera', 'planka', 'prezhnyaya', 'ulushenie' (bool), 'dostignuta'}; 'prezhnyaya' — лучшая
    мера за прошлые круги (None — сравнивать не с чем)."""
    vs = C.varianty(ctx)
    prezh = C.mera_kruga0(ctx)
    res = []
    for k in C.krugi(ctx):
        p, zapolneno = para_kruga(vs, k)
        mera = p["mera"] if p else None
        ul = mera is not None and (prezh is None or prezh - mera >= SHAG_UL)
        res.append({"krug": k, "para": p, "zapolneno": zapolneno, "mera": mera, "planka": p["planka"] if p else "нет", "prezhnyaya": prezh,
                    "uluchshenie": ul, "dostignuta": planka_dostignutaya([v for v in vs if v["krug"] <= k])})
        if mera is not None and (prezh is None or mera < prezh):
            prezh = mera
    return res


def schet_do_ostanovki(itog):
    """(число последних кругов подряд без улучшения, состояние): «П5», «три круга без улучшения», «продолжаем»."""
    k = 0
    for r in reversed(itog):
        if r["uluchshenie"]:
            break
        k += 1
    if any(r["dostignuta"] == "П5" for r in itog):
        return k, "остановка: П5 достигнута"
    if k >= KRUGOV_BEZ_UL:
        return k, "остановка: три круга подряд без улучшения"
    return k, "круги продолжаются"


def _bez_uluchsheniya_iz_mer(mery, prezh):
    """Число последних кругов подряд без улучшения по мерам пары кругов (по порядку) и мере до круга 1: улучшение — снижение лучшей
    меры пары не меньше SHAG_UL (Д-010); «лучшая за прошлые круги» обновляется при любом снижении."""
    ul = []
    for mera in mery:
        ul.append(mera is not None and (prezh is None or prezh - mera >= SHAG_UL))
        if mera is not None and (prezh is None or mera < prezh):
            prezh = mera
    k = 0
    for u in reversed(ul):
        if u:
            break
        k += 1
    return k


def schet_iz_m_pary(ctx, itog):
    """Кругов подряд без улучшения — кодом из `tables/m_pary.csv` по правилу Д-010 (строки с правилом «Д-010», по кругу): снижение
    лучшей меры пары не меньше 0,01 против лучшей за прошлые круги (для круга 1 — против честной строки круга 0). Нет таблицы или
    строки какого-то круга — None."""
    rows = ctx.csv("m_pary.csv")
    if rows is None or not itog:
        return None
    mery = []
    for r in itog:
        z = [x for x in rows if x["krug"] == str(r["krug"]) and not x.get("pravilo", "").startswith("до")]
        if not z:
            return None
        mery.append(C.D(z[-1]["mera"]))
    return _bez_uluchsheniya_iz_mer(mery, C.mera_kruga0(ctx))


def schet(ctx, itog):
    """(кругов подряд без улучшения, состояние, замечание): счёт — по `m_pary.csv` (правило Д-010), если таблица есть, иначе по
    таблицам вариантов; расхождение двух счётов — замечание со словом «не совпадает» (код возврата 1 у сборщика)."""
    k_var, sost = schet_do_ostanovki(itog)
    k_pary = schet_iz_m_pary(ctx, itog)
    if k_pary is None:
        return k_var, sost, None
    if k_pary != k_var:
        return k_pary, sost, (f"счёт кругов без улучшения по `tables/m_pary.csv` ({k_pary}) не совпадает с пересчётом по таблицам "
                              f"вариантов ({k_var})")
    return k_pary, sost, None


def vybor_po_validacii(ctx):
    """По каждой стратегии: вариант с наибольшим Шарпом 2018–2021 среди имеющих там ≥ 17 входов (непустой, честный);
    равенство — меньший круг, затем номер. Нет данных проверки — None. Пара: {'S5', 'S6', 'mera', 'planka'}."""
    res = {}
    for s in C.STRATEGII:
        kand = [v for v in C.varianty(ctx) if v["strategiya"] == s and v["chestnyj"] and v["val_sharpe"] is not None
                and v["val_vhodov"] is not None and v["val_vhodov"] >= MIN_VHODOV_VAL]
        res[s] = min(kand, key=lambda v: (-v["val_sharpe"], v["krug"], v["nomer"])) if kand else None
    if not any(v["val_sharpe"] is not None for v in C.varianty(ctx)):
        return None
    if not all(res.values()):
        return {"S5": res["S5"], "S6": res["S6"], "mera": None, "planka": "нет"}
    mera = max(res["S5"]["mera"], res["S6"]["mera"])
    return {**res, "mera": mera, "planka": planka_para(mera, res["S5"]["sharpe_vyshe"] and res["S6"]["sharpe_vyshe"])}


def uluchshil_bazu(vs, v):
    """Вариант улучшил базу — своего круга 1 № 1 той же стратегии: честный, непустой, мера меньше меры базы."""
    baza = next((b for b in vs if b["krug"] == 1 and b["nomer"] == 1 and b["strategiya"] == v["strategiya"]), None)
    return bool(baza) and v["chestnyj"] and not v["pustoj"] and v["mera"] < baza["mera"]


def naibolshee_otklonenie(v):
    """(показатель, отклонение) — какой из шести показателей даёт меру."""
    return max(v["otkl"].items(), key=lambda kv: kv[1])
