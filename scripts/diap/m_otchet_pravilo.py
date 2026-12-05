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

SHAG_UL = Decimal("0.01")
KRUGOV_BEZ_UL = 3
MIN_VHODOV_VAL = 17  # Д-010, уточнение 5
PORIGI = [(Decimal("0.05"), "П5"), (Decimal("0.10"), "П10"), (Decimal("0.20"), "П20"), (Decimal("0.50"), "П50")]
PODPIS = {"нет": "не взята (Шарп обеих стратегий не выше нуля одновременно)", "П0": "П0 — Шарп обеих стратегий выше нуля",
          "П50": "П50 — мера не больше 50 %", "П20": "П20 — мера не больше 20 %", "П10": "П10 — мера не больше 10 %",
          "П5": "П5 — мера не больше 5 %"}


def planka_para(mera, oba_sharpe_vyshe):
    """Планка пары: порог меры (≤), иначе П0 при Шарпах обеих выше нуля, иначе «нет»."""
    if mera is not None:
        for t, n in PORIGI:
            if mera <= t:
                return n
    return "П0" if oba_sharpe_vyshe else "нет"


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
        p = para([v for v in vs if v["krug"] == k])
        mera = p["mera"] if p else None
        ul = mera is not None and (prezh is None or prezh - mera >= SHAG_UL)
        res.append({"krug": k, "para": p, "mera": mera, "planka": p["planka"] if p else "нет", "prezhnyaya": prezh,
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
