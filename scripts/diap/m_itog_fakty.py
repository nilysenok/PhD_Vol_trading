"""M8b: факты для «Главного» и итога на страницу — прямой ответ, «формально», «по существу», что это значит, веса, один факт про меру
ниже 100 % и Шарп выше нуля. Всё выводится кодом из таблиц кругов, реестра и таблиц листов M7/M8c; слов «хорошо/плохо» нет, оценок нет.
Нет таблицы — явная строка «ещё не посчитано»."""
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

DOLYA_ODNOJ_SDELKI = Decimal("0.5")  # «формально»: одна сделка дала больше половины дохода
DOLYA_CELI_EKSPOZICII = Decimal("0.1")  # «формально»: экспозиция меньше десятой части цели
POLOVINA = Decimal("0.5")  # «по существу»: экспозиция не меньше половины цели
LESTNICA = [("нет", "П0"), ("П0", "П50"), ("П50", "П20"), ("П20", "П10"), ("П10", "П5")]
PORIG = {"П0": "Шарп обеих стратегий выше нуля", "П50": "мера не больше 50 %", "П20": "мера не больше 20 %",
         "П10": "мера не больше 10 %", "П5": "мера не больше 5 %"}
PRAVILO_FORMALNO = ("Планка взята формально, если у варианта хотя бы одной стратегии лучшей пары выполнено одно из трёх: одна "
                    "крупнейшая сделка дала больше 50 % дохода; входов за период меньше 17; экспозиция меньше десятой части цели.")


def sdelki(ctx):
    """{(стратегия, круг, номер): строка `m_ustojch_sdelki.csv`} или None, если таблицы ещё нет."""
    rows = ctx.csv("m_ustojch_sdelki.csv")
    if rows is None:
        return None
    return {(r["strategiya"], int(r["krug"]), int(r["nomer"])): r for r in rows}


def dolya_krupnejshej(ctx, v):
    """Доля дохода варианта от одной крупнейшей сделки (Decimal) или None: таблицы нет, строки варианта нет или доля пуста."""
    z = sdelki(ctx)
    r = (z or {}).get((v["strategiya"], v["krug"], v["nomer"]))
    return C.D(r["dolya_dohoda_krupnejshej_sdelki"]) if r else None


def prichiny_formalnosti(ctx, v, cel):
    """Список причин, по которым планка у варианта v «формальная» (правило PRAVILO_FORMALNO); пустой список — признаков нет."""
    res = []
    if v["vhodov"] < P.MIN_VHODOV_VAL:
        res.append(f"входов за период {v['vhodov']} (меньше {P.MIN_VHODOV_VAL})")
    e, c = v["pokaz"]["ekspoziciya_pct"], cel[(v["strategiya"], "ekspoziciya_pct")]
    if e < c * DOLYA_CELI_EKSPOZICII:
        res.append(f"экспозиция {F.fmt(e, 2)} % при цели {F.fmt(c, 2)} % (меньше десятой части цели)")
    d = dolya_krupnejshej(ctx, v)
    if d is not None and d > DOLYA_ODNOJ_SDELKI:
        r = sdelki(ctx)[(v["strategiya"], v["krug"], v["nomer"])]
        res.append(f"одна сделка дала {F.pct(d)} дохода ({F.daty(r['krupnejshaya_sdelka'])})")
    return res


def _nositeli(vs, p, dost):
    """Варианты, на которых взята достигнутая планка: пара с наименьшей мерой, если её планка та же, иначе — наибольшие по Шарпу."""
    if p and p["planka"] == dost:
        return [p["S5"], p["S6"]]
    lsh = P.luchshie_po_sharpu(vs)
    return [v for v in lsh.values() if v]


def _raschet_do_planki(p, dost):
    """Строка про расстояние до следующей планки: наибольшее отклонение лучшей пары и показатель, которым оно задано."""
    sled = next((b for a, b in LESTNICA if a == dost), None)
    if sled is None or not p:
        return ""
    s = max(C.STRATEGII, key=lambda x: (p[x]["mera"], x))
    imya, o = P.naibolshee_otklonenie(p[s])
    if sled == "П0":
        return ""
    return (f"До планки {sled} ({PORIG[sled]}) лучшей паре не хватает: наибольшее отклонение {F.pct(o)} ({s}, {F.metka(p[s])}), "
            f"задано показателем «{C.NAZV[imya]}»; нужно не больше {sled[1:]} %.")


OSTANOVKA = "Остановка по правилу владельца: три круга подряд без улучшения меры. Цель не достигнута."


def zagolovok_otveta(ctx):
    """Первая строка итога и основного отчёта. Счёт кругов без улучшения — по `m_pary.csv` (Д-010): три из трёх — слова владельца
    об остановке дословно; цель достигнута — «Цель достигнута.»; иначе «Цель … не достигнута. Круги продолжаются.»"""
    _, sost, _ = P.schet(ctx, P.itog_krugov(ctx))
    if P.planka_dostignutaya(C.varianty(ctx)) == "П5":
        return "**Цель достигнута.** Наибольшее отклонение лучшей пары не больше 5 %."
    if sost.startswith("остановка: три круга"):
        return OSTANOVKA
    return "**Цель (±5 % по всем шести показателям обеих стратегий) не достигнута.** Круги продолжаются."


def pryamoj_otvet(ctx):
    """Вторая строка: какая планка взята, формально ли, расстояние до следующей планки — короткими предложениями."""
    vs = C.varianty(ctx)
    cel = C.celi(ctx)
    p = P.para(vs)
    dost = P.planka_dostignutaya(vs)
    if dost == "П5":
        return (f"Планка П5 — все шесть показателей обеих стратегий в пределах ±5 % от цели: мера пары {F.pct(p['mera'])}, "
                f"S5 — {F.metka(p['S5'])}, S6 — {F.metka(p['S6'])}.")
    if dost == "нет":
        lsh = P.luchshie_po_sharpu(vs)
        return "Ни одна планка не взята: " + P.tekst_planki("нет", lsh["S5"], lsh["S6"], vsego=True) + "."
    nos = _nositeli(vs, p, dost)
    prich = [(v, prichiny_formalnosti(ctx, v, cel)) for v in nos]
    formal = [f"{v['strategiya']}, {F.metka(v)}: " + "; ".join(r) + "." for v, r in prich if r]
    if formal:
        t = f"Взята планка {dost} ({PORIG.get(dost, '—')}) и формально. " + " ".join(formal)
    elif sdelki(ctx) is None:
        t = (f"Взята планка {dost} ({PORIG.get(dost, '—')}); признаков формальности по входам и экспозиции нет, признак «одна сделка дала "
             f"больше половины дохода» — {ESHCHE} (нет `tables/m_ustojch_sdelki.csv`).")
    else:
        t = f"Взята планка {dost} ({PORIG.get(dost, '—')}); признаков формальности нет."
    dal = _raschet_do_planki(p, dost)
    return t + (" " + dal if dal else "")


def _mnozhestvo(vs, s, usl):
    return {(v["krug"], v["nomer"]) for v in P.godnye(vs, s) if usl(v)}


def po_sushchestvu(ctx):
    """{стратегия: {порог, всего, vyshe, luchshij, granichnyj}}: честные непустые варианты с экспозицией не меньше половины цели."""
    vs, cel = C.varianty(ctx), C.celi(ctx)
    res = {}
    for s in C.STRATEGII:
        porog = cel[(s, "ekspoziciya_pct")] * POLOVINA
        g = [v for v in P.godnye(vs, s) if v["pokaz"]["ekspoziciya_pct"] >= porog]
        shvyshe = [v for v in P.godnye(vs, s) if v["sharpe_vyshe"]]
        res[s] = {"porog": porog, "vsego": len(g), "vyshe": sum(1 for v in g if v["sharpe_vyshe"]),
                  "luchshij": P.luchshij(g), "granichnyj": max(shvyshe, key=lambda v: (v["pokaz"]["ekspoziciya_pct"], -v["krug"], -v["nomer"]),
                                                                default=None), "cel_e": cel[(s, "ekspoziciya_pct")]}
    return res


def stroka_po_sushchestvu(ctx):
    r = po_sushchestvu(ctx)
    por = ", ".join(f"{s} от {F.fmt(r[s]['porog'], 2)} %" for s in C.STRATEGII)
    chisla = "; ".join(f"{s} — {r[s]['vyshe']} из {r[s]['vsego']}" for s in C.STRATEGII)
    luch = "; ".join(f"{s} — {F.pct(r[s]['luchshij']['mera'])} ({F.metka(r[s]['luchshij'])})" if r[s]["luchshij"] else f"{s} — вариантов нет"
                     for s in C.STRATEGII)
    gran = "; ".join(f"{s} — {F.metka(r[s]['granichnyj'])}, экспозиция {F.fmt(r[s]['granichnyj']['pokaz']['ekspoziciya_pct'], 2)} % "
                     f"({F.pct(r[s]['granichnyj']['pokaz']['ekspoziciya_pct'] / r[s]['cel_e'], 0)} цели), Шарп "
                     f"{F.fmt(r[s]['granichnyj']['pokaz']['sharpe_ew'], 3)}" if r[s]["granichnyj"] else f"{s} — Шарп выше нуля нет ни у одного"
                     for s in C.STRATEGII)
    return (f"среди честных вариантов с экспозицией не меньше половины цели ({por}) число вариантов с Шарпом выше нуля: {chisla}; лучшая "
            f"мера среди них: {luch}. Граничный случай — вариант с наибольшей экспозицией среди имеющих Шарп выше нуля: {gran}."
            + sdvig_granicy(ctx))


def sdvig_granicy(ctx):
    """Факт разведки на 2018–2021 (строка `razvedka_do_testa.csv` с проверенным источником): единственный способ, сдвинувший границу
    «экспозиция — Шарп» к цели, — ниже нуля. Нет строки — пусто."""
    r = C.razvedka_fakt(ctx, "S6", "sdvig_granicy")
    if not r:
        return ""
    sh = C.D(r["luchshij_sharp_pri_ekspozicii"])
    return (f" Разведка на 2018–2021: единственный способ, сдвинувший границу к цели (S6, экспозиция {F.fmt(r['chislo_a'], 2)} % при "
            f"пороге {F.fmt(r['porog_ekspozicii_pct'], 1)} %, Шарп {F.fmt(sh, 3)}), — {'ниже нуля' if sh < 0 else 'не ниже нуля'}.")


def odin_fakt_mera_i_sharpe(ctx):
    """Мера ниже 100 % и Шарп выше нуля — один факт, если множества совпадают (проверка кодом); иначе — оба числа."""
    vs = C.varianty(ctx)
    chasti, sovpalo = [], True
    for s in C.STRATEGII:
        a = _mnozhestvo(vs, s, lambda v: v["mera"] < 1)
        b = _mnozhestvo(vs, s, lambda v: v["sharpe_vyshe"])
        n = len(P.godnye(vs, s))
        doh = sum(1 for v in P.godnye(vs, s) if (v["krug"], v["nomer"]) in a and P.naibolshee_otklonenie(v)[0] == "dohodnost_pct")
        if a == b:
            chasti.append(f"{s}: {len(a)} из {n} (мера задана доходностью у {doh})")
        else:
            sovpalo = False
            chasti.append(f"{s}: мера ниже 100 % — {len(a)} из {n}, Шарп выше нуля — {len(b)} из {n}, общих {len(a & b)}")
    if sovpalo:
        return ("мера ниже 100 % и Шарп выше нуля — одни и те же честные торгующие варианты (множества совпадают, проверено кодом): "
                + "; ".join(chasti) + ".")
    return "мера ниже 100 % и Шарп выше нуля — разные множества: " + "; ".join(chasti) + "."


def vesa(ctx, v5):
    """Шарп S5 при весах, обратных волатильности (схема печати), рядом с Шарпом при равных весах: {честный сейчас, лучший по мере}."""
    svod = next((r for r in ctx.csv("l7_svod.csv") or [] if r["variant"] == "V1" and r["strategiya"] == "S5" and r["period"] == "P1"), None)
    ch = (C.D(svod["sharpe_pechat"]), C.D(svod["sharpe_ew"])) if svod and svod.get("sharpe_pechat") and svod.get("sharpe_ew") else None
    luch = None
    if v5 is not None:
        luch = (v5.get("sharpe_ov"), v5["pokaz"]["sharpe_ew"])
    return {"chestnyj": ch, "luchshij": luch, "v5": v5}


def stroka_vesa(ctx, v5):
    """Строка «Главного» про веса: что мера считается при равных весах, и Шарп S5 при обратных волатильности рядом."""
    w = vesa(ctx, v5)
    x = ("мера считается при равных весах по 17 бумагам; при весах, обратных волатильности (схема печати), Шарп S5: ")
    chasti = []
    if w["chestnyj"]:
        chasti.append(f"«честный сейчас» {F.fmt(w['chestnyj'][0], 3)} (при равных весах {F.fmt(w['chestnyj'][1], 3)})")
    if w["luchshij"] is not None and w["luchshij"][0] is not None:
        chasti.append(f"лучший по мере ({F.metka(v5)}) {F.fmt(w['luchshij'][0], 3)} (при равных весах {F.fmt(w['luchshij'][1], 3)})")
    elif v5 is not None:
        chasti.append(f"лучший по мере ({F.metka(v5)}) — {ESHCHE} (в таблицах вариантов нет столбца с таким Шарпом)")
    return x + "; ".join(chasti) + "." if chasti else x + f"{ESHCHE}."
