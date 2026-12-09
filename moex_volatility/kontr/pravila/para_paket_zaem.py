"""K66 (К-071 п. 2): строки «заём» `zaem_{5,10,15,20,30,50}` — плата за заём по коротким сделкам — и строка `zaem_porog` (уровни, при которых вклад коротких равен нулю и перестаёт выполняться цель).
Прочтения (класс B): уровень r — % годовых от объёма короткой позиции (вес сделки в долях капитала бумаги — `ves_itogo`); два счёта: (а) r/365 × календарные ночи удержания × вес; (б) то же, но не меньше одного дня
на сделку (ночей = max(1, ночи)). Плата вычитается из результата (net) дня выхода сделки в рядах члена (до сложения членов); сделка, не закрытая к концу ряда, платы не несёт. Длинные сделки не платят.
Вклад коротких сделок в годовую доходность стороны (до платы) = Σ net дней среза по коротким сделкам × вес члена / 17 / G × 100 (G — годы среза; та же шкала, что `dohodnost_pct`, строка линейна по net);
база платы B = Σ вес × max(1, ночи) / 365 по коротким сделкам с выходом в срезе, в тех же единицах; уровень обнуления r₀ = вклад / B (в % годовых — ×100), точно: плата линейна по r (счёт б).
Порог целей: наименьший r на сетке 0,0 … 200,0 % с шагом 0,1 (счёт б), при котором выходит из выполненных цель, выполнявшаяся при r = 0; называются все цели, вышедшие на этом уровне; нет такого — «нет до 200».
"""
import numpy as np

from . import para_paket_kapital as pk, para_paket_schet as psc, para_smesh as pm, pokazateli, srezy

E = psc.E
UROVNI = (5, 10, 15, 20, 30, 50)
SCHETA = ("a", "b")
POROG_MAKS, POROG_SHAG = 200.0, 0.1


def imena():
    return [f"zaem_{r}" for r in UROVNI] + ["zaem_porog"]


def korotkaya(x):
    return x["storona"] < 0


def plata_fn(r_pct, schet):
    """Плата сделки (в долях капитала бумаги, до деления на вес члена): r/365 × дни × вес; длинная, не закрытая — 0."""
    def f(x):
        if not korotkaya(x) or not x["zakryta"]:
            return 0.0
        return r_pct / 100.0 / 365.0 * (x["nochej"] if schet == "a" else max(x["nochej"], 1)) * x["ves"]
    return f


def _vklad_baza(chleny, sid, okno, let, n):
    """(вклад коротких в годовую доходность %, база платы в тех же единицах, число коротких, из них с ночами) стороны sid в срезе `okno` (None — вся разработка)."""
    vk = baza = k = kn = 0.0
    for m in (m for m in chleny if m["sid"] == sid):
        for sp in m["sdelki"].values():
            for x in (x for x in sp if korotkaya(x)):
                msk = np.ones(len(x["dni"]), bool) if okno is None else (x["dni"] >= okno[0]) & (x["dni"] <= okno[1])
                vk += m["ves"] * x["vals"][msk, 0].sum()
                if x["zakryta"] and (okno is None or okno[0] <= x["dx64"] <= okno[1]):
                    baza += x["ves"] * max(x["nochej"], 1) / 365.0
                if pk.v_okne(x, okno):
                    k, kn = k + 1, kn + (x["nochej"] > 0)
    return vk / n / let * 100, baza / n / let * 100, int(k), int(kn)


def _dop(chleny, per, rez, n):
    """Столбцы рядом со строкой среза: короткие сделки, вклад, уровень обнуления (%, счёт б) — по S1 и S2."""
    out = {}
    for s in ((per,) if per == pm.RAZR else (srezy.OSNOVNOJ, srezy.DO_2025)):
        okno = pk.okno_srezov(s)
        let = pokazateli.let_perioda(*srezy.GRANICY[s]) if s == srezy.DO_2025 else rez[E].let          # G среза — как у `srezy.srez` (osnovnoj и разработка — сам расчёт)
        out[s] = {}
        for sid in ("S1", "S2"):
            v, b, k, kn = _vklad_baza(chleny, sid, okno, let, n)
            out[s].update({f"korotkih_{sid}": k, f"korotkih_s_nochami_{sid}": kn, f"vklad_korotkih_pct_{sid}": v, f"baza_platy_{sid}": b,
                           f"r_nulya_pct_{sid}": v / b * 100.0 if b > 0 else float("nan")})
    return out


def _stroki(imya, per, new, dop, **kw):
    if per == pm.RAZR:
        return [{**psc.stroka_pary(imya, pm.RAZR, new.S1, new.S2), **kw, **dop[pm.RAZR]}]
    return [{**psc.stroka_pary(imya, s, r.S1, r.S2), **kw, **dop[s]} for s, r in psc.srezy_rez({E: new}).items()]


def porog(rez, chleny, stavka_fn, per, baza_stroki):
    """{срез: (r %, имена целей)} — первый уровень сетки, где вышла из выполненных цель, выполнявшаяся при r = 0 (счёт б); нет — (None, "")."""
    iskomye = {s: set(b["ne_vypolneny"].split(";")) - {""} for s, b in baza_stroki.items()}
    nashli = {}
    for i in range(1, int(round(POROG_MAKS / POROG_SHAG)) + 1):
        if len(nashli) == len(iskomye):
            break
        r = round(i * POROG_SHAG, 10)
        new = pk.perestroit(rez, chleny, stavka_fn, None, plata_fn(r, "b"))
        for row in _stroki("", per, new, {s: {} for s in iskomye}):
            s = row["srez"]
            novye = (set(row["ne_vypolneny"].split(";")) - {""}) - iskomye[s]
            if s not in nashli and novye:
                nashli[s] = (r, ";".join(sorted(novye)))
    return {s: nashli.get(s, (None, "")) for s in iskomye}


def stroki(rez, ots, st):
    """Все строки займа: шесть уровней × два счёта и строка порога, по срезам открытого периода и разработки."""
    out = []
    for per in (srezy.OSNOVNOJ, pm.RAZR):
        n = len(rez[per][E].S1.bumagi)
        dop = _dop(ots[per], per, rez[per], n)
        baza = {r["srez"]: r for r in _stroki("zaem_porog", per, rez[per][E], dop, schet="b", uroven_pct=0.0)}
        for r in UROVNI:
            for sch in SCHETA:
                new = pk.perestroit(rez[per], ots[per], st[per], None, plata_fn(r, sch))
                out += _stroki(f"zaem_{r}", per, new, dop, schet=sch, uroven_pct=float(r))
        for s, (r, celi) in porog(rez[per], ots[per], st[per], per, baza).items():
            out.append({**baza[s], "porog_r_pct": float("nan") if r is None else r, "porog_cel": celi or "net_do_200"})
    return out
