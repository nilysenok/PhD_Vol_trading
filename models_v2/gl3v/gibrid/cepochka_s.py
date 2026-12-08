"""Z25, К18: цепочка слоёв по горизонтам и правило С (кандидат; не принятая цепочка).

Порядок: ансамбль → Ог → Рс → Рх (если принят) → слои выходных сессий и дивидендное слагаемое (В4; ДК или ДКб, если принят) → Лп последним (`cepochka15`). Слои — Лп (`pravila_lp`, круг 9), Рс (`pravila_rs`, круг 11), Ог (`pravila_og`, круг 14) на основе Г7д;
ДКб (`pravila_dkb`) и Рх (`pravila_rh`) — слои части Б. Лп считается по ошибкам цепочки со всеми уже применёнными слоями (Ог, Рс, Рх, выходные сессии, дивидендное слагаемое).
Правило С (записано до счёта): сочетание годно на горизонте h, если на ЭТОМ h оно ниже Г7д на full, не выше на т2019 (допуск 1e-12) и контроль входящих слоёв (слой отдельно, сдвиг 250) выигрыша на h не даёт; из годных — наименьшее М17 на full.
Мутации — функции-крючки: `gorizonty_proverki` ((д) — горизонты разом), `klyuch_vybora` ((д) — выбор по тесту 2019), `oshibki_lp` ((г) — Лп по ошибкам Г7д, а не цепочки).
Статус цепочки С: «кандидат С: отступление от правила принятия (по горизонтам), состав — отбор по full и тесту 2019; ждёт владельца».
"""
from __future__ import annotations

import numpy as np

from . import div_dop as DD, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G13, pravila_dkb as DKB, pravila_kr as PK, pravila_lp as LP, pravila_og as OG, pravila_rh as RH, pravila_rs as PS

STATUS_S = "кандидат С: отступление от правила принятия (по горизонтам), состав — отбор по full и тесту 2019; ждёт владельца"
RUS = {"Og": "Ог", "Rs": "Рс", "Lp": "Лп", "DKb": "ДКб", "Rh": "Рх"}
PORYADOK = ("Og", "Rs", "Lp")
KOMBINACII = {1: (("Lp",),), 5: (("Lp",),), 22: (("Rs",), ("Rs", "Lp"), ("Og", "Rs"), ("Og", "Lp"), ("Og", "Rs", "Lp"))}  # семь сочетаний К18 (в порядке цепочки; карточка пишет «Ог + Лп + Рс»)
ODINOCHNYE = {1: ("Lp", "Rs"), 5: ("Og", "Rs", "Lp"), 22: ("Og", "Rs", "Lp")}  # слои отдельно поверх Г7д: сверка с кругами 9, 11, 14 и контроль
EPS = 1e-12


def imya(sostav) -> str:
    """Имя варианта: `G15_Og_Rs_Lp`; пустой состав — `G7d`."""
    return "G15_" + "_".join(sostav) if sostav else "G7d"


def podpis(sostav) -> str:
    """Состав словами: «Ог + Рс + Лп» (порядок цепочки)."""
    return " + ".join(RUS[x] for x in sostav) if sostav else "основа Г7д"


def podgotovka(h: int, df, cols, ktx: dict) -> dict:
    """Общие для вариантов горизонта: лента с дивидендным набором, контекст, Э и Э⁰, Ог (настоящий и контроль), s², цепочка Г7д."""
    d = DD.zamenit(df, ktx["raw"], ktx["cal"], ktx["close"])
    c = G6.kontekst(d)
    E, E0 = G13.ansambl(d, cols, c)
    tid, date, tp, rv = c["a"]
    lnS = PK.ln_s(d, cols, h)
    og, og_k = (OG.sloj_og(date, tp, rv, tid, E, E0, lnS, s) for s in (0, OG.SDVIG_KONTROL))
    return dict(d=d, c=c, E=E, E0=E0, og=og, og_k=og_k, s2=PS.s2_ryada(d), f0=G7.cepochka7(E, E0, c, 1, 1)[0], h=h)


def oshibki_lp(f, x: dict) -> np.ndarray:
    """Ряд, по ошибкам которого считается Лп: прогноз цепочки до Лп (мутация (г) — цепочка Г7д без Ог и Рс)."""
    return f


def _sloj_s_kontrolem(fn, x, E, E0, kontrol: bool):
    """Рс или Рх: настоящий слой на входе (E, E0); контроль — s² сдвинут на 250, γ настоящая. `x["prinud"]` (только для проверки утечки) — γ принудительно равна этому числу на всех датах."""
    tid, date, tp, rv = x["c"]["a"]
    g = None if x.get("prinud") is None else np.full(len(np.unique(date)), float(x["prinud"]))
    R = fn(date, tp, rv, tid, E, E0, x["s2"], 0, g)
    return fn(date, tp, rv, tid, E, E0, x["s2"], PS.SDVIG_KONTROL, R["gamma"]) if kontrol else R


def cepochka15(x: dict, sostav=(), baza=(0, 0), kontrol=None) -> tuple:
    """Прогноз цепочки: `sostav` ⊆ (Ог, Рс, Лп) — слои части А; `baza` = (ДКб, Рх) — слои части Б (1 — включён); `kontrol` — имя слоя, чей контроль подставлен вместо настоящего слоя (слой должен входить в состав или базу).
    Возвращает (прогноз, составляющие по строкам: `og_x`, `og_tau`, `rs_g`, `rh_g`, `rh_u`, `rh_tau`, `rh_s2`, `dk_c`, `dkb_c`, `lp_m`, `f_do_lp`; таблица ДКб или None)."""
    tid, date, tp, rv = x["c"]["a"]
    E, E0, ex, tab = x["E"], x["E0"], {}, None
    if "Og" in sostav:
        L = x["og_k"] if kontrol == "Og" else x["og"]
        E, E0, ex = L["E"], L["E0"], ex | dict(og_x=L["x"], og_tau=L["tau"])
    if "Rs" in sostav:
        L = _sloj_s_kontrolem(PS.sloj_rs, x, E, E0, kontrol == "Rs")
        E, E0, ex = L["E"], L["E0"], ex | dict(rs_g=L["gamma_row"])
    if baza[1] or kontrol == "Rh":
        L = _sloj_s_kontrolem(RH.sloj_rh, x, E, E0, kontrol == "Rh")
        E, E0, ex = L["E"], L["E0"], ex | dict(rh_g=L["gamma_row"], rh_u=L["u"], rh_tau=L["tau"], rh_s2=L["s2"])
    if baza[0] or kontrol == "DKb":
        f, e, tab = DKB.cepochka_dkb(E, E0, x["c"], int(kontrol == "DKb"))
    else:
        f, e = G7.cepochka7(E, E0, x["c"], 1, 1)
    ex = ex | dict(dk_c=e["dk_c"], dkb_c=e.get("dkb_c", e["dk_c"]), f_do_lp=f)
    if "Lp" in sostav:
        m = LP.mnozhiteli_lp(date, tp, rv, oshibki_lp(f, x), PS.SDVIG_KONTROL if kontrol == "Lp" else 0)["m"]
        f, ex = f * m, ex | dict(lp_m=m)
    return f, ex, tab


def spisok_variantov(h: int) -> dict:
    """Варианты части А и Б поверх Г7д на горизонте h: имя → (состав, база, контроль). Сочетания К18, слои отдельно (сверка), части Б и контроли слоёв; `G7d` — основа."""
    V = {"G7d": ((), (0, 0), None)}
    for sost in KOMBINACII[h] + tuple((L,) for L in ODINOCHNYE[h]):
        V.setdefault(imya(sost), (sost, (0, 0), None))
    for L in ODINOCHNYE[h]:
        V[imya((L,)) + "_k"] = ((L,), (0, 0), L)
    if h in DKB.gorizonty_dkb():
        V["G15_DKb"], V["G15_DKb_k"] = ((), (1, 0), None), ((), (0, 0), "DKb")
    elif h in (1, 5, 22):
        V["G15_DKb"] = ((), (0, 0), None)  # слой пуст на h22: ряд равен Г7д
    V["G15_Rh"], V["G15_Rh_k"] = ((), (0, 1), None), ((), (0, 0), "Rh")
    return V


# ---- правило С ---------------------------------------------------------------------------------------------------------------------------------
def gorizonty_proverki(h: int) -> tuple:
    """Горизонты, на которых проверяется годность сочетания горизонта h (мутация (д) — все три разом)."""
    return (h,)


def klyuch_vybora(M, v: str, h: int) -> float:
    """Ключ выбора из годных — М17 на full (мутация (д) — М17 на тесте 2019)."""
    return M(v, h, "full")


def godnost(h: int, sostav, M, kontrol_net) -> tuple:
    """(годно, причина). `M(вариант, h, период)` — М17 (nan — нет); `kontrol_net(слой, h)` — «выигрыша нет» (М17 контроля слоя не ниже Г7д на full)."""
    pr, v = [], imya(sostav)
    for hh in gorizonty_proverki(h):
        a, g = M(v, hh, "full"), M("G7d", hh, "full")
        if np.isnan(a):
            continue
        t, tg = M(v, hh, "T2019"), M("G7d", hh, "T2019")
        pr += [f"h{hh}: на full не ниже Г7д ({a - g:+.5f})"] if not a < g else []
        pr += [f"h{hh}: на т2019 выше Г7д ({t - tg:+.5f})"] if t > tg + EPS else []
        pr += [f"h{hh}: контроль {RUS[L]} дал выигрыш" for L in sostav if not kontrol_net(L, hh)]
    return not pr, "; ".join(pr) if pr else "ниже Г7д на full, т2019 не выше, контроль слоёв без выигрыша"


def vybrat(h: int, M, kontrol_net) -> dict:
    """Правило С на горизонте h: строки по сочетаниям карточки (`sostav`, `imya`, `godno`, `prichina`) и выбранный состав (`vybrano`; None — годных нет, цепочка С равна Г7д)."""
    rows = []
    for sost in KOMBINACII[h]:
        ok, pr = godnost(h, sost, M, kontrol_net)
        rows.append(dict(sostav=sost, imya=imya(sost), godno=ok, prichina=pr))
    g = [r for r in rows if r["godno"]]
    return dict(rows=rows, vybrano=min(g, key=lambda r: klyuch_vybora(M, r["imya"], h))["sostav"] if g else None)
